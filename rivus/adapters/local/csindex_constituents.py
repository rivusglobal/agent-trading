"""CSIndex constituent workbook (``<code>cons.xls``): the current list and its list date."""

from __future__ import annotations

import datetime as dt
import io
from dataclasses import dataclass

import pandas as pd
import requests

from rivus.adapters.local.http_retry import HTTP_RETRY_BUDGET_SECONDS, get_with_retry

_CONS_URL = (
    "https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/file/"
    "autofile/cons/{code}cons.xls"
)
_CSINDEX_CODE = {"300": "000300", "500": "000905"}
_SUFFIX_BY_EXCHANGE_CN = {"上海": "SH", "深圳": "SZ", "北京": "BJ"}


@dataclass(frozen=True)
class CsiConstituentList:
    """``members`` as fetch symbols (``600519.SH``) in the workbook, valid on ``list_date``."""

    index_code: str
    list_date: dt.date
    members: tuple[str, ...]


def parse_constituent_workbook(content: bytes, index_code: str) -> CsiConstituentList:
    frame = pd.read_excel(io.BytesIO(content), dtype=str)
    if len(frame.columns) < 8:
        raise ValueError(f"CSIndex workbook has {len(frame.columns)} columns, expected 9")
    dates = frame.iloc[:, 0].unique()
    if len(dates) != 1:
        raise ValueError(f"CSIndex workbook carries {len(dates)} list dates, expected 1")
    indices = {str(v).strip() for v in frame.iloc[:, 1]}
    csi_code = _CSINDEX_CODE[index_code]
    if indices != {csi_code}:
        raise ValueError(f"CSIndex workbook is for index {sorted(indices)}, expected {csi_code}")
    members = []
    for raw_code, exchange in zip(frame.iloc[:, 4], frame.iloc[:, 7], strict=True):
        suffix = next((s for cn, s in _SUFFIX_BY_EXCHANGE_CN.items() if cn in str(exchange)), None)
        code = str(raw_code).strip().zfill(6)
        if suffix is None or not code.isdigit():
            raise ValueError(f"CSIndex workbook row not understood: {raw_code!r} on {exchange!r}")
        members.append(f"{code}.{suffix}")
    return CsiConstituentList(
        index_code=index_code,
        list_date=dt.datetime.strptime(str(dates[0]).strip(), "%Y%m%d").date(),
        members=tuple(members),
    )


def fetch_constituent_list(
    index_code: str, *, session: requests.Session | None = None
) -> CsiConstituentList:
    """Fetch and parse the workbook over HTTPS only (it sets index membership, so it must be
    authenticated), with bounded retries. Opens (and closes) its own session when none is
    given."""
    if session is None:
        with requests.Session() as own:
            return fetch_constituent_list(index_code, session=own)
    url = _CONS_URL.format(code=_CSINDEX_CODE[index_code])
    try:
        response = get_with_retry(
            session,
            url,
            params={},
            label="csindex_constituents",
            budget_seconds=HTTP_RETRY_BUDGET_SECONDS,
        )
        response.raise_for_status()
        return parse_constituent_workbook(response.content, index_code)
    except (requests.RequestException, TimeoutError, ValueError) as exc:
        raise RuntimeError(
            f"CSIndex constituent workbook unavailable: {url}: {type(exc).__name__}: {exc}"
        ) from exc

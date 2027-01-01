"""CSIndex constituent workbook (``<code>cons.xls``): the current list and its list date."""

from __future__ import annotations

import datetime as dt
import io
import time
from contextlib import closing
from dataclasses import dataclass
from typing import Final

import pandas as pd
import requests

from rivus.adapters.local.http_retry import (
    DEFAULT_MAX_RESPONSE_BYTES,
    HTTP_REQUEST_TIMEOUT_SECONDS,
    HttpAccessBlockedError,
    TransientHTTPError,
    raise_for_access_block,
    raise_for_challenge_body,
    read_bounded_response_bytes,
    retry_with_budget,
)
from rivus.core.market_data.http_pool import configure_stateless_http_session

_CONS_URL = (
    "https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/file/"
    "autofile/cons/{code}cons.xls"
)
_CSINDEX_CODE = {"300": "000300", "500": "000905"}
_SUFFIX_BY_EXCHANGE_CN = {"上海": "SH", "深圳": "SZ", "北京": "BJ"}
_MAX_RETRIES: Final = 0
_MAX_RESPONSE_BYTES: Final = DEFAULT_MAX_RESPONSE_BYTES
_REQUEST_HEADERS: Final = {"Accept-Encoding": "identity"}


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


def _fetch_workbook_bytes(session: requests.Session, url: str, deadline: float) -> bytes:
    def once() -> requests.Response:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Response budget exhausted for {url}")
        response = session.request(
            "GET",
            url,
            headers=_REQUEST_HEADERS,
            timeout=min(HTTP_REQUEST_TIMEOUT_SECONDS, remaining),
            allow_redirects=False,
            verify=True,
            stream=True,
        )
        raise_for_access_block(response, url)
        if response.status_code >= 500:
            response.close()
            raise TransientHTTPError(f"{response.status_code} for {url}")
        return response

    response = retry_with_budget(
        once,
        transient=(
            requests.exceptions.ReadTimeout,
            requests.exceptions.ConnectionError,
            TransientHTTPError,
        ),
        deadline=deadline,
        label="csindex_constituents",
        max_retries=_MAX_RETRIES,
    )
    with closing(response):
        if 300 <= response.status_code < 400:
            raise ValueError(f"Unexpected HTTP redirect {response.status_code} for {url}")
        response.raise_for_status()
        body = read_bounded_response_bytes(
            response, url=url, deadline=deadline, max_bytes=_MAX_RESPONSE_BYTES
        )
        raise_for_challenge_body(
            body,
            content_type=response.headers.get("Content-Type", ""),
            url=url,
            status_code=response.status_code,
        )
        return body


def fetch_constituent_list(
    index_code: str, *, session: requests.Session | None = None
) -> CsiConstituentList:
    """Fetch and parse the workbook over HTTPS only with zero retries, no redirects,
    bounded response size, and explicit block/challenge detection.

    Opens and closes its own stateless HTTPS session when ``session`` is None.
    """
    if session is None:
        with configure_stateless_http_session(requests.Session()) as own:
            return fetch_constituent_list(index_code, session=own)
    url = _CONS_URL.format(code=_CSINDEX_CODE[index_code])
    deadline = time.monotonic() + HTTP_REQUEST_TIMEOUT_SECONDS
    try:
        content = _fetch_workbook_bytes(session, url, deadline)
        return parse_constituent_workbook(content, index_code)
    except HttpAccessBlockedError as exc:
        detail = (
            f"CSIndex constituent workbook unavailable: {exc.detail}"
            if exc.detail
            else "CSIndex constituent workbook unavailable"
        )
        raise HttpAccessBlockedError(
            exc.reason, status_code=exc.status_code, url=exc.url, detail=detail
        ) from exc
    except (requests.RequestException, TimeoutError, ValueError) as exc:
        raise RuntimeError(
            f"CSIndex constituent workbook unavailable: {url}: {type(exc).__name__}: {exc}"
        ) from exc

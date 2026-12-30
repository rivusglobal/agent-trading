"""CSIndex scheduled-rebalance announcements: the source of verified effective dates.

Only the June/December adjustment notice is read: it states "effective after the close on D"
and how many names each index swaps. Ad hoc notices ("from the delisting date") carry no date.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import time
from collections.abc import Mapping
from contextlib import closing
from typing import Final

import requests

from rivus.adapters.local.http_retry import (
    HTTP_RETRY_BUDGET_SECONDS,
    TransientHTTPError,
    retry_with_budget,
)
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.catalog.csi_membership import RebalanceNotice
from rivus.core.market_data.http_pool import configure_stateless_http_session

_BASE: Final = "https://www.csindex.com.cn/csindex-home/announcement"
_TITLE_MARK: Final = "定期调整结果"
_HTML_STRIP: Final = re.compile(r"<[^<>]*>|&nbsp;|\s+")
_EFFECTIVE: Final = re.compile(r"于(\d{4})年(\d{1,2})月(\d{1,2})日收市后生效")
_CHANGED: Final = {
    "300": re.compile(r"沪深300指数更换(\d+)只"),
    "500": re.compile(r"中证500指数更换(\d+)只"),
}
_ASCII_POSITIVE_INT: Final = re.compile(r"^[1-9][0-9]{0,17}$")
_MAX_ANNOUNCEMENT_ID: Final = 10**18 - 1
_SEARCH_ROWS: Final = 20
_MAX_RESPONSE_BYTES: Final = 2 * 1024 * 1024
_CHUNK_BYTES: Final = 65_536
_IDENTITY_ENCODINGS: Final = frozenset({"", "identity"})
_REQUEST_HEADERS: Final = {"Accept-Encoding": "identity"}


def parse_rebalance_notice(title: str, content: str, published: str) -> RebalanceNotice | None:
    """The notice, or None for any announcement that is not a CSI 300/500 scheduled rebalance."""
    if _TITLE_MARK not in title:
        return None
    text = _HTML_STRIP.sub("", content)
    effective_matches = _EFFECTIVE.findall(text)
    if not effective_matches:
        return None
    effective_dates = {dt.date(*(int(part) for part in match)) for match in effective_matches}
    if len(effective_dates) != 1:
        return None
    after_close = next(iter(effective_dates))
    changed: list[tuple[str, int]] = []
    for code, pattern in _CHANGED.items():
        counts = {int(match) for match in pattern.findall(text)}
        if len(counts) != 1:
            return None
        count = next(iter(counts))
        if count <= 0:
            return None
        changed.append((code, count))
    announced_at = dt.date.fromisoformat(published)
    if announced_at > after_close:
        return None
    return RebalanceNotice(
        announced_at=announced_at,
        after_close=after_close,
        changed=tuple(changed),
    )


def _read_bounded_json(response: requests.Response, url: str, deadline: float) -> object:
    encoding = response.headers.get("Content-Encoding", "").strip().lower()
    if encoding not in _IDENTITY_ENCODINGS:
        raise ValueError(f"Unexpected Content-Encoding {encoding!r} for {url}")
    raw_length = response.headers.get("Content-Length")
    if raw_length is not None:
        length_text = raw_length.strip()
        if not length_text.isascii() or not length_text.isdigit():
            raise ValueError(f"Malformed Content-Length {raw_length!r} for {url}")
        if int(length_text) > _MAX_RESPONSE_BYTES:
            raise ValueError(
                f"CSIndex announcement response exceeds {_MAX_RESPONSE_BYTES} bytes for {url}"
            )
    buf = bytearray()
    for chunk in response.iter_content(chunk_size=_CHUNK_BYTES):
        if not chunk:
            continue
        buf.extend(chunk)
        if len(buf) > _MAX_RESPONSE_BYTES:
            raise ValueError(
                f"CSIndex announcement response exceeds {_MAX_RESPONSE_BYTES} bytes for {url}"
            )
        if time.monotonic() > deadline:
            raise TimeoutError(f"CSIndex announcement budget exhausted for {url}")
    try:
        payload: object = json.loads(bytes(buf).decode("utf-8"))
    except RecursionError as exc:
        raise ValueError(f"Deeply nested JSON in CSIndex announcement response for {url}") from exc
    if not isinstance(payload, Mapping) or "data" not in payload:
        raise ValueError(f"Unexpected CSIndex announcement response shape for {url}")
    return payload["data"]


def _request(
    session: requests.Session,
    method: str,
    url: str,
    body: dict[str, JsonValue] | None,
    deadline: float,
) -> object:
    def once() -> requests.Response:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"CSIndex announcement budget exhausted for {url}")
        response = session.request(
            method,
            url,
            json=body,
            headers=_REQUEST_HEADERS,
            timeout=min(30.0, remaining),
            allow_redirects=False,
            verify=True,
            stream=True,
        )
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
        label="csindex_announcements",
    )
    with closing(response):
        if 300 <= response.status_code < 400:
            raise ValueError(f"Unexpected HTTP redirect {response.status_code} for {url}")
        response.raise_for_status()
        return _read_bounded_json(response, url, deadline)


def _require_str(mapping: Mapping[object, object], key: str) -> str:
    value = mapping[key]
    if not isinstance(value, str):
        raise TypeError(f"Expected string for CSIndex announcement field {key!r}")
    return value


def _require_positive_int(value: object) -> int:
    if isinstance(value, bool):
        raise TypeError("Expected integer announcement id, got bool")
    if isinstance(value, int):
        if not 1 <= value <= _MAX_ANNOUNCEMENT_ID:
            raise ValueError(f"Announcement id out of range: {value}")
        return value
    if isinstance(value, str):
        if _ASCII_POSITIVE_INT.fullmatch(value) is None:
            raise ValueError(f"Expected canonical positive integer announcement id, got {value!r}")
        return int(value)
    raise TypeError(f"Expected integer announcement id, got {type(value).__name__}")


def fetch_rebalance_notices(
    session: requests.Session | None = None,
) -> tuple[RebalanceNotice, ...]:
    """Scheduled rebalance notices among the newest announcements matching the title.

    Opens and closes its own stateless HTTPS session when ``session`` is None.
    """
    if session is None:
        with configure_stateless_http_session(requests.Session()) as own:
            return fetch_rebalance_notices(own)
    deadline = time.monotonic() + HTTP_RETRY_BUDGET_SECONDS
    try:
        rows = _request(
            session,
            "POST",
            f"{_BASE}/queryAnnouncementByVo",
            {
                "lang": "cn",
                "searchInput": _TITLE_MARK,
                "page": {"page": 1, "rows": _SEARCH_ROWS},
                "sortKey": "publishDate",
                "sortType": "desc",
            },
            deadline,
        )
        if not isinstance(rows, list):
            raise TypeError(f"Expected list of announcements, got {type(rows).__name__}")
        notices: list[RebalanceNotice] = []
        for row in rows[:_SEARCH_ROWS]:
            if not isinstance(row, Mapping):
                raise TypeError(f"Expected announcement row mapping, got {type(row).__name__}")
            if _TITLE_MARK not in _require_str(row, "title"):
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError("CSIndex announcement budget exhausted before detail fetch")
            announcement_id = _require_positive_int(row["id"])
            detail = _request(
                session,
                "GET",
                f"{_BASE}/queryAnnouncementById?id={announcement_id}",
                None,
                deadline,
            )
            if not isinstance(detail, Mapping):
                raise TypeError(
                    f"Expected announcement detail mapping, got {type(detail).__name__}"
                )
            notice = parse_rebalance_notice(
                _require_str(detail, "title"),
                _require_str(detail, "content"),
                _require_str(detail, "publishDate"),
            )
            if notice is not None:
                notices.append(notice)
    except (requests.RequestException, TimeoutError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(
            f"CSIndex announcements unavailable: {type(exc).__name__}: {exc}"
        ) from exc
    return tuple(notices)

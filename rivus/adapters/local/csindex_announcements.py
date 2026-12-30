"""CSIndex scheduled-rebalance announcements: the source of verified effective dates.

Only the June/December adjustment notice is read: it states "effective after the close on D"
and how many names each index swaps. Ad hoc notices ("from the delisting date") carry no date.
"""

from __future__ import annotations

import datetime as dt
import re
import time
from collections.abc import Mapping
from typing import Final

import requests

from rivus.adapters.local.http_retry import (
    HTTP_RETRY_BUDGET_SECONDS,
    TransientHTTPError,
    retry_with_budget,
)
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.catalog.csi_membership import RebalanceNotice

_BASE: Final = "https://www.csindex.com.cn/csindex-home/announcement"
_TITLE_MARK: Final = "定期调整结果"
_EFFECTIVE = re.compile(r"于(\d{4})年(\d{1,2})月(\d{1,2})日收市后生效")
_CHANGED: Final = {
    "300": re.compile(r"沪深300指数更换(\d+)只"),
    "500": re.compile(r"中证500指数更换(\d+)只"),
}
_SEARCH_ROWS: Final = 20


def parse_rebalance_notice(title: str, content: str, published: str) -> RebalanceNotice | None:
    """The notice, or None for any announcement that is not a CSI 300/500 scheduled rebalance."""
    text = re.sub(r"<[^>]*>|&nbsp;|\s", "", content)
    effective = _EFFECTIVE.search(text)
    changed = {code: found for code, p in _CHANGED.items() if (found := p.search(text))}
    if _TITLE_MARK not in title or effective is None or changed.keys() != _CHANGED.keys():
        return None
    return RebalanceNotice(
        announced_at=dt.date.fromisoformat(published),
        after_close=dt.date(*(int(part) for part in effective.groups())),
        changed=tuple((code, int(found.group(1))) for code, found in changed.items()),
    )


def _request(
    session: requests.Session, method: str, url: str, body: dict[str, JsonValue] | None
) -> object:
    def once() -> requests.Response:
        response = session.request(method, url, json=body, timeout=30, allow_redirects=False)
        if response.status_code >= 500:
            raise TransientHTTPError(f"{response.status_code} for {url}")
        return response

    response = retry_with_budget(
        once,
        transient=(
            requests.exceptions.ReadTimeout,
            requests.exceptions.ConnectionError,
            TransientHTTPError,
        ),
        deadline=time.monotonic() + HTTP_RETRY_BUDGET_SECONDS,
        label="csindex_announcements",
    )
    if 300 <= response.status_code < 400:
        raise ValueError(f"Unexpected HTTP redirect {response.status_code} for {url}")
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, Mapping) or "data" not in payload:
        raise ValueError(f"Unexpected CSIndex announcement response shape for {url}")
    return payload["data"]


def _require_str(mapping: Mapping[object, object], key: str) -> str:
    value = mapping[key]
    if not isinstance(value, str):
        raise TypeError(f"Expected string for CSIndex announcement field {key!r}")
    return value


def _require_positive_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise TypeError(f"Expected integer announcement id, got {type(value).__name__}")
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"Expected positive announcement id, got {parsed}")
    return parsed


def fetch_rebalance_notices(
    session: requests.Session | None = None,
) -> tuple[RebalanceNotice, ...]:
    """Scheduled rebalance notices among the newest announcements matching the title.

    Opens and closes its own HTTPS session when ``session`` is None.
    """
    if session is None:
        with requests.Session() as own:
            return fetch_rebalance_notices(own)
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
        )
        if not isinstance(rows, list):
            raise TypeError(f"Expected list of announcements, got {type(rows).__name__}")
        notices: list[RebalanceNotice] = []
        for row in rows[:_SEARCH_ROWS]:
            if not isinstance(row, Mapping):
                raise TypeError(f"Expected announcement row mapping, got {type(row).__name__}")
            if _TITLE_MARK not in _require_str(row, "title"):
                continue
            announcement_id = _require_positive_int(row["id"])
            detail = _request(
                session,
                "GET",
                f"{_BASE}/queryAnnouncementById?id={announcement_id}",
                None,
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

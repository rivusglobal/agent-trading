"""Errors of ``rivus.adapters.espn.market_data``."""

from __future__ import annotations

from typing import Optional


class EspnRequestError(Exception):
    """A request exhausted its attempts, or ESPN answered 403/429 repeatedly (throttled)."""

    def __init__(
        self, url: str, detail: str, throttled: bool, status_code: Optional[int] = None
    ) -> None:
        self.url = url
        self.throttled = throttled
        self.status_code = status_code
        super().__init__(f"ESPN request {url} failed: {detail}")

"""App-side readers behind :mod:`rivus.core.market_data.hooks.warmup_cause_hook`: the environment
and ``requests``."""

from __future__ import annotations

import os
from collections.abc import Mapping

import requests

from rivus.core.market_data.hooks.warmup_cause_hook import HttpExchange, WarmupCauseReaders


def _environment() -> Mapping[str, str]:
    return os.environ


def _http_exchange(cause: BaseException) -> HttpExchange | None:
    if not isinstance(cause, requests.RequestException):
        return None
    raw_url = None if cause.request is None else cause.request.url
    url = raw_url.decode("utf-8", errors="replace") if isinstance(raw_url, bytes) else raw_url
    return HttpExchange(
        status=None if cause.response is None else cause.response.status_code,
        url=url,
    )


WARMUP_CAUSE_READERS = WarmupCauseReaders(environment=_environment, http_exchange=_http_exchange)

"""The one HTTP GET of the publisher readers, and the text of an HTML page."""

from __future__ import annotations

import html
import os
import re
import time
from email.utils import parsedate_to_datetime

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from rivus.adapters.macro.constant import (
    BLS_PAUSE_SECONDS,
    BLS_ROOT_URL,
    CLIENT_MACRO_RELEASE_BLS,
    HTTP_PAUSE_SECONDS,
    HTTP_TIMEOUT_SECONDS,
    HTTP_USER_AGENT,
)
from rivus.adapters.macro.types import HttpGet, HttpPage
from rivus.core.market_data.fields.ingestion.constant import BLS_USER_AGENT_ENV
from rivus.core.market_data.fields.ingestion.errors import CredentialsNotConfiguredError

# bea.gov drops a TLS connection now and then over a few hundred sequential requests.
_RETRY = Retry(total=4, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504))


# A BLS page is asked for once, so a run's cap counts requests: only a connection that never
# carried one is retried.
_BLS_RETRY = Retry(
    total=None,
    connect=4,
    other=0,
    read=0,
    backoff_factor=1.0,
    respect_retry_after_header=False,
)


_NOT_TEXT = re.compile(r"(?s)<(script|style)[ >].*?</\1>|<[^>]+>")


def page_text(page: str) -> str:
    return " ".join(html.unescape(_NOT_TEXT.sub(" ", page)).split())


def required_text(url: str, get: HttpGet) -> str:
    """The body of ``url``, which the publisher must have."""
    page = get(url)
    if page is None:
        raise ValueError(f"publisher has no page {url}")
    return page.content.decode("utf-8", errors="replace")


def _bls_user_agent() -> str:
    agent = os.environ.get(BLS_USER_AGENT_ENV, "").strip()
    if not agent:
        raise CredentialsNotConfiguredError(
            vendor=CLIENT_MACRO_RELEASE_BLS, env_var=BLS_USER_AGENT_ENV
        )
    return agent


def publisher_get(url: str) -> HttpPage | None:
    """GET ``url``, paced; None on 404, raising on any other error status."""
    # BLS alone asks for a contact, and is read at 30 requests a minute.
    bls = url.startswith(f"{BLS_ROOT_URL}/")
    time.sleep(BLS_PAUSE_SECONDS if bls else HTTP_PAUSE_SECONDS)
    agent = _bls_user_agent() if bls else HTTP_USER_AGENT
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=_BLS_RETRY if bls else _RETRY))
        response = session.get(
            url,
            headers={"User-Agent": agent},
            timeout=HTTP_TIMEOUT_SECONDS,
            allow_redirects=not bls,
        )
    if response.status_code == requests.codes.not_found:
        return None
    response.raise_for_status()
    written = response.headers.get("Last-Modified")
    return HttpPage(response.content, parsedate_to_datetime(written) if written else None)

"""SEC EDGAR XBRL client protocol and THE User-Agent-gated EDGAR HTTP client.

Throttle (:func:`new_sec_request_limiter`): thread-safe, no burst, request starts
at least 1/10 s apart. One per ingestion run, passed by every SEC request including
the 13F ZIP fetch: a second client means a second throttle and breaks SEC fair access.

No API key, but SEC requires a real contact User-Agent: unset or placeholder
``SEC_XBRL_USER_AGENT`` raises :class:`SecUserAgentNotConfiguredError`; there is no
default.
"""

from __future__ import annotations

import functools
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Callable
from datetime import date, datetime, timezone
from typing import Mapping, Protocol, runtime_checkable
from urllib.parse import urlparse

import requests

from rivus.adapters.sec.constant import (
    HTTP_ERROR_BODY_PREFIX_CHARS,
    SEC_ARCHIVES_MISSING_KEY_BODY_MARKER,
    SEC_ARCHIVES_MISSING_KEY_STATUS,
    SEC_MAX_REQUESTS_PER_SECOND,
    SEC_PACE_CONTENTION_WARN_SECONDS,
    SEC_PACE_MAX_WAIT_SECONDS,
    SEC_PACE_PARTITION,
    SEC_SUBMISSIONS_CACHE_MAX_DOCUMENTS,
)
from rivus.adapters.sec.http_retry import get_with_transient_retry
from rivus.adapters.sec.symbol_ledger import FilerWindow, SecSymbolLedger
from rivus.adapters.sec.types import (
    SecCompanyFacts,
    SecFilingArrays,
    SecSubmissions,
    SecTickerEntry,
)
from rivus.core.market_data.backend_hook import require_coordination_backend_factory
from rivus.core.market_data.fetch.pacer import TokenBucketRateLimiter
from rivus.core.market_data.fields.ingestion.constant import SEC_XBRL_USER_AGENT_ENV
from rivus.core.market_data.fields.ingestion.errors import (
    HttpStatusError,
    require_sec_contact,
)
from rivus.core.market_data.fields.ingestion.source_manifest import ClientKey, SharedClientPool
from rivus.core.market_data.paths import get_storage_backend

logger = logging.getLogger(__name__)

# Public SEC EDGAR endpoints. The ticker->CIK map is a single JSON document; the
# companyfacts endpoint keys the CIK zero-padded to 10 digits.
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_COMPANYFACTS_URL_TEMPLATE = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
# The submissions endpoint keys the CIK zero-padded the same way; its overflow
# pages are addressed by the bare document name EDGAR publishes in
# ``filings.files[].name``.
_SEC_SUBMISSIONS_URL_TEMPLATE = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
_SEC_SUBMISSIONS_PAGE_URL_TEMPLATE = "https://data.sec.gov/submissions/{document_name}"
# EDGAR's per-day filing index: one file lists every filing of one day.
_SEC_DAILY_INDEX_URL_TEMPLATE = (
    "https://www.sec.gov/Archives/edgar/daily-index/{year}/QTR{quarter}/form.{stamp}.idx"
)
# EDGAR's per-filing SGML header carrying point-in-time filer metadata (e.g. ASSIGNED-SIC).
_SEC_FILING_HEADER_URL_TEMPLATE = (
    "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodashes}/{accession}.hdr.sgml"
)
_SEC_ACCESSION_RE = re.compile(r"^[0-9-]+$")
_HTTP_NOT_FOUND = 404

_HTTP_TIMEOUT_SECONDS = 20

# The catalog-canonical US-equity instrument-id prefix. ``prewarm_field_data``
# dispatches availability-row ids verbatim (``us_equity:AAPL``) while the
# ingestion CLI passes bare tickers (``AAPL``); EDGAR's ticker map knows only the
# bare form, so ``resolve_cik`` strips this prefix when present.
_US_EQUITY_ID_PREFIX = "us_equity:"


def sec_user_agent() -> str:
    """The operator's own SEC contact; raises when ``SEC_XBRL_USER_AGENT`` is unset."""
    return require_sec_contact(os.environ.get(SEC_XBRL_USER_AGENT_ENV))


@runtime_checkable
class SecXbrlClient(Protocol):
    """Resolves a ticker to a CIK and fetches raw SEC companyfacts JSON."""

    def resolve_cik(self, symbol: str) -> int:
        """Return the numeric CIK for ``symbol`` or raise if it is unknown."""
        ...

    def filers(self, symbol: str) -> tuple[FilerWindow, ...]:
        """Every holder of ``symbol``, oldest first; raises if there was never one."""
        ...

    def ticker_cik_map(self) -> Mapping[str, int]:
        """Upper-case bare ticker -> CIK for every registrant."""
        ...

    def fetch_companyfacts(self, cik: int) -> SecCompanyFacts | None:
        """Return the raw companyfacts JSON for ``cik``; ``None`` when the issuer has none (404)."""
        ...


class HttpSecXbrlClient:
    """THE SEC EDGAR HTTP client for XBRL companyfacts and submissions.

    Raises :class:`SecUserAgentNotConfiguredError` without a real ``SEC_XBRL_USER_AGENT``
    (or ``user_agent``). At most 10 request starts/sec through ``limiter``, so one
    instance is built per run and shared. Thread-safe; ``session`` is injectable.
    """

    def __init__(
        self,
        user_agent: str | None = None,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        limiter: TokenBucketRateLimiter | None = None,
        ledger: SecSymbolLedger | None = None,
    ) -> None:
        self._ledger = ledger
        candidate = (
            user_agent if user_agent is not None else os.environ.get(SEC_XBRL_USER_AGENT_ENV)
        )
        self._user_agent = require_sec_contact(candidate)
        self._session = session or requests.Session()
        # An ingestion run passes its one pooled limiter (shared_sec_edgar_client); a client
        # built on its own (tests, prewarm) gets its own, exactly as before.
        self._limiter = limiter or new_sec_request_limiter(sleep)
        self._ticker_map_lock = threading.Lock()
        self._sleep = sleep
        # The ticker->CIK map is one multi-megabyte document covering EVERY
        # registrant, so it is fetched once per client and held for the life of
        # the (short-lived) job run — a 104-symbol universe would otherwise
        # download it 104 times. A cache of one immutable document, not a
        # fallback: an unresolvable symbol still raises.
        self._ticker_map: dict[str, int] | None = None
        # Submissions documents (main + overflow pages) by URL, one bounded LRU each, per instance:
        # Form 4 and MD&A fetch each quarter separately and would otherwise re-download the
        # same CIK's documents once per quarter. A raised fetch (HttpStatusError, retries
        # exhausted) is not cached, so the next call re-requests. Callers must not mutate the
        # returned dict. A fresh client (the next run) refetches, so an open quarter is never
        # served a stale document across runs.
        cached = functools.lru_cache(maxsize=SEC_SUBMISSIONS_CACHE_MAX_DOCUMENTS)
        self._main_document = cached(self._get_main_document)
        self._page_document = cached(self._get_page_document)

    def resolve_cik(self, symbol: str) -> int:
        """The CIK now holding a bare ticker OR ``us_equity:``-prefixed id (or its last)."""
        return self.filers(symbol)[-1].cik

    def filers(self, symbol: str) -> tuple[FilerWindow, ...]:
        """The symbol's holders from the dated ledger.

        Normalizes class-share dot separators (e.g. ``BRK.B`` -> ``BRK-B``) to match SEC
        EDGAR's hyphenated ticker convention. An unknown symbol still raises ``KeyError``
        (no silent fallback, no fuzzy match).
        """
        self.ticker_cik_map()
        ticker = symbol.removeprefix(_US_EQUITY_ID_PREFIX).strip().upper().replace(".", "-")
        found = self._symbol_ledger().filers(ticker)
        if not found:
            raise KeyError(f"SEC symbol ledger has no filer for symbol {symbol!r}")
        return found

    def _symbol_ledger(self) -> SecSymbolLedger:
        if self._ledger is None:
            self._ledger = SecSymbolLedger(get_storage_backend())
        return self._ledger

    def ticker_cik_map(self) -> Mapping[str, int]:
        """Upper-case bare ticker -> CIK for every registrant (fetched once per client)."""
        # Locked so concurrent entries download the multi-megabyte map once, not once each.
        with self._ticker_map_lock:
            if self._ticker_map is None:
                response = self._send(SEC_TICKERS_URL)
                self._raise_unless_ok(SEC_TICKERS_URL, response)
                payload: dict[str, SecTickerEntry] = response.json()
                listed = {
                    str(entry["ticker"]).upper(): int(entry["cik_str"])
                    for entry in payload.values()
                }
                self._symbol_ledger().observe(listed, datetime.now(timezone.utc).date())
                self._ticker_map = listed
            return self._ticker_map

    def fetch_daily_index(self, day: date) -> str | None:
        """EDGAR's ``form.<YYYYMMDD>.idx`` for ``day``; ``None`` when the file does not exist."""
        url = _SEC_DAILY_INDEX_URL_TEMPLATE.format(
            year=day.year, quarter=(day.month - 1) // 3 + 1, stamp=day.strftime("%Y%m%d")
        )
        response = self._send(url)
        if response.status_code == _HTTP_NOT_FOUND or (
            response.status_code == SEC_ARCHIVES_MISSING_KEY_STATUS
            and SEC_ARCHIVES_MISSING_KEY_BODY_MARKER in response.text
        ):
            return None
        self._raise_unless_ok(url, response)
        return response.text

    def fetch_filing_header(self, cik: int, accession: str) -> str | None:
        """EDGAR's ``{accession}.hdr.sgml`` header; ``None`` when the file does not exist."""
        cleaned = accession.strip()
        accession_nodashes = cleaned.replace("-", "")
        if (
            isinstance(cik, bool)
            or cik <= 0
            or not cleaned
            or not accession_nodashes
            or _SEC_ACCESSION_RE.fullmatch(cleaned) is None
        ):
            raise ValueError(
                f"Invalid SEC CIK ({cik!r}) or accession ({accession!r}) for filing header fetch"
            )
        url = _SEC_FILING_HEADER_URL_TEMPLATE.format(
            cik=cik, accession_nodashes=accession_nodashes, accession=cleaned
        )
        response = self._send(url)
        if response.status_code == _HTTP_NOT_FOUND or (
            response.status_code == SEC_ARCHIVES_MISSING_KEY_STATUS
            and SEC_ARCHIVES_MISSING_KEY_BODY_MARKER in response.text
        ):
            return None
        self._raise_unless_ok(url, response)
        return response.content.decode("latin-1")

    def fetch_companyfacts(self, cik: int) -> SecCompanyFacts | None:
        """The CIK's companyfacts JSON; ``None`` on HTTP 404 (the issuer has no XBRL facts)."""
        url = SEC_COMPANYFACTS_URL_TEMPLATE.format(cik=cik)
        response = self._send(url)
        if response.status_code == _HTTP_NOT_FOUND:
            return None
        self._raise_unless_ok(url, response)
        return response.json()

    def fetch_submissions(self, cik: int) -> SecSubmissions:
        """The CIK's main submissions document, cached for this client's lifetime (bounded)."""
        return self._main_document(_SEC_SUBMISSIONS_URL_TEMPLATE.format(cik=cik))

    def fetch_submissions_page(self, document_name: str) -> SecFilingArrays:
        """One overflow submissions page, cached like :meth:`fetch_submissions`."""
        return self._page_document(
            _SEC_SUBMISSIONS_PAGE_URL_TEMPLATE.format(document_name=document_name)
        )

    def fetch_raw_document(self, url: str) -> bytes:
        """Fetch a non-JSON EDGAR document through the same throttle and User-Agent.

        Any URL not on ``www.sec.gov`` is rejected, so this cannot become an SSRF fetcher.
        """
        host = urlparse(url).hostname
        if host != "www.sec.gov":
            raise ValueError(
                f"fetch_raw_document only fetches www.sec.gov URLs, got host {host!r}: {url!r}"
            )
        response = self._send(url)
        self._raise_unless_ok(url, response)
        return response.content

    def _get_main_document(self, url: str) -> SecSubmissions:
        response = self._send(url)
        self._raise_unless_ok(url, response)
        return response.json()

    def _get_page_document(self, url: str) -> SecFilingArrays:
        response = self._send(url)
        self._raise_unless_ok(url, response)
        return response.json()

    def _send(self, url: str) -> requests.Response:
        """The one throttled GET every EDGAR request goes through.

        Transient faults retry (see :func:`get_with_transient_retry`), each attempt
        throttled. No deadline is passed: the worst case stays inside the run's stop margin.
        """
        return get_with_transient_retry(
            lambda: self._session.get(
                url, headers={"User-Agent": self._user_agent}, timeout=_HTTP_TIMEOUT_SECONDS
            ),
            url,
            self._sleep,
            before_attempt=self._limiter.wait,
        )

    @staticmethod
    def _raise_unless_ok(url: str, response: requests.Response) -> None:
        if not (200 <= response.status_code < 300):
            raise HttpStatusError(
                f"SEC EDGAR request to {url} failed with HTTP {response.status_code}: "
                f"{response.text[:HTTP_ERROR_BODY_PREFIX_CHARS]}",
                http_status=response.status_code,
            )


def new_sec_request_limiter(sleep: Callable[[float], None]) -> TokenBucketRateLimiter:
    """SEC's fair-access pace: request starts at least ``1 / SEC_MAX_REQUESTS_PER_SECOND`` apart.

    Burst 1, so no two starts are closer than the interval in any window, from any thread:
    the bucket reserves the slot and sleeps under its lock.
    """
    return TokenBucketRateLimiter(
        rate=SEC_MAX_REQUESTS_PER_SECOND, burst=1, clock=time.monotonic, sleep=sleep
    )


class SharedSecPace(TokenBucketRateLimiter):
    """The process pace plus one SEC pace for every process on the coordination store.

    A request takes one of ``SEC_MAX_REQUESTS_PER_SECOND`` claims that each last a second, so
    a daily job and a rebuild together start no more than that in any second. Without a shared
    store (a local run) the process pace is the only one.
    """

    def __init__(
        self,
        sleep: Callable[[float], None],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(rate=SEC_MAX_REQUESTS_PER_SECOND, burst=1, clock=clock, sleep=sleep)
        self._next_slot = 0

    def wait(self, tokens: int = 1) -> None:
        super().wait(tokens)
        backend = require_coordination_backend_factory()(SEC_PACE_PARTITION)
        if backend is None:
            return
        owner, slots = uuid.uuid4().hex, int(SEC_MAX_REQUESTS_PER_SECOND)
        started = self._clock()
        warned = False
        while True:
            for offset in range(slots):
                slot = (self._next_slot + offset) % slots
                if backend.try_claim(f"slot-{slot}", owner=owner, ttl_seconds=1):
                    self._next_slot = slot + 1
                    return
            waited = self._clock() - started
            if waited >= SEC_PACE_MAX_WAIT_SECONDS:
                raise TimeoutError(
                    f"SharedSecPace timed out after {waited:.1f}s waiting for a "
                    f"{SEC_PACE_PARTITION!r} slot"
                )
            if not warned and waited >= SEC_PACE_CONTENTION_WARN_SECONDS:
                warned = True
                logger.warning(
                    "sec_shared_pace_contention",
                    extra={"partition": SEC_PACE_PARTITION, "waited_seconds": round(waited, 2)},
                )
            self._sleep(1 / SEC_MAX_REQUESTS_PER_SECOND)


def sec_request_limiter(clients: SharedClientPool) -> TokenBucketRateLimiter:
    """The run's ONE SEC limiter; every SEC request of an ingestion run passes it."""
    return clients.get(ClientKey.SEC_REQUEST_LIMITER, lambda: SharedSecPace(time.sleep))


def shared_sec_edgar_client(clients: SharedClientPool) -> HttpSecXbrlClient:
    """The run's one EDGAR client, paced by the run's one SEC limiter."""
    return clients.get(
        ClientKey.SEC_EDGAR, lambda: HttpSecXbrlClient(limiter=sec_request_limiter(clients))
    )

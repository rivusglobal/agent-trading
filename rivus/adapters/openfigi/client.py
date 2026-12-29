"""OpenFIGI CUSIP-to-ticker client: the keyless fallback behind Polygon.

Maps US common-stock and REIT CUSIPs only. Any non-2xx (including 429) or transport
fault raises ``ConnectionError`` so the fallback chain moves on; unknown CUSIPs, and
those whose listings disagree on the ticker, are absent from the result (an ADR,
preferred or delisted name needs a hand-verified crosswalk row). Pacing is per
instance, not a per-IP guarantee.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable
from typing import Any

import requests

from rivus.adapters.local.http import vendor_key
from rivus.adapters.openfigi.constant import (
    ISIN_KEY_LENGTH,
    OPENFIGI_API_KEY_ENV,
    OPENFIGI_API_KEY_JOBS_PER_REQUEST,
    OPENFIGI_EQUITY_SECURITY_TYPES,
    OPENFIGI_HTTP_TIMEOUT_SECONDS,
    OPENFIGI_MAPPING_URL,
    OPENFIGI_MIN_REQUEST_INTERVAL_SECONDS,
)
from rivus.core.market_data.bars.ensure.deadline import NO_DEADLINE, EnsureDeadline
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fields.ingestion.constant import OPENFIGI_JOBS_PER_REQUEST

logger = logging.getLogger(__name__)

# A US ticker with an optional share-class suffix (BRK.B, BF-B, BRK/B). Anything else from the
# vendor is dropped, so a garbled answer leaves the CUSIP unresolved instead of entering the shared
# crosswalk overlay.
_TICKER = re.compile(r"[A-Z0-9]{1,6}([./-][A-Z0-9]{1,2})?")


class OpenFigiCusipClient:
    """``session``, ``sleep`` and ``monotonic`` are injectable for tests.

    ``deadline`` bounds every request timeout and pacing sleep; ``BasketDeadlineExpiredError`` once
    nothing is left.
    """

    def __init__(
        self,
        api_key: str | None = None,
        session: requests.Session | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        deadline: EnsureDeadline = NO_DEADLINE,
    ) -> None:
        self._api_key = vendor_key(
            api_key if api_key is not None else os.environ.get(OPENFIGI_API_KEY_ENV, "")
        )
        self._session = session or requests.Session()
        self._sleep = sleep
        self._monotonic = monotonic
        self._deadline = deadline
        self._last_request_at: float | None = None

    @property
    def has_api_key(self) -> bool:
        """Whether this client was configured with a non-empty OpenFIGI API key."""
        return bool(self._api_key)

    @property
    def batch_size(self) -> int:
        """Maximum mapping jobs per POST request (100 with API key, 10 keyless)."""
        return OPENFIGI_API_KEY_JOBS_PER_REQUEST if self._api_key else OPENFIGI_JOBS_PER_REQUEST

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(has_api_key={self.has_api_key}, batch_size={self.batch_size})"
        )

    def map_cusips(self, cusips: list[str]) -> dict[str, str]:
        unique = list(dict.fromkeys(cusips))
        resolved: dict[str, str] = {}
        self._resolve_pass(unique, resolved, include_unlisted=False)
        still_missing = [cusip for cusip in unique if cusip not in resolved]
        if still_missing:
            self._resolve_pass(still_missing, resolved, include_unlisted=True)
        return resolved

    def _resolve_pass(
        self,
        cusips: list[str],
        resolved: dict[str, str],
        *,
        include_unlisted: bool,
    ) -> None:
        step = self.batch_size
        for i in range(0, len(cusips), step):
            batch = cusips[i : i + step]
            for cusip, answer in zip(
                batch, self._post(batch, include_unlisted=include_unlisted), strict=True
            ):
                ticker = _ticker_of(answer)
                if ticker is not None:
                    resolved[cusip] = ticker
                    logger.info(
                        "openfigi_cusip_mapped",
                        extra={
                            "cusip": cusip,
                            "ticker": ticker,
                            "include_unlisted": include_unlisted,
                        },
                    )

    def _post(self, batch: list[str], *, include_unlisted: bool = False) -> list[dict[str, Any]]:
        if self._last_request_at is not None:
            wait = OPENFIGI_MIN_REQUEST_INTERVAL_SECONDS - (
                self._monotonic() - self._last_request_at
            )
            if wait > 0:
                self._sleep(self._deadline.sleep_budget(wait))
        jobs = [
            {
                "idType": "ID_ISIN" if len(key) == ISIN_KEY_LENGTH else "ID_CUSIP",
                "idValue": key,
                "exchCode": "US",
                **({"includeUnlistedEquities": True} if include_unlisted else {}),
            }
            for key in batch
        ]
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["X-OPENFIGI-APIKEY"] = self._api_key
        # try/except confined to the HTTP boundary (indeterministic I/O).
        try:
            response = self._session.post(
                OPENFIGI_MAPPING_URL,
                json=jobs,
                headers=headers,
                timeout=self._deadline.request_timeout(OPENFIGI_HTTP_TIMEOUT_SECONDS, "OpenFIGI"),
            )
        except requests.RequestException as exc:
            raise ConnectionError(f"OpenFIGI request failed: {stored_class_name(exc)}") from exc
        finally:
            self._last_request_at = self._monotonic()
        if not 200 <= response.status_code < 300:
            raise ConnectionError(f"OpenFIGI request failed with HTTP {response.status_code}")
        try:
            body = response.json()
        except ValueError as exc:
            raise ConnectionError("OpenFIGI returned a body that is not JSON") from exc
        if (
            not isinstance(body, list)
            or len(body) != len(batch)
            or not all(isinstance(answer, dict) for answer in body)
        ):
            raise ConnectionError("OpenFIGI returned an answer that does not match the request")
        return body


def _ticker_of(answer: dict[str, Any]) -> str | None:
    """The ticker every listing agrees on, in Polygon's dotted share-class form (``BRK/B`` ->
    ``BRK.B``).

    No ticker when the vendor gives none, gives a malformed one, or its listings disagree: a CUSIP
    that cannot be resolved unambiguously stays unresolved (and fails loudly upstream).
    """
    listings = answer.get("data")
    if not isinstance(listings, list) or not listings:
        return None
    tickers = {
        listing.get("ticker") if isinstance(listing, dict) else None
        for listing in listings
        if isinstance(listing, dict)
        and listing.get("securityType2") in OPENFIGI_EQUITY_SECURITY_TYPES
    }
    if len(tickers) != 1:
        return None
    (ticker,) = tickers
    if not isinstance(ticker, str) or _TICKER.fullmatch(ticker) is None:
        return None
    return ticker.replace("/", ".")

"""The N-PORT index basket as an ordinary ensure client, fetched inline.

A request ``(us_equity:SPY, "nport", [as_of, as_of + 1d))`` asks that a snapshot
FILED on or before ``as_of`` is stored. Otherwise the missing span is fetched through
``publish_basket`` within one wall-clock deadline and stored. Nothing that old is
SOURCE_EMPTY (a durable sentinel); deadline, EDGAR errors and unresolved CUSIPs are
FAILED with nothing written, never an empty or substituted basket.
"""

from __future__ import annotations

import logging
import threading
from datetime import date, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Iterable, Sequence

import requests

from rivus.adapters.sec.basket_publisher import publish_basket
from rivus.core.infra.storage.base import StorageWriteConflictError
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.constant import (
    BASKET_ENSURE_DEADLINE_SECONDS,
    UNSUPPORTED_REASON_NPORT_BASKET_ETF,
)
from rivus.core.market_data.bars.ensure.deadline import EnsureDeadline
from rivus.core.market_data.bars.ensure.fetcher import Dataset
from rivus.core.market_data.bars.ensure.outcome import (
    Outcome,
    OutcomeStatus,
    fetch_failed_outcome,
)
from rivus.core.market_data.baskets.client import BasketClient
from rivus.core.market_data.baskets.errors import BasketDeadlineExpiredError
from rivus.core.market_data.baskets.publish_targets import BasketPublishTargets
from rivus.core.market_data.baskets.types import BasketPublishRequest
from rivus.core.market_data.closure.types import SkipCause
from rivus.core.market_data.constant import BASKET_ENSURE_LOOKBACK_DAYS
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_NPORT_BASKET,
    NPORT_BASKET_SCHEDULED_ETFS,
)
from rivus.core.market_data.instruments.crosswalk_types import UnresolvedCusipsError

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend

logger = logging.getLogger(__name__)

# One fetch per ETF at a time in this process: the loser re-checks and finds the span stored.
_FETCH_LOCKS: dict[str, threading.Lock] = {
    etf: threading.Lock() for etf in NPORT_BASKET_SCHEDULED_ETFS
}


def stored_earliest_filed(etf_instrument_id: str) -> date | None:
    """UTC date of the earliest stored snapshot's filing, or ``None`` when none is stored."""
    return BasketClient().earliest_filed_date_if_stored(etf_instrument_id)


def _fetch_failed(request: BarEnsureRequest, as_of: datetime, cause: BaseException) -> Outcome:
    """The FAILED outcome, logged with its type and the already-redacted text only."""
    failed = fetch_failed_outcome(request, as_of, cause)
    logger.warning(
        "index_basket_ensure_failed",
        extra={
            "etf": request.instrument_id,
            "error_type": stored_class_name(cause),
            "error": failed.detail,
        },
    )
    return failed


class NportBasketFetcher:
    # Nothing filed that old stays true until the source back-fills: remembered (TTL-bounded).
    dataset = Dataset(CLIENT_NPORT_BASKET, lag_guarded=False, remembers_empty=True)

    def __init__(self, backend: "StorageBackend", deadline: EnsureDeadline) -> None:
        self._backend = backend
        self._deadline = deadline

    def find_stored(self, request: BarEnsureRequest) -> Outcome | None:
        earliest = stored_earliest_filed(request.instrument_id)
        if earliest is None or earliest > request.window_start.date():
            return None
        return Outcome(
            request,
            OutcomeStatus.PRESENT,
            earliest.isoformat(),
            None,
            f"stored basket, earliest filing {earliest}",
        )

    def fetch_and_store(
        self, batch: Sequence[BarEnsureRequest], as_of: datetime
    ) -> Iterable[Outcome]:
        return (self._fetch_one(request, as_of) for request in batch)

    def _result(
        self,
        request: BarEnsureRequest,
        status: OutcomeStatus,
        as_of: datetime,
        detail: str,
        version_id: str | None = None,
    ) -> Outcome:
        if status is OutcomeStatus.FAILED:
            logger.warning(
                "index_basket_ensure_failed",
                extra={"etf": request.instrument_id, "error_type": "deadline", "error": detail},
            )
            return Outcome(request, status, None, as_of, detail, skip_cause=SkipCause.FETCH_FAILED)
        return Outcome(request, status, version_id, as_of, detail)

    def _fetch_one(self, request: BarEnsureRequest, as_of: datetime) -> Outcome:
        etf = request.instrument_id
        if etf not in NPORT_BASKET_SCHEDULED_ETFS:
            return self._result(
                request, OutcomeStatus.EMPTY, as_of, UNSUPPORTED_REASON_NPORT_BASKET_ETF
            )
        lock = _FETCH_LOCKS[etf]
        # A waiter never outlives the budget: the holder may be mid-fetch for the whole deadline.
        if not lock.acquire(timeout=max(0.0, self._deadline.remaining())):
            return self._result(request, OutcomeStatus.FAILED, as_of, "deadline")
        try:
            return self._fetch_locked(request, as_of)
        finally:
            lock.release()

    def _fetch_locked(self, request: BarEnsureRequest, as_of: datetime) -> Outcome:
        etf = request.instrument_id
        start = request.window_start.date()
        stored = self.find_stored(request)
        if stored is not None:
            return stored
        if self._deadline.expired():
            return self._result(request, OutcomeStatus.FAILED, as_of, "deadline")
        earliest = stored_earliest_filed(etf)
        today = as_of.astimezone(timezone.utc).date()
        try:
            publish_basket(
                BasketPublishRequest(
                    etf_instrument_id=etf,
                    start=start - timedelta(days=BASKET_ENSURE_LOOKBACK_DAYS),
                    end=today if earliest is None else earliest,
                    today=today,
                    deadline=self._deadline,
                ),
                BasketPublishTargets(client=BasketClient(), backend=self._backend),
            )
        except BasketDeadlineExpiredError:
            return self._result(request, OutcomeStatus.FAILED, as_of, "deadline")
        except StorageWriteConflictError as exc:
            winner = self.find_stored(request)
            return _fetch_failed(request, as_of, exc) if winner is None else winner
        except (requests.RequestException, UnresolvedCusipsError) as exc:
            return _fetch_failed(request, as_of, exc)
        after = stored_earliest_filed(etf)
        if after is None or after > start:
            return self._result(
                request,
                OutcomeStatus.EMPTY,
                as_of,
                "no N-PORT snapshot filed on or before "
                f"{start} (earliest filing: {after or 'none'})",
            )
        return self._result(
            request, OutcomeStatus.FETCHED, as_of, f"earliest filing {after}", after.isoformat()
        )


def production_nport_basket_fetcher(backend: "StorageBackend") -> NportBasketFetcher:
    """One ensurer per resolve: it owns that resolve's wall-clock deadline."""
    return NportBasketFetcher(backend, EnsureDeadline.after(BASKET_ENSURE_DEADLINE_SECONDS))

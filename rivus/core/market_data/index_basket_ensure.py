"""``ensure_index_basket_covers``: the one call that makes an index's basket answer a
window start.

A covered start returns at once; one that can never be covered (not fetched on
demand, future, before the first N-PORT filing) is refused before any fetch;
otherwise ``nport_basket`` fetches inline within a deadline and stores it. The
sandbox child only reads.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, time, timedelta, timezone
from typing import TYPE_CHECKING

from rivus.core.contracts.rivus_constant import SP500_INDEX_ID, SP500_MEMBERSHIP_STORE_ID
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.constant import NPORT_BASKET_FREQUENCY
from rivus.core.market_data.bars.ensure.ensure import ensure
from rivus.core.market_data.bars.ensure.fetcher import Fetcher
from rivus.core.market_data.bars.ensure.outcome import OutcomeStatus
from rivus.core.market_data.baskets.client import BasketClient
from rivus.core.market_data.baskets.errors import (
    BasketCoverageUnavailableError,
    BasketNotOnDemandError,
)
from rivus.core.market_data.constant import NPORT_FIRST_FILING_FLOOR
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_NPORT_BASKET,
    NPORT_BASKET_SCHEDULED_ETFS,
)
from rivus.core.market_data.hooks.live_fetch_hook import process_egress
from rivus.core.market_data.utc_today import utc_today

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend


def ensure_index_basket_covers(
    etf_instrument_id: str,
    as_of: date,
    *,
    backend: "StorageBackend",
    ensurer: Fetcher,
    on_fetched: Callable[[], None],
) -> OutcomeStatus:
    """``PRESENT`` / ``FETCHED`` when ``as_of`` is covered; otherwise raises.

    ``BasketCoverageUnavailableError`` / ``ValueError`` for an uncoverable start (422),
    ``EgressDeniedError`` for a miss in the sandbox child, ``BarEnsureFailedError`` for a
    failed fetch (503). ``on_fetched`` runs after new filings are stored.
    """
    if etf_instrument_id == SP500_MEMBERSHIP_STORE_ID:
        return _require_sp500_covers(as_of)
    window_start = datetime.combine(as_of, time.min, tzinfo=timezone.utc)
    request = BarEnsureRequest(
        CLIENT_NPORT_BASKET,
        etf_instrument_id,
        NPORT_BASKET_FREQUENCY,
        window_start,
        window_start + timedelta(days=1),
    )
    if ensurer.find_stored(request) is not None:
        return OutcomeStatus.PRESENT
    process_egress().require(
        f"fetching the basket for {etf_instrument_id!r}, which does not cover {as_of}"
    )
    if etf_instrument_id not in NPORT_BASKET_SCHEDULED_ETFS:
        raise BasketNotOnDemandError(
            f"{etf_instrument_id!r} has no snapshot filed on or before {as_of} and is not fetched "
            f"on demand (on-demand indices: {', '.join(NPORT_BASKET_SCHEDULED_ETFS)})"
        )
    if as_of > utc_today():
        raise ValueError(
            f"{etf_instrument_id!r} membership cannot be resolved for {as_of}: that start is "
            f"in the future"
        )
    if as_of < NPORT_FIRST_FILING_FLOOR:
        raise BasketCoverageUnavailableError(
            etf_instrument_id,
            as_of,
            BasketClient().earliest_filed_date_if_stored(etf_instrument_id),
        )
    report = ensure(
        [request],
        {CLIENT_NPORT_BASKET: ensurer},
        backend,
        datetime.now(timezone.utc),
    )
    (result,) = report.results
    if result.status is OutcomeStatus.EMPTY:
        raise BasketCoverageUnavailableError(
            etf_instrument_id,
            as_of,
            BasketClient().earliest_filed_date_if_stored(etf_instrument_id),
        )
    report.require_all()
    if result.status is OutcomeStatus.FETCHED:
        on_fetched()
    return result.status


def _require_sp500_covers(as_of: date) -> OutcomeStatus:
    """The S&P 500 list is published whole by the daily job, so there is nothing to fetch here."""
    earliest = BasketClient().earliest_filed_date_if_stored(SP500_MEMBERSHIP_STORE_ID)
    if earliest is None:
        raise BasketNotOnDemandError(
            f"{SP500_INDEX_ID!r}: the S&P 500 membership list has not been published yet "
            "(the daily nport_basket job publishes it)"
        )
    if as_of < earliest:
        raise BasketCoverageUnavailableError(SP500_INDEX_ID, as_of, earliest)
    return OutcomeStatus.PRESENT

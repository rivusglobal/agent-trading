"""Backtest submit refuses a run whose rolling-direction underlyings have no contract.

A ``<coin>-updown`` filter for a coin Polymarket never listed would complete as a 0-position run.
The runner keeps the empty-slice contract for chunks (a chunk before a listing date is
legitimately empty); this judges the PARENT request once, before any chunk is dispatched, through
the same discovery path and per-date cache the worker later reuses.

The probe is bounded: a few sampled UTC dates per filter, never every date. A filter counts as
empty only when discovery returned ``[]`` normally on every sampled date; a transport error or
an unconfirmed-empty date propagates so the caller can answer retryably. A request is refused
only when ALL its probed filters are empty; with a mix the empty ones are logged and the run
proceeds. Discovery has no read-only mode: a probed date writes its per-date cache (and any
found specs the catalog) exactly as the worker's own backfill would; ``best_effort=True`` only
keeps a store-write failure from failing the submit, the worker repeats the write fail-loud.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Coroutine, Optional

from rivus.adapters.polymarket.discovery.spec_discovery import PolymarketSpecDiscovery
from rivus.adapters.polymarket.discovery.universe_resolver import (
    VENUE_CRYPTO_ASSET_CLASS,
    asset_class_for_filter,
    is_fixed_cadence_rolling_direction_filter,
)
from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.intraday.constant import (
    MAX_FILTERS_PROBED,
    MAX_SAMPLED_DATES,
    PROBE_DEADLINE_SECONDS,
)
from rivus.core.market_data.paths import get_storage_backend, get_trading_bot_root
from rivus.core.prediction_markets.discovery.prediction_universe_filter import (
    PredictionUniverseFilter,
)
from rivus.core.prediction_markets.discovery.types import (
    IntradayBackfillRange,
    SpecDiscoveryConfig,
)
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule

logger = logging.getLogger(__name__)


def _run_in_fresh_thread(coro: Coroutine[Any, Any, None]) -> None:
    """Run a coroutine to completion on its own thread, so a caller already inside an event
    loop never nests ``asyncio.run``."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(asyncio.run, coro).result()


@contextmanager
def connected_discovery() -> Iterator[PolymarketSpecDiscovery]:
    """A connected spec discovery on the worker's own storage backend and seed path."""
    client = PolymarketDataClient()
    _run_in_fresh_thread(client.connect())
    try:
        yield PolymarketSpecDiscovery(
            client=client,
            storage_backend=get_storage_backend(),
            config=SpecDiscoveryConfig(),
            seed_path=get_trading_bot_root() / "prediction_markets" / "spec_seed.json",
        )
    finally:
        _run_in_fresh_thread(client.disconnect())


def capture_fee_schedules_connected(condition_ids: frozenset[str]) -> list[VenueFeeSchedule]:
    """Fetch the Gamma fee schedules of ``condition_ids`` and persist them (see
    ``PolymarketSpecDiscovery.capture_fee_schedules``)."""
    with connected_discovery() as discovery:
        return discovery.capture_fee_schedules(condition_ids)


def sampled_dates(start: datetime, end: datetime) -> list[datetime]:
    """The first and last UTC dates of ``[start, end]`` plus evenly spaced ones, at most
    ``MAX_SAMPLED_DATES`` in all."""
    first = start.replace(hour=0, minute=0, second=0, microsecond=0)
    n_days = (end.replace(hour=0, minute=0, second=0, microsecond=0) - first).days + 1
    if n_days < 1:
        raise ValueError(f"end must not precede start, got start={start!r}, end={end!r}")
    offsets = {round(i * (n_days - 1) / (MAX_SAMPLED_DATES - 1)) for i in range(MAX_SAMPLED_DATES)}
    return [first + timedelta(days=offset) for offset in sorted(offsets) if offset < n_days]


class IntradayCoverageRequestError(ValueError):
    """The request's ``prediction_universes`` is not a list of filter objects."""


def _filter_objects(resolved_execution: Mapping[str, JsonValue]) -> list[dict[str, JsonValue]]:
    universes = resolved_execution.get("prediction_universes") or []
    if not isinstance(universes, list):
        raise IntradayCoverageRequestError("prediction_universes must be a list of filters")
    filters = [filt for filt in universes if isinstance(filt, dict)]
    if len(filters) != len(universes):
        raise IntradayCoverageRequestError("each prediction_universes filter must be an object")
    return filters


def intraday_coverage_refusal(
    resolved_execution: Mapping[str, JsonValue],
    start_date: str,
    end_date: str,
) -> Optional[str]:
    """The refusal text when every probed rolling-direction filter has no contract on any
    sampled date of the window, or ``None``.

    Raises ``requests.RequestException``, ``TimeoutError``, ``ConnectionError`` or
    ``IntradayBackfillUnconfirmedAfterMaxAttemptsError`` when discovery could not answer (a
    probe past ``PROBE_DEADLINE_SECONDS`` raises ``TimeoutError``; the deadline is checked
    between dates, so one date's fetch can overshoot it), and ``ValueError`` for a malformed
    request.
    """
    by_cadence: dict[tuple[str, int], dict[str, JsonValue]] = {}
    for filt_dict in _filter_objects(resolved_execution):
        if (
            asset_class_for_filter(filt_dict) == VENUE_CRYPTO_ASSET_CLASS
            and filt_dict.get("underlying") is not None
            and is_fixed_cadence_rolling_direction_filter(filt_dict)
        ):
            filt = PredictionUniverseFilter.from_dict(filt_dict)
            assert filt.underlying is not None and filt.min_duration_minutes is not None
            by_cadence.setdefault((filt.underlying, filt.min_duration_minutes), filt_dict)
    filters = list(by_cadence.values())
    if not filters:
        return None
    if len(filters) > MAX_FILTERS_PROBED:
        logger.warning(
            "backtest_submit_intraday_coverage_skipped",
            extra={"filters": len(filters), "max_filters": MAX_FILTERS_PROBED},
        )
        return None
    start = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
    end = datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc)
    dates = sampled_dates(start, end)
    deadline = time.monotonic() + PROBE_DEADLINE_SECONDS
    empty: list[PredictionUniverseFilter] = []
    with connected_discovery() as discovery:
        for filt_dict in filters:
            filt = PredictionUniverseFilter.from_dict(filt_dict)
            assert filt.underlying is not None and filt.min_duration_minutes is not None
            found = False
            for day in dates:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"coverage probe timed out after {PROBE_DEADLINE_SECONDS}s")
                if discovery.backfill_intraday_direction_specs(
                    span=IntradayBackfillRange(
                        underlying=filt.underlying,
                        duration_minutes=filt.min_duration_minutes,
                        start=day,
                        end=day,
                    ),
                    best_effort=True,
                ):
                    found = True
                    break
            if not found:
                empty.append(filt)
    if not empty:
        return None
    names = ", ".join(f"{f.underlying!r} ({f.min_duration_minutes}m)" for f in empty)
    if len(empty) < len(filters):
        logger.warning(
            "backtest_submit_intraday_coverage_partial_empty",
            extra={"empty": names, "window": f"{start_date}..{end_date}"},
        )
        return None
    return (
        f"prediction_universes underlying {names} has no discoverable direction contract in "
        f"{start_date}..{end_date} (checked UTC dates "
        f"{', '.join(d.date().isoformat() for d in dates)}; filters {filters}); Polymarket "
        "lists no such market in this window, so the run would trade nothing."
    )

"""``PeriodFetchSource`` adapter for ``PolymarketSpecDiscovery``'s per-date intraday backfill cache.

CONFIRMED_EMPTY / UNCONFIRMED_EMPTY semantics live only here; the generic coordinator knows
only the write ordering (companion deletes -> companion writes -> payload -> commit marker).
One instance per ``(underlying, duration_minutes)``; one UTC date is one ``CachePeriod``
(``PeriodGrain.DAY``, ordinal day of year).

Crash safety:

- Non-empty result: delete the stale ``.disposition`` sidecar before the payload write.
- Empty result: write the sidecar before the payload, so an empty payload is never trusted
  without it. Escalation past the unconfirmed-empty cap raises only after commit
  (``after_commit``), so the attempt count persists.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable

import pyarrow as pa

from rivus.adapters.local.period_cache_coordinator import CompanionWritePlan, cold_store_key
from rivus.adapters.polymarket.discovery.intraday_backfill_disposition import (
    IntradayBackfillDisposition,
    IntradayBackfillDispositionError,
    parse_disposition,
    serialize_disposition,
)
from rivus.adapters.polymarket.discovery.intraday_backfill_outcome import IntradayBackfillOutcome
from rivus.adapters.polymarket.discovery.types import (
    GammaDateFetchResult,
    GammaSeriesWalkTermination,
)
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.bars.sources.period_fetch_source import (
    CachePeriod,
    PeriodFetchSource,
    PeriodGrain,
)
from rivus.core.prediction_markets.discovery.errors import (
    IntradayBackfillUnconfirmedAfterMaxAttemptsError,
)
from rivus.core.prediction_markets.discovery.prediction_contract_serialization import (
    row_to_spec,
    spec_to_row,
)

logger = logging.getLogger(__name__)

SOURCE_ID = "polymarket-intraday-backfill"
_ARTIFACT_SUFFIX = ".parquet"
_DISPOSITION_SUFFIX = ".disposition"
_DISPOSITION_METADATA_KEY = b"disposition"

# Bounds per-date retries of an unconfirmed-empty intraday backfill result
# ACROSS SEPARATE backfill calls -- see the identical constant's docstring
# (pre-migration) in ``polymarket_spec_discovery.py``.
_MAX_UNCONFIRMED_EMPTY_ATTEMPTS_PER_DATE = 3

# One fixed, all-string schema (matches ``spec_to_row``'s keys) so an empty
# result round-trips through Parquet with zero rows but the correct columns,
# rather than an ambiguous/empty inferred schema.
_ROW_FIELD_NAMES = (
    "instrument_id",
    "venue",
    "condition_id",
    "yes_token_id",
    "no_token_id",
    "underlying",
    "strike_usd",
    "expiry",
    "market_start",
    "contract_subtype",
    "duration_minutes",
    "question",
    "slug",
    "polymarket_url",
    "outcome_labels",
    "category",
    "tags",
    "liquidity_usd",
    "volume_usd",
    "tick_size",
    "neg_risk",
    "life_end",
    "life_end_source",
)
_ROW_SCHEMA = pa.schema([(name, pa.string()) for name in _ROW_FIELD_NAMES])


def date_to_period(date_utc: datetime) -> CachePeriod:
    """UTC calendar date -> `CachePeriod` (ordinal day-of-year within DAY grain)."""
    return CachePeriod(
        grain=PeriodGrain.DAY, year=date_utc.year, index=date_utc.timetuple().tm_yday
    )


def period_to_date(period: CachePeriod) -> datetime:
    """Inverse of `date_to_period` -- reconstructs the UTC midnight date."""
    return datetime(period.year, 1, 1, tzinfo=timezone.utc) + timedelta(days=period.index - 1)


def symbol_for(underlying: str, duration_minutes: int) -> str:
    """The coordinator ``symbol`` this (underlying, duration) pair keys under."""
    return f"{underlying.lower()}_{duration_minutes}m"


def specs_to_table(specs) -> pa.Table:
    return pa.Table.from_pylist([spec_to_row(s) for s in specs], schema=_ROW_SCHEMA)


def table_to_specs(table: pa.Table) -> list:
    return [row_to_spec(row) for row in table.to_pylist()]


@dataclass(frozen=True)
class PolymarketIntradayBackfillSource(PeriodFetchSource):
    """`PeriodFetchSource` for one ``(underlying, duration_minutes)`` pair."""

    storage: StorageBackend
    underlying: str
    duration_minutes: int
    fetch_two_dates: Callable[[datetime, datetime], GammaDateFetchResult]

    source_id: str = SOURCE_ID
    period_grain: PeriodGrain = PeriodGrain.DAY
    artifact_suffix: str = _ARTIFACT_SUFFIX

    @property
    def symbol(self) -> str:
        return symbol_for(self.underlying, self.duration_minutes)

    def disposition_key(self, period: CachePeriod) -> str:
        return cold_store_key(self.source_id, self.symbol, period, _DISPOSITION_SUFFIX)

    def read_disposition(self, period: CachePeriod) -> IntradayBackfillDisposition | None:
        """Read the disposition sidecar for ``period``, or ``None`` if
        missing or corrupt (a corrupt sidecar is treated identically to an
        absent one -- both are a cache miss on read)."""
        key = self.disposition_key(period)
        if not self.storage.exists(key):
            return None
        try:
            return parse_disposition(self.storage.read_bytes(key))
        except IntradayBackfillDispositionError as exc:
            logger.warning(
                "intraday_backfill_disposition_corrupt",
                extra={
                    "underlying": self.underlying,
                    "duration_minutes": self.duration_minutes,
                    "period": period.key,
                    "error": str(exc),
                },
            )
            return None

    def fetch_period(self, symbol: str, period: CachePeriod) -> pa.Table:
        """Live Gamma fetch for ``period``'s date, gated by the H1 pre-fetch
        attempt-cap check (avoid paying for a live fetch on a date already
        known to be exhausted). Raises immediately, without fetching, when
        a PRIOR touch already reached the cap."""
        existing = self.read_disposition(period)
        if (
            existing is not None
            and existing.outcome is IntradayBackfillOutcome.UNCONFIRMED_EMPTY
            and existing.attempt_count >= _MAX_UNCONFIRMED_EMPTY_ATTEMPTS_PER_DATE
        ):
            raise IntradayBackfillUnconfirmedAfterMaxAttemptsError(
                f"{self.underlying} {self.duration_minutes}m {period_to_date(period):%Y-%m-%d}: "
                f"already at {existing.attempt_count} consecutive unconfirmed-empty attempts "
                f"(cap={_MAX_UNCONFIRMED_EMPTY_ATTEMPTS_PER_DATE}); needs investigation, not "
                "further silent retry. To force a fresh attempt, delete storage key "
                f"{self.disposition_key(period)!r}."
            )

        date = period_to_date(period)
        result = self.fetch_two_dates(date, date + timedelta(days=1))
        if result.specs:
            return specs_to_table(result.specs)

        # C1: an exhaustive fallback walk (or a clean/not-applicable series
        # walk) is authoritative evidence the date is empty, independent of
        # how the series-slug walk itself terminated.
        #
        # The fallback walk tries both slug eras, so its running over an empty
        # result is evidence the date is empty.
        walk_confirmed_clean = (
            result.series_walk_termination
            in (
                GammaSeriesWalkTermination.EXHAUSTED_CLEAN,
                GammaSeriesWalkTermination.NOT_APPLICABLE,
            )
            or result.fallback_walk_ran
        )
        # A1: only carry the attempt count forward from a PRIOR
        # UNCONFIRMED_EMPTY disposition -- never from a CONFIRMED_EMPTY one.
        previous = (
            existing
            if existing is not None
            and existing.outcome is IntradayBackfillOutcome.UNCONFIRMED_EMPTY
            else None
        )
        attempt_count = (previous.attempt_count if previous is not None else 0) + 1
        outcome = (
            IntradayBackfillOutcome.CONFIRMED_EMPTY
            if walk_confirmed_clean
            else IntradayBackfillOutcome.UNCONFIRMED_EMPTY
        )
        disposition = IntradayBackfillDisposition(
            outcome=outcome,
            series_walk_termination=result.series_walk_termination,
            fallback_walk_ran=result.fallback_walk_ran,
            attempt_count=attempt_count,
            recorded_at=datetime.now(timezone.utc),
        )
        # The disposition is smuggled to `companion_plan` (called on this
        # exact in-memory table, before any serialization) via schema
        # metadata -- avoids recomputing it twice or threading extra shared
        # mutable state between the two callbacks.
        return specs_to_table([]).replace_schema_metadata(
            {_DISPOSITION_METADATA_KEY: serialize_disposition(disposition)}
        )

    def is_period_satisfied(self, symbol: str, period: CachePeriod, table: pa.Table) -> bool:
        """A NONEMPTY payload is always trusted directly. An EMPTY payload is
        trusted only when its disposition sidecar records CONFIRMED_EMPTY --
        a missing, corrupt, or UNCONFIRMED_EMPTY disposition is a miss,
        forcing a refetch."""
        if table.num_rows > 0:
            return True
        disposition = self.read_disposition(period)
        return (
            disposition is not None
            and disposition.outcome is IntradayBackfillOutcome.CONFIRMED_EMPTY
        )

    def companion_plan(self, period: CachePeriod, table: pa.Table) -> CompanionWritePlan:
        """The `PeriodCacheCoordinator.read_or_fetch_with_companions` hook:
        builds the disposition-sidecar companion deletes/writes around the
        payload: that ordering is what makes a crash between the writes safe."""
        disp_key = self.disposition_key(period)
        if table.num_rows > 0:
            return CompanionWritePlan(deletes=(disp_key,), writes=(), after_commit=lambda: None)

        metadata = table.schema.metadata or {}
        disposition_bytes = metadata[_DISPOSITION_METADATA_KEY]
        disposition = parse_disposition(disposition_bytes)

        def _after_commit() -> None:
            if (
                disposition.outcome is IntradayBackfillOutcome.UNCONFIRMED_EMPTY
                and disposition.attempt_count >= _MAX_UNCONFIRMED_EMPTY_ATTEMPTS_PER_DATE
            ):
                raise IntradayBackfillUnconfirmedAfterMaxAttemptsError(
                    f"{self.underlying} {self.duration_minutes}m "
                    f"{period_to_date(period):%Y-%m-%d}: "
                    f"Gamma fetch could not be confirmed empty after {disposition.attempt_count} "
                    "consecutive attempts (last "
                    f"termination={disposition.series_walk_termination.value}); "
                    "needs investigation, not further silent retry. To force a fresh attempt, "
                    f"delete storage key {disp_key!r}."
                )

        return CompanionWritePlan(
            deletes=(), writes=((disp_key, disposition_bytes),), after_commit=_after_commit
        )

"""Operator repin/restore of ``us_equity`` daily series from Tiingo: the one repin.

A pinned series keeps its vendor:
- A delisted name whose pinned vendor drops history after delisting cannot be refilled without
  repinning to Tiingo.
- A live legacy series pinned to ``yfinance_equity`` stays Yahoo-backed across reads and engine
  boots until it is epoch-bumped to ``tiingo_iex`` and rewritten from immutable Tiingo bars.

:func:`plan_restore` reads only; :func:`execute_restore` snapshots the series (shards plus any
legacy ``series_record/`` object), opens a new ledger epoch pinned to Tiingo, writes Tiingo's full
immutable history into it, reconciles stale ``bar/compact/`` shards, and updates legacy metadata;
:func:`rollback_restore` puts the snapshot back. :func:`repin_yfinance_to_tiingo_cohort` plans or
executes a cohort of live ``yfinance_equity`` series while leaving Tiingo-unserved names untouched.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from datetime import time as dt_time
from enum import StrEnum
from functools import partial
from types import MappingProxyType
from typing import Literal, Protocol, TypeAlias, runtime_checkable

import pandas as pd
from pydantic import BaseModel, ConfigDict

from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.bars import provider
from rivus.core.market_data.bars.compact_shard import (
    BAR_COMPACT_PREFIX,
    CompactReconcileStatus,
    month_start,
    next_month,
    parse_monthly_shard_month,
    parse_shard_epoch_token,
)
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.bars.freshness import (
    BAR_COMPLETENESS_LAG,
    bar_immutability_horizon,
    daily_final_window_end,
    recordable_coverage_end,
)
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    TIINGO_IEX,
    US_EQUITY_SYMBOL,
    YFINANCE_EQUITY,
)
from rivus.core.market_data.bars.timestamp_convention import read_series_epoch
from rivus.core.market_data.clients.models.bar import Bar
from rivus.core.market_data.coverage_ledger import (
    CoverageInterval,
    CoverageKind,
    SeriesConvention,
    SeriesPin,
)
from rivus.core.market_data.equity_adjustment_resync import (
    ADJUSTMENT_BASIS_REL_TOLERANCE,
    detect_adjustment_basis_change,
)
from rivus.core.market_data.fetch.coalescer import ClaimOutcome, fetch_claim
from rivus.core.market_data.fetch.errors import VenueHTTPError, is_unknown_symbol_fault
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.market_data.series.types import SeriesFamily
from rivus.core.research.features.bar.shard_writer import BarShardWriter
from rivus.core.research.features.bar.types import BarWriteStatus
from rivus.core.research.features.bar.validation import BarValidationError

FREQUENCY = "1d"
SNAPSHOT_PREFIX = "bar/restore_snapshots/"
LEGACY_SERIES_RECORD_PREFIX = "series_record"
_HISTORY_START = datetime(1970, 1, 1, tzinfo=timezone.utc)
#: Both vendors serve split-adjusted, dividend-unadjusted closes; a wider median gap over the
#: shared days means another instrument or another basis.
_MAX_MEDIAN_CLOSE_DIFF = 0.02
_MIN_TAIL_PARITY_DAYS = 5
_MAX_MEDIAN_RETURN_DIFF = 0.001
_MAX_RETURN_JUMP_DIFF = 0.02
_MAX_RETURN_OUTLIER_DAYS = 2
_MIN_EX_DROP_FRACTION = 0.5
_DOUBLE_COUNT_LOOKAHEAD_DAYS = 30
_MAX_PLACEHOLDER_VOLUME = 1.0
#: Relative/absolute price tolerance for matching a post-delisting flat carry row to the last
#: tradeable session's close.
_FILLER_CLOSE_TOL = 1e-6
#: Upper bound on volume share (relative to the final tradeable session's volume) for a flat
#: post-delisting carry row pinned to the last session's close (e.g., WBD 40/435M, DISH 5326/50.8M).
_MAX_POST_DELISTING_FILLER_VOLUME_SHARE = 0.001
#: Minimum shared stored days on ``[truncated_from, cutoff_date]`` required to verify a uniform
#: same-vendor split ratio (prevents a 1-day corrupt/outage tail from deleting prior history).
_MIN_REBASE_OVERLAP_DAYS = 2
#: Max relative spread of ``fetched / stored`` close ratios across overlap days for a same-vendor
#: truncated split/CUSIP re-base (tolerates penny-stock tick rounding while refusing corrupt data).
_MAX_REBASE_RATIO_SPREAD = 0.05
#: Safe token pattern for snapshot ``run_id`` path segments (prevents cloud/local key traversal).
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class DelistedRestoreError(RuntimeError):
    """The restore or rollback was refused or could not be verified."""


class TiingoUnservedError(DelistedRestoreError):
    """Tiingo does not serve the symbol (empty history or HTTP 404 / unknown ticker)."""


class CohortStatus(StrEnum):
    """Per-series outcome of a live ``yfinance_equity`` -> ``tiingo_iex`` cohort run."""

    PLANNED = "planned"
    REPINNED = "repinned"
    ALREADY_TIINGO = "already_tiingo"
    SKIPPED_TIINGO_UNSERVED = "skipped_tiingo_unserved"
    REFUSED = "refused"


@dataclass(frozen=True)
class CohortItemReport:
    instrument_id: str
    status: CohortStatus
    detail: str
    previous_vendor: str | None = None
    previous_epoch: int | None = None
    new_epoch: int | None = None
    tiingo_bars: int = 0
    stored_days: int = 0
    median_close_diff: float | None = None
    pre_listing_days_dropped: int = 0
    min_repin_date: date | None = None
    pre_min_repin_days_dropped: int = 0


@dataclass(frozen=True)
class CorporateActionAuditBar:
    """Raw and adjusted daily vendor fields used to verify a corporate-action rebasis."""

    timestamp: datetime
    raw_close: float
    adj_close: float
    split_factor: float
    div_cash: float
    volume: float
    adj_volume: float


@runtime_checkable
class CorporateActionAuditSource(Protocol):
    """Optional capability for sources exposing raw/adjusted daily corporate-action fields."""

    def fetch_corporate_action_audit(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
    ) -> tuple[CorporateActionAuditBar, ...]: ...


class RepinLedger(Protocol):
    def series(self, series_key: str) -> SeriesPin | None: ...

    def current_coverage(self, series_key: str) -> tuple[CoverageInterval, ...]: ...

    def record(
        self,
        series_key: str,
        convention: SeriesConvention,
        interval: CoverageInterval,
        now: datetime,
    ) -> SeriesPin: ...

    def repin(self, series_key: str, expected: SeriesPin, vendor: str) -> SeriesPin:
        """Pin ``vendor`` and open the next epoch, only while the pin is still ``expected``."""
        ...

    def commit_repin(
        self,
        series_key: str,
        expected: SeriesPin,
        repinned: SeriesPin,
        interval: CoverageInterval | None,
        now: datetime,
    ) -> SeriesPin:
        """Atomically repin ``expected`` to ``repinned`` and merge ``interval`` in that epoch."""
        ...

    def restore_pin(self, series_key: str, expected: SeriesPin, previous: SeriesPin) -> None:
        """Put ``previous`` back, only while the pin is ``expected``, and delete the coverage of
        later epochs."""
        ...


@dataclass(frozen=True)
class LiveRepinOptions:
    """Optional policy overrides for :func:`plan_live_repin`."""

    listing_date: date | None = None
    min_repin_date: date | None = None
    allow_corporate_action_rebasis: bool = False
    audit_source: CorporateActionAuditSource | None = None


@dataclass(frozen=True)
class CohortRunConfig:
    """Execution options and rate pacing for :func:`repin_yfinance_to_tiingo_cohort`."""

    run_id: str
    now: datetime
    execute: bool = False
    pause_seconds: float = 0.0
    sleep: Callable[[float], None] = time.sleep
    listing_dates: Mapping[str, date | None] = field(default_factory=lambda: MappingProxyType({}))
    min_repin_dates: Mapping[str, date | None] = field(default_factory=lambda: MappingProxyType({}))
    allow_corporate_action_rebasis: bool = False
    audit_source: CorporateActionAuditSource | None = None


class _RestoreKind(StrEnum):
    DELISTED = "delisted"
    LIVE = "live"


@dataclass(frozen=True)
class _DelistedMode:
    delisting_date: date
    kind: Literal[_RestoreKind.DELISTED] = field(init=False, default=_RestoreKind.DELISTED)


@dataclass(frozen=True)
class _LiveMode:
    listing_date: date | None = None
    min_repin_date: date | None = None
    allow_corporate_action_rebasis: bool = False
    audit_source: CorporateActionAuditSource | None = None
    kind: Literal[_RestoreKind.LIVE] = field(init=False, default=_RestoreKind.LIVE)


_RestoreMode: TypeAlias = _DelistedMode | _LiveMode


@dataclass(frozen=True)
class RestorePlan:
    instrument_id: str
    delisting_date: date | None
    pin: SeriesPin
    bars: tuple[Bar, ...]
    stored_days: int
    #: Stored days Tiingo does not serve; they are lost from the new epoch.
    days_only_stored: tuple[date, ...]
    median_close_diff: float | None
    #: Tiingo's filler rows after the delisting, as ``(day, close)``; neither written nor refused.
    filler_dropped: tuple[tuple[date, float], ...]
    pre_listing_days_dropped: int = 0
    min_repin_date: date | None = None
    pre_min_repin_days_dropped: int = 0

    def summary(self) -> str:
        first, last = self.bars[0].timestamp.date(), self.bars[-1].timestamp.date()
        status_label = (
            f"delisted {self.delisting_date}" if self.delisting_date is not None else "live"
        )
        return (
            f"{self.instrument_id}: {status_label}, pinned {self.pin.vendor} "
            f"epoch {self.pin.epoch}; stored days {self.stored_days}; Tiingo days "
            f"{len(self.bars)} ({first}..{last}); "
            f"stored days Tiingo lacks {len(self.days_only_stored)} "
            f"{[str(d) for d in self.days_only_stored[:10]]}; "
            f"pre_listing_days_dropped={self.pre_listing_days_dropped}; "
            f"min_repin_date={self.min_repin_date}; "
            f"pre_min_repin_days_dropped={self.pre_min_repin_days_dropped}; "
            f"median close difference {self.median_close_diff}; Tiingo filler dropped "
            f"{[(str(d), close) for d, close in self.filler_dropped]}"
        )


class SnapshotManifest(BaseModel):
    pin: SeriesPin
    coverage: tuple[CoverageInterval, ...]
    #: sha256 of every shard the series had, by cold-store key.
    files: dict[str, str]


class _LegacySeriesRecord(BaseModel):
    """Typed boundary model for legacy ``series_record/<key>.json`` objects."""

    model_config = ConfigDict(extra="allow")

    vendor: str


def _series(instrument_id: str) -> SeriesId:
    series = SeriesId(instrument_id, FREQUENCY)
    if series.family is not SeriesFamily.US_EQUITY_GENERIC:
        raise DelistedRestoreError(f"{instrument_id!r} is not a generic us_equity:SYM series")
    symbol = instrument_id.partition(":")[2]
    if US_EQUITY_SYMBOL.fullmatch(symbol) is None:
        raise DelistedRestoreError(f"{instrument_id!r} has invalid US equity symbol {symbol!r}")
    return series


def _validate_run_id(run_id: str) -> str:
    if _RUN_ID_RE.fullmatch(run_id) is None:
        raise DelistedRestoreError(f"invalid restore run_id: {run_id!r}")
    return run_id


def _is_allowed_series_key(series: SeriesId, key: str) -> bool:
    if ".." in key.split("/") or key.startswith("/"):
        return False
    if key == _legacy_record_key(series):
        return True
    for prefix in (provider._BAR_CONSOLIDATED_PREFIX, BAR_COMPACT_PREFIX):
        if key.startswith(prefix):
            rest = key.removeprefix(prefix)
            return (
                "/" not in rest
                and rest.startswith(series.shard_prefix)
                and rest.endswith(".feather")
            )
    return False


def _backend() -> StorageBackend:
    backend = provider.get_cold_store_backend()
    if backend is None:
        raise DelistedRestoreError("no cold-store backend is configured")
    return backend


def _legacy_record_key(series: SeriesId) -> str:
    return f"{LEGACY_SERIES_RECORD_PREFIX}/{series.coverage_key}.json"


def _shard_keys(
    backend: StorageBackend, series: SeriesId, *, epoch: int | None = None
) -> list[str]:
    """Monthly and compact shards of ``series`` (all epochs when ``epoch is None``)."""
    provider._invalidate_cold_store_list_cache(series, include_compacts=True)
    compacts = provider.consolidated_scope_entries(
        backend, BAR_COMPACT_PREFIX, series.slug, FREQUENCY
    )
    keys = [
        *provider._listed_consolidated_shards(backend, series.slug, FREQUENCY),
        *(key for key in compacts if key.rsplit("/", 1)[-1].startswith(series.shard_prefix)),
    ]
    if epoch is not None:
        allowed_tokens = (None,) if epoch == 0 else (None, epoch)
        keys = [
            key
            for key in keys
            if parse_shard_epoch_token(key.rsplit("/", 1)[-1], series.shard_prefix)
            in allowed_tokens
        ]
    return sorted(keys)


def _snapshot_keys(
    backend: StorageBackend, series: SeriesId, *, epoch: int | None = None
) -> list[str]:
    """Every shard plus any legacy ``series_record/`` JSON object of the series."""
    keys = _shard_keys(backend, series, epoch=epoch)
    legacy_key = _legacy_record_key(series)
    if backend.exists(legacy_key):
        keys.append(legacy_key)
    return sorted(keys)


def _stored_closes(backend: StorageBackend, series: SeriesId) -> dict[date, float]:
    closes: dict[date, float] = {}
    for key in provider._current_shard_entries(series.instrument_id, FREQUENCY, backend):
        frame = pd.read_feather(io.BytesIO(backend.read_bytes(key)))
        stamps = pd.to_datetime(frame["timestamp"], utc=True)
        closes.update(zip(stamps.dt.date, frame["close"].astype(float), strict=True))
    return closes


def _is_post_delisting_filler(bar: Bar, last_session: Bar | None) -> bool:
    """A flat row after delisting: either at most one share traded, or pinned to the final
    tradeable session's close with at most ``_MAX_POST_DELISTING_FILLER_VOLUME_SHARE`` of its
    volume (post-halt/post-conversion carry or late prints, not a live session or reused ticker).
    """
    if not (bar.open == bar.high == bar.low == bar.close):
        return False
    if bar.volume <= _MAX_PLACEHOLDER_VOLUME:
        return True
    if last_session is None or last_session.volume <= 0.0:
        return False
    return (
        math.isclose(
            bar.close, last_session.close, rel_tol=_FILLER_CLOSE_TOL, abs_tol=_FILLER_CLOSE_TOL
        )
        and bar.volume <= last_session.volume * _MAX_POST_DELISTING_FILLER_VOLUME_SHARE
    )


def _fetch_tiingo_history(tiingo: BarFetchSource, symbol: str, *, end: datetime) -> list[Bar]:
    try:
        return tiingo.fetch_window(
            instrument_id=f"{TIINGO_IEX}:{symbol}",
            start=_HISTORY_START,
            end=end,
            frequency=FREQUENCY,
        )
    except VenueHTTPError as exc:
        if exc.http_status == 404 or is_unknown_symbol_fault(exc):
            raise TiingoUnservedError(f"Tiingo does not serve {symbol}: {exc}") from exc
        raise


def _relative_close_diffs(
    stored_in_range: dict[date, float], fetched: dict[date, float]
) -> list[float]:
    diffs: list[float] = []
    for day, close in stored_in_range.items():
        tiingo_close = fetched.get(day)
        if tiingo_close is None:
            continue
        if (
            not math.isfinite(close)
            or close <= 0.0
            or not math.isfinite(tiingo_close)
            or tiingo_close <= 0.0
        ):
            diffs.append(math.inf)
        else:
            diffs.append(abs(tiingo_close - close) / abs(close))
    return diffs


def _check_restore_window(instrument_id: str, mode: _RestoreMode, now: datetime) -> None:
    if mode.kind is _RestoreKind.LIVE:
        return
    if mode.delisting_date >= now.date():
        raise DelistedRestoreError(f"{instrument_id} is not delisted ({mode.delisting_date})")
    delisted_end = datetime.combine(mode.delisting_date, dt_time(), timezone.utc) + timedelta(
        days=1
    )
    if delisted_end > now - BAR_COMPLETENESS_LAG:
        raise DelistedRestoreError(f"{instrument_id} delisted too recently to record coverage")


def _check_pin_eligible(
    series: SeriesId,
    mode: _RestoreMode,
    *,
    ledger: RepinLedger,
    stored: dict[date, float],
) -> SeriesPin:
    pin = ledger.series(series.coverage_key)
    if pin is None:
        raise DelistedRestoreError(f"{series.instrument_id} has no series pin to replace: None")
    if mode.kind is _RestoreKind.DELISTED:
        has_post = any(d > mode.delisting_date for d in stored)
        if pin.vendor == TIINGO_IEX and not has_post:
            raise DelistedRestoreError(
                f"{series.instrument_id} has no other vendor's pin or post-delisting bars to "
                f"replace: {pin.vendor}"
            )
    elif pin.vendor != YFINANCE_EQUITY:
        raise DelistedRestoreError(
            f"{series.instrument_id} is not pinned to {YFINANCE_EQUITY}: {pin.vendor}"
        )
    return pin


def _select_candidate_bars(
    history: list[Bar],
    instrument_id: str,
    mode: _RestoreMode,
    now: datetime,
) -> tuple[tuple[Bar, ...], tuple[tuple[date, float], ...], date]:
    if mode.kind is _RestoreKind.LIVE:
        horizon = bar_immutability_horizon(instrument_id, now, FREQUENCY)
        bars = tuple(
            sorted(
                (bar for bar in history if provider._as_utc(bar.timestamp) <= horizon),
                key=lambda bar: provider._as_utc(bar.timestamp),
            )
        )
        return bars, (), horizon.date()

    delisting_date = mode.delisting_date
    last_session = max(
        (bar for bar in history if bar.timestamp.date() <= delisting_date),
        key=lambda bar: bar.timestamp,
        default=None,
    )
    # Tiingo pads a dead ticker past its last session; those rows are neither written nor refused.
    filler = tuple(
        (bar.timestamp.date(), float(bar.close))
        for bar in history
        if bar.timestamp.date() > delisting_date and _is_post_delisting_filler(bar, last_session)
    )
    dropped = {day for day, _close in filler}
    bars = tuple(bar for bar in history if bar.timestamp.date() not in dropped)
    return bars, filler, delisting_date


def _is_valid_audit_bar(bar: CorporateActionAuditBar) -> bool:
    return (
        math.isfinite(bar.raw_close)
        and bar.raw_close > 0.0
        and math.isfinite(bar.adj_close)
        and bar.adj_close > 0.0
        and math.isfinite(bar.split_factor)
        and bar.split_factor > 0.0
        and math.isfinite(bar.div_cash)
        and bar.div_cash >= 0.0
        and math.isfinite(bar.volume)
        and bar.volume > 0.0
        and math.isfinite(bar.adj_volume)
        and bar.adj_volume > 0.0
    )


def _check_boundary_close_parity(
    instrument_id: str,
    shared_days: list[date],
    stored_in_range: dict[date, float],
    fetched: dict[date, float],
    *,
    edge: Literal["head", "tail"],
) -> None:
    if len(shared_days) < _MIN_TAIL_PARITY_DAYS:
        raise DelistedRestoreError(
            f"{instrument_id} lacks >= {_MIN_TAIL_PARITY_DAYS} shared days for "
            f"repin parity ({len(shared_days)})"
        )
    window_days = (
        shared_days[:_MIN_TAIL_PARITY_DAYS]
        if edge == "head"
        else shared_days[-_MIN_TAIL_PARITY_DAYS:]
    )
    window_diffs = _relative_close_diffs({d: stored_in_range[d] for d in window_days}, fetched)
    if not window_diffs or max(window_diffs) > _MAX_MEDIAN_CLOSE_DIFF:
        max_window = max(window_diffs) if window_diffs else None
        position = "first" if edge == "head" else "last"
        raise DelistedRestoreError(
            f"{instrument_id} fails {edge}-close parity over {position} "
            f"{_MIN_TAIL_PARITY_DAYS} shared days (max {max_window})"
        )


def _analyze_daily_returns(
    instrument_id: str,
    shared_days: list[date],
    stored_in_range: dict[date, float],
    fetched: dict[date, float],
) -> tuple[float, list[tuple[date, date, float, float]]]:
    ret_diffs: list[float] = []
    jump_days: list[tuple[date, date, float, float]] = []
    for prev_day, day in zip(shared_days, shared_days[1:], strict=False):
        closes = (
            stored_in_range[prev_day],
            stored_in_range[day],
            fetched[prev_day],
            fetched[day],
        )
        if any(not math.isfinite(c) or c <= 0.0 for c in closes):
            raise DelistedRestoreError(
                f"{instrument_id} has non-positive or non-finite close on {prev_day}..{day}"
            )
        r_tiingo = fetched[day] / fetched[prev_day] - 1.0
        r_stored = stored_in_range[day] / stored_in_range[prev_day] - 1.0
        diff = abs(r_tiingo - r_stored)
        ret_diffs.append(diff)
        if diff > _MAX_RETURN_JUMP_DIFF:
            jump_days.append((prev_day, day, r_tiingo, r_stored))

    median_ret_diff = statistics.median(ret_diffs) if ret_diffs else None
    if median_ret_diff is None or median_ret_diff > _MAX_MEDIAN_RETURN_DIFF:
        raise DelistedRestoreError(
            f"{instrument_id} fails daily-return median parity ({median_ret_diff})"
        )
    return median_ret_diff, jump_days


def _collect_return_jumps(
    instrument_id: str,
    shared_days: list[date],
    stored_in_range: dict[date, float],
    fetched: dict[date, float],
) -> list[tuple[date, date, float, float]]:
    _median_ret_diff, jump_days = _analyze_daily_returns(
        instrument_id, shared_days, stored_in_range, fetched
    )
    if not jump_days:
        raise DelistedRestoreError(
            f"{instrument_id} has median close diff > {_MAX_MEDIAN_CLOSE_DIFF} without "
            "a >2% corporate-action return jump"
        )
    if len(jump_days) > _MAX_RETURN_OUTLIER_DAYS:
        raise DelistedRestoreError(
            f"{instrument_id} has {len(jump_days)} return-outlier days > 2% "
            f"(max {_MAX_RETURN_OUTLIER_DAYS})"
        )
    return jump_days


def _check_no_double_counted_split(
    instrument_id: str,
    prev_day: date,
    day: date,
    sorted_audit: list[tuple[date, CorporateActionAuditBar]],
) -> None:
    for other_day, other_row in sorted_audit:
        if (
            not (prev_day < other_day <= day)
            and abs((other_day - day).days) <= _DOUBLE_COUNT_LOOKAHEAD_DAYS
            and abs(other_row.split_factor - 1.0) > _MAX_RETURN_JUMP_DIFF
        ):
            raise DelistedRestoreError(
                f"{instrument_id} on {day} has adjacent splitFactor="
                f"{other_row.split_factor} on {other_day} indicating double-counted "
                "corporate action"
            )


def _verify_one_jump_audit(
    instrument_id: str,
    jump: tuple[date, date, float, float],
    sorted_audit: list[tuple[date, CorporateActionAuditBar]],
    audit_by_day: dict[date, CorporateActionAuditBar],
) -> None:
    prev_day, day, r_tiingo, r_stored = jump
    prev_audit = audit_by_day.get(prev_day)
    curr_audit = audit_by_day.get(day)
    if prev_audit is None or curr_audit is None:
        raise DelistedRestoreError(
            f"{instrument_id} lacks Tiingo adjClose audit rows on {prev_day}..{day}"
        )
    period_rows = [row for row_day, row in sorted_audit if prev_day < row_day <= day]
    if not (_is_valid_audit_bar(prev_audit) and all(_is_valid_audit_bar(r) for r in period_rows)):
        raise DelistedRestoreError(
            f"{instrument_id} has invalid Tiingo audit fields on {prev_day}..{day}"
        )
    r_adj = curr_audit.adj_close / prev_audit.adj_close - 1.0
    if abs(r_tiingo - r_adj) > _MAX_RETURN_JUMP_DIFF:
        raise DelistedRestoreError(
            f"{instrument_id} fails Tiingo adjClose continuity on {day} "
            f"(split-adj return {r_tiingo:.6f} vs adjClose return {r_adj:.6f})"
        )
    period_split_product = math.prod(r.split_factor for r in period_rows)
    period_div_cash = sum(r.div_cash for r in period_rows)
    dist_yield = period_div_cash / prev_audit.raw_close
    has_material_split = abs(period_split_product - 1.0) > _MAX_RETURN_JUMP_DIFF
    has_large_div = dist_yield > _MAX_RETURN_JUMP_DIFF
    if not has_material_split and not has_large_div:
        raise DelistedRestoreError(
            f"{instrument_id} has unverified >2% return jump on {day} "
            f"without Tiingo corporate action (splitFactor={period_split_product:.6g}, "
            f"divYield={dist_yield:.4%} not material)"
        )
    r_implied_ca = (
        curr_audit.raw_close * period_split_product + period_div_cash
    ) / prev_audit.raw_close - 1.0
    if abs(r_tiingo - r_implied_ca) > _MAX_RETURN_JUMP_DIFF:
        raise DelistedRestoreError(
            f"{instrument_id} on {day} fails corporate-action total-return consistency "
            f"(split-adj return {r_tiingo:.6f} vs implied {r_implied_ca:.6f})"
        )
    if not has_large_div:
        r_tiingo_unsplit = (1.0 + r_tiingo) / period_split_product - 1.0
        if abs(r_tiingo_unsplit - r_stored) > _MAX_RETURN_JUMP_DIFF:
            raise DelistedRestoreError(
                f"{instrument_id} on {day} has unexplained residual after splitFactor="
                f"{period_split_product:.6g} (unsplit {r_tiingo_unsplit:.6f} vs stored "
                f"{r_stored:.6f})"
            )
        return
    r_raw_split = (curr_audit.raw_close * period_split_product) / prev_audit.raw_close - 1.0
    if r_raw_split > -_MIN_EX_DROP_FRACTION * dist_yield:
        raise DelistedRestoreError(
            f"{instrument_id} on {day} has divCash={period_div_cash} "
            f"({dist_yield:.4%}) without ex-date raw-price drop ({r_raw_split:.4%})"
        )
    _check_no_double_counted_split(instrument_id, prev_day, day, sorted_audit)


def _verify_corporate_action_rebasis(
    instrument_id: str,
    stored_in_range: dict[date, float],
    fetched: dict[date, float],
    *,
    audit_source: CorporateActionAuditSource | None,
    fetch_end: datetime,
) -> None:
    """Enforce tail-close parity, full-span daily-return parity, and Tiingo adjClose continuity."""
    shared_days = sorted(d for d in stored_in_range if d in fetched)
    _check_boundary_close_parity(instrument_id, shared_days, stored_in_range, fetched, edge="tail")
    jump_days = _collect_return_jumps(instrument_id, shared_days, stored_in_range, fetched)
    if audit_source is None:
        raise DelistedRestoreError(
            f"{instrument_id} corporate-action rebasis requires Tiingo adjClose audit data"
        )
    symbol = instrument_id.partition(":")[2]
    try:
        audit_bars = audit_source.fetch_corporate_action_audit(
            f"{TIINGO_IEX}:{symbol}", _HISTORY_START, fetch_end
        )
    except ValueError as exc:
        raise DelistedRestoreError(
            f"{instrument_id} Tiingo corporate-action audit failed: {exc}"
        ) from exc

    sorted_audit = sorted(
        ((bar.timestamp.date(), bar) for bar in audit_bars),
        key=lambda item: item[0],
    )
    audit_by_day = dict(sorted_audit)
    for jump in jump_days:
        _verify_one_jump_audit(instrument_id, jump, sorted_audit, audit_by_day)


def _verify_post_min_repin_parity(
    instrument_id: str,
    stored_in_range: dict[date, float],
    fetched: dict[date, float],
    diffs: list[float],
) -> None:
    shared_days = sorted(d for d in stored_in_range if d in fetched)
    _check_boundary_close_parity(instrument_id, shared_days, stored_in_range, fetched, edge="head")
    _check_boundary_close_parity(instrument_id, shared_days, stored_in_range, fetched, edge="tail")
    if max(diffs) > _MAX_MEDIAN_CLOSE_DIFF:
        raise DelistedRestoreError(
            f"{instrument_id} fails full post-cutoff close parity (max {max(diffs)})"
        )
    _median_ret_diff, jump_days = _analyze_daily_returns(
        instrument_id, shared_days, stored_in_range, fetched
    )
    if jump_days:
        raise DelistedRestoreError(
            f"{instrument_id} has {len(jump_days)} >2% return-outlier day(s) inside "
            f"post-cutoff window ({shared_days[0]}..{shared_days[-1]})"
        )


def _scope_bars_and_stored(
    instrument_id: str,
    mode: _RestoreMode,
    *,
    bars: tuple[Bar, ...],
    stored: dict[date, float],
    cutoff_date: date,
) -> tuple[tuple[Bar, ...], dict[date, float], int, int]:
    listing_date = mode.listing_date if mode.kind is _RestoreKind.LIVE else None
    min_repin_date = mode.min_repin_date if mode.kind is _RestoreKind.LIVE else None
    if min_repin_date is not None and min_repin_date > cutoff_date:
        raise DelistedRestoreError(
            f"{instrument_id} min_repin_date {min_repin_date} exceeds immutable cutoff "
            f"{cutoff_date}"
        )
    bound_dates = [d for d in (listing_date, min_repin_date) if d is not None]
    effective_start = max(bound_dates) if bound_dates else None
    if effective_start is not None:
        bars = tuple(bar for bar in bars if bar.timestamp.date() >= effective_start)
        pre_listing_days_dropped = (
            sum(1 for d in stored if d < listing_date) if listing_date is not None else 0
        )
        lower_bound = listing_date or date.min
        pre_min_repin_days_dropped = (
            sum(1 for d in stored if lower_bound <= d < effective_start)
            if min_repin_date is not None
            else 0
        )
        stored_in_range = {
            d: close for d, close in stored.items() if effective_start <= d <= cutoff_date
        }
    else:
        pre_listing_days_dropped = 0
        pre_min_repin_days_dropped = 0
        stored_in_range = {d: close for d, close in stored.items() if d <= cutoff_date}
    return bars, stored_in_range, pre_listing_days_dropped, pre_min_repin_days_dropped


def _verify_live_parity(
    instrument_id: str,
    mode: _RestoreMode,
    *,
    stored_in_range: dict[date, float],
    fetched: dict[date, float],
    fetch_end: datetime,
) -> float:
    diffs = _relative_close_diffs(stored_in_range, fetched)
    median_diff = statistics.median(diffs) if diffs else None
    if median_diff is None:
        raise DelistedRestoreError(
            f"Tiingo closes of {instrument_id} differ from the stored ones (median {median_diff})"
        )
    has_min_repin = mode.kind is _RestoreKind.LIVE and mode.min_repin_date is not None
    needs_rebasis = median_diff > _MAX_MEDIAN_CLOSE_DIFF or (
        has_min_repin and max(diffs) > _MAX_MEDIAN_CLOSE_DIFF
    )
    if needs_rebasis:
        if mode.kind is _RestoreKind.LIVE and mode.allow_corporate_action_rebasis:
            _verify_corporate_action_rebasis(
                instrument_id,
                stored_in_range,
                fetched,
                audit_source=mode.audit_source,
                fetch_end=fetch_end,
            )
        else:
            detail = (
                f"median {median_diff}"
                if median_diff > _MAX_MEDIAN_CLOSE_DIFF
                else f"max {max(diffs)}"
            )
            raise DelistedRestoreError(
                f"Tiingo closes of {instrument_id} differ from the stored ones ({detail})"
            )
    elif has_min_repin:
        _verify_post_min_repin_parity(instrument_id, stored_in_range, fetched, diffs)
    return median_diff


def _plan_repin(
    instrument_id: str,
    mode: _RestoreMode,
    *,
    ledger: RepinLedger,
    tiingo: BarFetchSource,
    now: datetime,
) -> RestorePlan:
    series = _series(instrument_id)
    _check_restore_window(instrument_id, mode, now)
    stored = _stored_closes(_backend(), series)
    pin = _check_pin_eligible(series, mode, ledger=ledger, stored=stored)

    symbol = instrument_id.partition(":")[2]
    fetch_end = (
        now if mode.kind is _RestoreKind.DELISTED else daily_final_window_end(instrument_id, now)
    )
    history = _fetch_tiingo_history(tiingo, symbol, end=fetch_end)
    bars, filler, cutoff_date = _select_candidate_bars(history, instrument_id, mode, now)
    if not bars:
        raise TiingoUnservedError(f"Tiingo returned no history for {symbol}")
    bars, stored_in_range, pre_listing_days_dropped, pre_min_repin_days_dropped = (
        _scope_bars_and_stored(
            instrument_id, mode, bars=bars, stored=stored, cutoff_date=cutoff_date
        )
    )
    fetched = {bar.timestamp.date(): float(bar.close) for bar in bars}
    if mode.kind is _RestoreKind.DELISTED and max(fetched) > mode.delisting_date:
        raise DelistedRestoreError(
            f"Tiingo has {symbol} bars after {mode.delisting_date}: another listing of the ticker?"
        )

    lost_months = {(d.year, d.month) for d in stored_in_range} - {
        (d.year, d.month) for d in fetched
    }
    if lost_months:
        raise DelistedRestoreError(
            f"Tiingo lacks stored months of {instrument_id}: {sorted(lost_months)[:10]}"
        )
    if not bars:
        if mode.kind is _RestoreKind.LIVE and mode.min_repin_date is not None:
            raise DelistedRestoreError(
                f"{instrument_id} has no immutable Tiingo bars >= {mode.min_repin_date}"
            )
        raise TiingoUnservedError(f"Tiingo returned no history for {symbol}")
    if not stored_in_range:
        raise DelistedRestoreError(
            f"{instrument_id} has no stored bars in verification range to verify parity"
        )
    median_diff = _verify_live_parity(
        instrument_id, mode, stored_in_range=stored_in_range, fetched=fetched, fetch_end=fetch_end
    )
    return RestorePlan(
        instrument_id,
        mode.delisting_date if mode.kind is _RestoreKind.DELISTED else None,
        pin,
        bars,
        len(stored),
        tuple(sorted(set(stored) - set(fetched))),
        median_diff,
        filler,
        pre_listing_days_dropped,
        mode.min_repin_date if mode.kind is _RestoreKind.LIVE else None,
        pre_min_repin_days_dropped,
    )


def plan_restore(
    instrument_id: str,
    delisting_date: date | None,
    *,
    ledger: RepinLedger,
    tiingo: BarFetchSource,
    now: datetime,
) -> RestorePlan:
    """Fetch Tiingo's full history for a delisted series and compare with stored bars."""
    if delisting_date is None:
        raise DelistedRestoreError(f"{instrument_id} is not delisted ({delisting_date})")
    return _plan_repin(
        instrument_id,
        _DelistedMode(delisting_date=delisting_date),
        ledger=ledger,
        tiingo=tiingo,
        now=now,
    )


def plan_live_repin(
    instrument_id: str,
    *,
    ledger: RepinLedger,
    tiingo: BarFetchSource,
    now: datetime,
    options: LiveRepinOptions | None = None,
) -> RestorePlan:
    """Fetch Tiingo's immutable history for a live ``yfinance_equity`` series and verify parity."""
    resolved = options or LiveRepinOptions()
    return _plan_repin(
        instrument_id,
        _LiveMode(
            listing_date=resolved.listing_date,
            min_repin_date=resolved.min_repin_date,
            allow_corporate_action_rebasis=resolved.allow_corporate_action_rebasis,
            audit_source=resolved.audit_source,
        ),
        ledger=ledger,
        tiingo=tiingo,
        now=now,
    )


def _verify_truncated_rebase_overlap(
    instrument_id: str,
    truncated_from: date,
    cutoff_date: date,
    stored_in_range: dict[date, float],
    fetched: dict[date, float],
) -> None:
    """Verify Tiingo-to-Tiingo basis break and uniform split ratio on
    ``[truncated_from, cutoff_date]``."""
    if len(stored_in_range) < _MIN_REBASE_OVERLAP_DAYS:
        raise DelistedRestoreError(
            f"{instrument_id} lacks >= {_MIN_REBASE_OVERLAP_DAYS} stored days in "
            f"[{truncated_from}, {cutoff_date}] to verify basis change ({len(stored_in_range)})"
        )
    missing_in_range = sorted(set(stored_in_range) - set(fetched))
    if missing_in_range:
        raise DelistedRestoreError(
            f"Tiingo omits {len(missing_in_range)} stored day(s) of {instrument_id} on or after "
            f"{truncated_from}, first {missing_in_range[0]}"
        )
    if detect_adjustment_basis_change(instrument_id, FREQUENCY, stored_in_range, fetched) is None:
        raise DelistedRestoreError(
            f"{instrument_id} shows no adjustment basis change on [{truncated_from}, {cutoff_date}]"
            "; truncated rebase is not needed"
        )
    ratios: list[float] = []
    for day in sorted(stored_in_range):
        stored_close = stored_in_range[day]
        fetched_close = fetched[day]
        if (
            not math.isfinite(stored_close)
            or stored_close <= 0.0
            or not math.isfinite(fetched_close)
            or fetched_close <= 0.0
        ):
            raise DelistedRestoreError(
                f"{instrument_id} has non-positive or non-finite close on {day}"
            )
        ratio = fetched_close / stored_close
        if abs(ratio - 1.0) / max(ratio, 1.0) <= ADJUSTMENT_BASIS_REL_TOLERANCE:
            raise DelistedRestoreError(
                f"{instrument_id} overlap day {day} close ratio {ratio:.6g} is within basis "
                "tolerance of 1.0; not a uniform split rebase"
            )
        ratios.append(ratio)
    median_ratio = statistics.median(ratios)
    if abs(median_ratio - 1.0) / max(median_ratio, 1.0) <= ADJUSTMENT_BASIS_REL_TOLERANCE:
        raise DelistedRestoreError(
            f"{instrument_id} median overlap close ratio {median_ratio:.6g} does not show a "
            "basis shift; truncated rebase is not needed"
        )
    max_spread = max(abs(ratio / median_ratio - 1.0) for ratio in ratios)
    if max_spread > _MAX_REBASE_RATIO_SPREAD:
        raise DelistedRestoreError(
            f"{instrument_id} overlap close ratios vary too widely for a consistent split "
            f"rebase (median ratio {median_ratio:.6g}, max spread {max_spread:.4%})"
        )


def _validate_truncated_bars(
    instrument_id: str,
    symbol: str,
    immutable: tuple[Bar, ...],
    truncated_from: date,
    fetch_end: datetime,
) -> dict[date, float]:
    """Validate OHLC invariants, vendor identity, unique dates, and truncation boundary."""
    try:
        provider.validate_bars(list(immutable), instrument_id, FREQUENCY, None, fetch_end)
    except BarValidationError as exc:
        raise DelistedRestoreError(str(exc)) from exc
    expected_id = f"{TIINGO_IEX}:{symbol}"
    foreign = {bar.instrument_id for bar in immutable if bar.instrument_id != expected_id}
    if foreign:
        raise DelistedRestoreError(
            f"{instrument_id} Tiingo fetch returned unexpected instrument id(s): {sorted(foreign)}"
        )
    first_fetched = immutable[0].timestamp.date()
    if first_fetched < truncated_from:
        raise DelistedRestoreError(
            f"{instrument_id} Tiingo history starts at {first_fetched}, before truncated_from "
            f"{truncated_from}; use the vendor's actual start date or normal resync"
        )
    fetched = {bar.timestamp.date(): float(bar.close) for bar in immutable}
    if len(fetched) != len(immutable):
        raise DelistedRestoreError(f"{instrument_id} Tiingo fetch contains duplicate calendar days")
    return fetched


def plan_truncated_tiingo_rebase(
    instrument_id: str,
    *,
    truncated_from: date,
    ledger: RepinLedger,
    tiingo: BarFetchSource,
    now: datetime,
) -> RestorePlan:
    """Plan an explicit epoch-bump rebuild of a Tiingo-pinned live series whose active record
    starts at ``truncated_from`` after a CUSIP-change split.

    Verifies Tiingo-to-Tiingo self-consistency only (no cross-vendor price comparison): requires
    an active ``tiingo_iex`` pin, pre-cutoff history actually being truncated, valid Tiingo OHLC
    bars starting no earlier than ``truncated_from``, >=2 shared stored days with zero missing
    days on ``[truncated_from, cutoff_date]``, a uniform basis shift across all overlap days, and
    a consistent split ratio across the overlap.
    """
    series = _series(instrument_id)
    pin = ledger.series(series.coverage_key)
    if pin is None or pin.vendor != TIINGO_IEX:
        raise DelistedRestoreError(
            f"{instrument_id} must be pinned to {TIINGO_IEX} for truncated rebase: "
            f"{pin and pin.vendor}"
        )
    stored = _stored_closes(_backend(), series)
    if not stored:
        raise DelistedRestoreError(f"{instrument_id} has no stored bars to rebase")
    pre_truncated_days = sum(1 for d in stored if d < truncated_from)
    if pre_truncated_days == 0:
        raise DelistedRestoreError(
            f"{instrument_id} has no stored bars before {truncated_from}; "
            "truncated rebase is not needed"
        )
    horizon = bar_immutability_horizon(instrument_id, now, FREQUENCY)
    cutoff_date = horizon.date()
    if truncated_from > cutoff_date:
        raise DelistedRestoreError(
            f"{instrument_id} truncated_from {truncated_from} exceeds immutable cutoff "
            f"{cutoff_date}"
        )
    symbol = instrument_id.partition(":")[2]
    fetch_end = daily_final_window_end(instrument_id, now)
    history = _fetch_tiingo_history(tiingo, symbol, end=fetch_end)
    immutable = tuple(
        sorted(
            (bar for bar in history if provider._as_utc(bar.timestamp) <= horizon),
            key=lambda bar: provider._as_utc(bar.timestamp),
        )
    )
    if not immutable:
        raise TiingoUnservedError(f"Tiingo returned no history for {symbol}")
    fetched = _validate_truncated_bars(instrument_id, symbol, immutable, truncated_from, fetch_end)
    stored_in_range = {
        d: close for d, close in stored.items() if truncated_from <= d <= cutoff_date
    }
    _verify_truncated_rebase_overlap(
        instrument_id, truncated_from, cutoff_date, stored_in_range, fetched
    )
    diffs = _relative_close_diffs(stored_in_range, fetched)
    return RestorePlan(
        instrument_id=instrument_id,
        delisting_date=None,
        pin=pin,
        bars=immutable,
        stored_days=len(stored),
        days_only_stored=tuple(sorted(set(stored) - set(fetched))),
        median_close_diff=statistics.median(diffs) if diffs else None,
        filler_dropped=(),
        pre_listing_days_dropped=0,
        min_repin_date=truncated_from,
        pre_min_repin_days_dropped=pre_truncated_days,
    )


def _manifest_key(run_id: str, series: SeriesId) -> str:
    safe_run = _validate_run_id(run_id)
    return f"{SNAPSHOT_PREFIX}{safe_run}/{series.slug}/manifest.json"


def _copy_key(run_id: str, series: SeriesId, key: str) -> str:
    safe_run = _validate_run_id(run_id)
    return f"{SNAPSHOT_PREFIX}{safe_run}/{series.slug}/files/{key}"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@contextmanager
def _claimed(series: SeriesId) -> Iterator[None]:
    pk, sk = provider.bar_backfill_claim_key(series.instrument_id, FREQUENCY)
    with fetch_claim(pk=pk, sk=sk) as outcome:
        if outcome is not ClaimOutcome.ACQUIRED:
            raise DelistedRestoreError(f"{series.instrument_id} is claimed by another writer")
        yield


def _snapshot(
    backend: StorageBackend, series: SeriesId, run_id: str, ledger: RepinLedger, pin: SeriesPin
) -> None:
    """Copy every shard, legacy ``series_record/``, pin, and coverage rows aside, and verify."""
    if backend.exists(_manifest_key(run_id, series)):
        raise DelistedRestoreError(f"run {run_id} already has a snapshot of this series")
    files: dict[str, str] = {}
    for key in _snapshot_keys(backend, series, epoch=pin.epoch):
        data = backend.read_bytes(key)
        copy = _copy_key(run_id, series, key)
        backend.write_bytes(copy, data)
        files[key] = _sha256(data)
        if _sha256(backend.read_bytes(copy)) != files[key]:
            raise DelistedRestoreError(f"snapshot copy of {key} does not read back")
    manifest = SnapshotManifest(
        pin=pin, coverage=ledger.current_coverage(series.coverage_key), files=files
    )
    # Written last: a manifest means the snapshot is complete.
    backend.write_bytes(_manifest_key(run_id, series), manifest.model_dump_json().encode())


def _update_legacy_series_record(backend: StorageBackend, series: SeriesId, vendor: str) -> None:
    """Keep legacy ``series_record/<key>.json`` aligned if present (archived in snapshot)."""
    legacy_key = _legacy_record_key(series)
    if not backend.exists(legacy_key):
        return
    record = _LegacySeriesRecord.model_validate_json(backend.read_bytes(legacy_key))
    if record.vendor != vendor:
        updated = record.model_copy(update={"vendor": vendor})
        backend.write_bytes(legacy_key, (updated.model_dump_json() + "\n").encode("utf-8"))


def execute_restore(plan: RestorePlan, *, ledger: RepinLedger, run_id: str, now: datetime) -> None:
    """Snapshot, repin to Tiingo in a new epoch, write its history, and reconcile compact shards."""
    series = _series(plan.instrument_id)
    backend = _backend()
    bars = plan.bars
    if plan.delisting_date is None:
        horizon = bar_immutability_horizon(plan.instrument_id, now, FREQUENCY)
        bars = tuple(bar for bar in plan.bars if provider._as_utc(bar.timestamp) <= horizon)
    if not bars:
        raise DelistedRestoreError(
            f"{plan.instrument_id} has no immutable Tiingo bars at {now.isoformat()}"
        )
    rows: defaultdict[str, list[dict[str, object]]] = defaultdict(list)
    for bar in bars:
        stamp = pd.Timestamp(bar.timestamp)
        rows[stamp.strftime("%Y%m")].append(
            provider._bar_shard_row(bar, plan.instrument_id, stamp, TIINGO_IEX)
        )
    new_epoch = plan.pin.epoch + 1
    keys = {
        month: provider._BAR_CONSOLIDATED_PREFIX
        + provider._consolidated_shard_filename(series.slug, FREQUENCY, month, epoch=new_epoch)
        for month in rows
    }
    first_ts = provider._as_utc(bars[0].timestamp)
    raw_end = provider._as_utc(bars[-1].timestamp) + timedelta(days=1)
    coverage_end = (
        raw_end
        if plan.delisting_date is not None
        else min(raw_end, recordable_coverage_end(plan.instrument_id, now, FREQUENCY))
    )
    coverage_interval = (
        CoverageInterval(
            first_ts,
            coverage_end,
            CoverageKind.PRESENT,
            TIINGO_IEX,
            now,
            None,
        )
        if first_ts < coverage_end
        else None
    )
    with _claimed(series):
        current_pin = ledger.series(series.coverage_key)
        if current_pin != plan.pin:
            raise DelistedRestoreError(
                f"{plan.instrument_id} moved on before execute: {current_pin} != {plan.pin}"
            )
        _snapshot(backend, series, run_id, ledger, plan.pin)
        prior_keys = _shard_keys(backend, series)
        writer = BarShardWriter(
            backend,
            provider._merge_bar_rows_into_feather_bytes,
            partial(provider._on_cold_shards_written, backend, series),
            epoch=new_epoch,
        )
        report = writer.write_months(keys, rows, plan.instrument_id, FREQUENCY, 0)
        if report.status not in (BarWriteStatus.WRITTEN, BarWriteStatus.ALREADY_STORED) or any(
            not backend.exists(key) or read_series_epoch(backend.read_bytes(key)) != new_epoch
            for key in keys.values()
        ):
            raise DelistedRestoreError(
                f"{plan.instrument_id} written only partly ({report.status}: {report.detail}); "
                f"re-run or clean staged epoch-{new_epoch} shards"
            )
        compact_stage = provider.reconcile_series_compact_shards(
            plan.instrument_id, FREQUENCY, apply=True, epoch=new_epoch, prune_stale=False
        )
        if compact_stage.status not in (
            CompactReconcileStatus.CURRENT,
            CompactReconcileStatus.REBUILT,
            CompactReconcileStatus.NOT_COMPACTABLE,
        ):
            raise DelistedRestoreError(
                f"{plan.instrument_id} compact shard reconcile failed "
                f"({compact_stage.status.value}: epoch {compact_stage.epoch}); "
                f"roll back with --rollback {run_id}"
            )
        ledger.commit_repin(
            series.coverage_key,
            plan.pin,
            SeriesPin(TIINGO_IEX, new_epoch, SeriesConvention.VERIFIED),
            coverage_interval,
            now,
        )
        keep_keys = set(keys.values())
        if compact_stage.rebuilt_key is not None:
            keep_keys.add(compact_stage.rebuilt_key)
        for stale_key in prior_keys:
            if stale_key not in keep_keys:
                backend.delete(stale_key)
        _update_legacy_series_record(backend, series, TIINGO_IEX)
        provider._on_cold_shards_written(backend, series, include_compacts=True)


def rollback_restore(instrument_id: str, run_id: str, *, ledger: RepinLedger) -> None:
    """Put the snapshot's shards, legacy record, pin and coverage back, and verify all three."""
    series = _series(instrument_id)
    safe_run = _validate_run_id(run_id)
    backend = _backend()
    manifest = SnapshotManifest.model_validate_json(
        backend.read_bytes(_manifest_key(safe_run, series))
    )
    disallowed = [key for key in manifest.files if not _is_allowed_series_key(series, key)]
    if disallowed:
        raise DelistedRestoreError(
            f"snapshot {safe_run} of {instrument_id} contains unexpected key(s): "
            f"{sorted(disallowed)[:3]}"
        )
    originals = {
        key: backend.read_bytes(_copy_key(safe_run, series, key)) for key in manifest.files
    }
    if any(_sha256(data) != manifest.files[key] for key, data in originals.items()):
        raise DelistedRestoreError(f"snapshot {safe_run} of {instrument_id} is corrupt")
    with _claimed(series):
        pin = ledger.series(series.coverage_key)
        valid_pins = {
            manifest.pin,
            SeriesPin(TIINGO_IEX, manifest.pin.epoch + 1, manifest.pin.convention),
            SeriesPin(TIINGO_IEX, manifest.pin.epoch + 1, SeriesConvention.VERIFIED),
        }
        if pin is None or pin not in valid_pins:
            raise DelistedRestoreError(f"{instrument_id} moved on since run {safe_run}: {pin}")
        current_keys = _snapshot_keys(backend, series)
        for key, data in originals.items():
            if not backend.exists(key) or _sha256(backend.read_bytes(key)) != manifest.files[key]:
                backend.write_bytes(key, data)
        if pin != manifest.pin:
            ledger.restore_pin(series.coverage_key, pin, manifest.pin)
        for key in current_keys:
            if key not in originals:
                backend.delete(key)
        provider._on_cold_shards_written(backend, series, include_compacts=True)
        restored = {
            key: _sha256(backend.read_bytes(key)) for key in _snapshot_keys(backend, series)
        }
    if (
        restored != manifest.files
        or ledger.series(series.coverage_key) != manifest.pin
        or ledger.current_coverage(series.coverage_key) != manifest.coverage
    ):
        raise DelistedRestoreError(f"rollback of {instrument_id} does not match snapshot {run_id}")


def _incomplete_tiingo_repin_detail(
    backend: StorageBackend, ledger: RepinLedger, series: SeriesId, pin: SeriesPin
) -> str | None:
    """Return a refusal reason if a ``tiingo_iex`` series was left mid-repin (e.g., stale compact,
    stale legacy vendor record, or current-epoch shards lacking ledger coverage)."""
    compact_entries = provider._compact_scope_entries(backend, series.slug, FREQUENCY)
    for key in sorted(compact_entries):
        if read_series_epoch(backend.read_bytes(key)) != pin.epoch:
            return (
                f"{series.instrument_id} has incomplete {TIINGO_IEX} repin at epoch {pin.epoch}: "
                f"stale compact shard {key}; reconcile or --rollback before retrying"
            )
    legacy_key = _legacy_record_key(series)
    if backend.exists(legacy_key):
        legacy = _LegacySeriesRecord.model_validate_json(backend.read_bytes(legacy_key))
        if legacy.vendor != TIINGO_IEX:
            return (
                f"{series.instrument_id} has incomplete {TIINGO_IEX} repin at epoch {pin.epoch}: "
                f"legacy record vendor={legacy.vendor}; reconcile or --rollback before retrying"
            )
    current_shards = provider._current_shard_entries(
        series.instrument_id, FREQUENCY, backend, epoch=pin.epoch
    )
    if current_shards:
        months = sorted(
            month
            for key in current_shards
            if (month := parse_monthly_shard_month(key.rsplit("/", 1)[-1], series.shard_prefix))
            is not None
        )
        if months:
            first_month_end = month_start(*next_month(*months[0]))
            present = [
                interval
                for interval in ledger.current_coverage(series.coverage_key)
                if interval.kind is CoverageKind.PRESENT and interval.vendor == TIINGO_IEX
            ]
            if not present or min(interval.start for interval in present) > first_month_end:
                return (
                    f"{series.instrument_id} has incomplete {TIINGO_IEX} repin at epoch "
                    f"{pin.epoch}: stored shards start at {months[0][0]:04d}-{months[0][1]:02d} "
                    f"without ledger coverage; reconcile or --rollback before retrying"
                )
    return None


def repin_yfinance_to_tiingo_cohort(
    instruments: Sequence[str],
    *,
    ledger: RepinLedger,
    tiingo: BarFetchSource,
    config: CohortRunConfig,
) -> tuple[CohortItemReport, ...]:
    """Plan or execute epoch-bump repin from ``yfinance_equity`` to ``tiingo_iex`` for live names.

    - Series already pinned to ``tiingo_iex`` are skipped idempotently with zero Tiingo requests.
    - Series Tiingo does not serve (HTTP 404 or empty history) are skipped cleanly and stay on
      ``yfinance_equity``.
    - Series failing close-parity or stored-month safety checks report ``REFUSED`` cleanly without
      modifying ledger or cold-store bytes.
    """
    if config.pause_seconds < 0:
        raise ValueError("pause_seconds must be non-negative")
    if config.execute and not config.run_id:
        raise ValueError("run_id is required when execute=True")

    backend = _backend()
    reports: list[CohortItemReport] = []
    fetched_any = False
    for instrument_id in instruments:
        try:
            series = _series(instrument_id)
        except DelistedRestoreError as exc:
            reports.append(
                CohortItemReport(
                    instrument_id=instrument_id,
                    status=CohortStatus.REFUSED,
                    detail=str(exc),
                )
            )
            continue

        pin = ledger.series(series.coverage_key)
        if pin is not None and pin.vendor == TIINGO_IEX:
            incomplete_detail = _incomplete_tiingo_repin_detail(backend, ledger, series, pin)
            if incomplete_detail is not None:
                reports.append(
                    CohortItemReport(
                        instrument_id=instrument_id,
                        status=CohortStatus.REFUSED,
                        detail=incomplete_detail,
                        previous_vendor=pin.vendor,
                        previous_epoch=pin.epoch,
                    )
                )
                continue
            reports.append(
                CohortItemReport(
                    instrument_id=instrument_id,
                    status=CohortStatus.ALREADY_TIINGO,
                    detail=f"already pinned to {TIINGO_IEX} (epoch {pin.epoch})",
                    previous_vendor=pin.vendor,
                    previous_epoch=pin.epoch,
                )
            )
            continue
        if pin is None or pin.vendor != YFINANCE_EQUITY:
            reports.append(
                CohortItemReport(
                    instrument_id=instrument_id,
                    status=CohortStatus.REFUSED,
                    detail=(
                        f"{instrument_id} is not pinned to {YFINANCE_EQUITY}: {pin and pin.vendor}"
                    ),
                    previous_vendor=pin.vendor if pin is not None else None,
                    previous_epoch=pin.epoch if pin is not None else None,
                )
            )
            continue

        if fetched_any and config.pause_seconds > 0:
            config.sleep(config.pause_seconds)
        fetched_any = True

        try:
            plan = plan_live_repin(
                instrument_id,
                ledger=ledger,
                tiingo=tiingo,
                now=config.now,
                options=LiveRepinOptions(
                    listing_date=config.listing_dates.get(instrument_id),
                    min_repin_date=config.min_repin_dates.get(instrument_id),
                    allow_corporate_action_rebasis=config.allow_corporate_action_rebasis,
                    audit_source=config.audit_source,
                ),
            )
        except TiingoUnservedError as exc:
            reports.append(
                CohortItemReport(
                    instrument_id=instrument_id,
                    status=CohortStatus.SKIPPED_TIINGO_UNSERVED,
                    detail=str(exc),
                    previous_vendor=pin.vendor,
                    previous_epoch=pin.epoch,
                )
            )
            continue
        except DelistedRestoreError as exc:
            reports.append(
                CohortItemReport(
                    instrument_id=instrument_id,
                    status=CohortStatus.REFUSED,
                    detail=str(exc),
                    previous_vendor=pin.vendor,
                    previous_epoch=pin.epoch,
                )
            )
            continue

        if config.execute:
            execute_restore(plan, ledger=ledger, run_id=config.run_id, now=config.now)
            status = CohortStatus.REPINNED
        else:
            status = CohortStatus.PLANNED
        reports.append(
            CohortItemReport(
                instrument_id=instrument_id,
                status=status,
                detail=plan.summary(),
                previous_vendor=plan.pin.vendor,
                previous_epoch=plan.pin.epoch,
                new_epoch=plan.pin.epoch + 1,
                tiingo_bars=len(plan.bars),
                stored_days=plan.stored_days,
                median_close_diff=plan.median_close_diff,
                pre_listing_days_dropped=plan.pre_listing_days_dropped,
                min_repin_date=plan.min_repin_date,
                pre_min_repin_days_dropped=plan.pre_min_repin_days_dropped,
            )
        )
    return tuple(reports)

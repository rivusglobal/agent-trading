"""``WindowedBarSource``: one UTC-day bar slice per call for streaming replay.

The eager path holds every bar in memory (about 10 GiB for a 1s prediction window, OOM).
This lets ``replay_streaming`` load one day at a time from the same tiered cache
(``HistoricalDataFetcher.load_bars_tiered``), producing byte-identical bars.

Streaming never live-fetches: a cache gap is a prewarm failure raised by
:meth:`assert_prewarmed` before simulation. Prediction instruments are densified on read
(``densify_trade_day_slice``), stateful across days: see :attr:`_carry_state` and the
ordering contract on :meth:`day_slice`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from rivus.core.backtesting.prewarm_scan import PrewarmScan
from rivus.core.backtesting.types import UnusableBarUnit
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.market_data.bars.rest_conversion import (
    convert_rest_bars_to_engine_bars,
)
from rivus.core.market_data.bars.window import BarWindow, filter_bars_in_window
from rivus.core.market_data.client import Bar as RestBar
from rivus.core.market_data.closure.types import SkipCause
from rivus.core.prediction_markets.contracts.fetch_window import contract_fetch_window
from rivus.core.prediction_markets.contracts.liveness import (
    ContractLivenessIndex,
    is_expired_strictly_before,
)
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.data.prewarm_manifest import MaterializedWindow
from rivus.core.prediction_markets.data.trade_bar_densify import (
    DensifyCarryState,
    densify_trade_day_slice,
)
from rivus.core.prediction_markets.data.types import DensifyDaySlice
from rivus.core.prediction_markets.game_market.nba_bar_file_span import (
    NbaBarSpan,
    nba_span_inside_window,
)
from rivus.core.prediction_markets.instrument_convention import (
    densifies_missing_buckets,
    has_precise_trade_bar_window,
    is_per_game_bar_instrument,
    is_trade_bar_instrument,
    reject_unsupported_instrument,
)

logger = logging.getLogger(__name__)

_ONE_DAY = timedelta(days=1)

# A truncated/missing manifest can span most of a large rolling universe at
# once. An unbounded per-key detail list would blow past the batch/log-tail
# error-message budget and truncate mid-message, losing the leading facts —
# the same reasoning ``trade_bar_density_gate._MAX_DETAILED_VIOLATIONS``
# documents. Cap the detail list; the leading summary count is unaffected.
_MAX_DETAILED_PREWARM_GAPS = 10


@dataclass(frozen=True)
class RealizedBarCoverage:
    """Realized bar count and first-bar timestamp for one ``(instrument, frequency)``.

    ``first_close`` anchors the density gate's completeness ratio to the first realized
    bar, so onboarding lag is not a density failure. Only keys with at least one bar get
    one (:meth:`WindowedBarSource.assert_prewarmed` raises otherwise).
    """

    count: int
    first_close: datetime


@dataclass
class _LastServedDay:
    """Mutable box for :meth:`WindowedBarSource.day_slice`'s ordering guard (held by a frozen
    dataclass).
    """

    value: Optional[datetime] = None


class WindowedBarFetcher(Protocol):
    """What streaming replay reads from the wired historical data fetcher."""

    @property
    def dense_trade_bars(self) -> bool: ...

    def materialized_prewarm_window(
        self, instrument_id: str, frequency: str
    ) -> MaterializedWindow | None: ...

    def load_bars_tiered(
        self,
        instrument_id: str,
        frequency: str,
        start: datetime,
        end: datetime,
        *,
        inclusive_end: bool = False,
    ) -> list[RestBar]: ...

    def nba_game_bar_span(self, instrument_id: str, frequency: str) -> NbaBarSpan | None: ...


def utc_day_floor(moment: datetime) -> datetime:
    """Return the UTC midnight at or before ``moment`` (timezone-aware)."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)


def trade_bar_manifest_gaps(
    declared_keys: set[Tuple[str, str]],
    contract_specs: Mapping[str, PredictionContractSpec],
    fetcher: WindowedBarFetcher,
    start: datetime,
    end: datetime,
) -> list[UnusableBarUnit]:
    """Declared prediction trade-bar keys whose manifest entry does not cover the window.

    No resolved spec is ``NO_CONTRACT_SPEC``; a missing or truncated entry is
    ``PREWARM_GAP``. The executor excludes them; an uncovered window is never densified.
    A US-venue id still raises.
    """
    units: list[UnusableBarUnit] = []
    for instrument_id, frequency in sorted(declared_keys):
        reject_unsupported_instrument(instrument_id)
        if not is_trade_bar_instrument(instrument_id):
            continue
        spec = contract_specs.get(instrument_id)
        if spec is None:
            units.append(
                UnusableBarUnit(
                    instrument_id,
                    frequency,
                    SkipCause.NO_CONTRACT_SPEC,
                    f"{instrument_id} @ {frequency} is a prediction trade-bar instrument "
                    "declared for backtest replay, but no resolved PredictionContractSpec "
                    "is available for it (contract resolution should have produced one) — "
                    "cannot compute its contract-bounded prewarm window.",
                )
            )
            continue
        requested_start, requested_end = contract_fetch_window(spec, start, end)
        entry = fetcher.materialized_prewarm_window(instrument_id, frequency)
        if entry is None:
            detail = (
                f"{instrument_id} @ {frequency}: requested "
                f"[{requested_start.isoformat()}, {requested_end.isoformat()}) — "
                "no prewarm manifest entry recorded"
            )
        elif not entry.covers(requested_start, requested_end):
            detail = (
                f"{instrument_id} @ {frequency}: requested "
                f"[{requested_start.isoformat()}, {requested_end.isoformat()}) vs "
                f"manifest-covered [{entry.materialized_start.isoformat()}, "
                f"{entry.materialized_end.isoformat()})"
            )
        else:
            continue
        units.append(UnusableBarUnit(instrument_id, frequency, SkipCause.PREWARM_GAP, detail))
    return units


def unusable_bar_units_message(
    units: Sequence[UnusableBarUnit], start: datetime, end: datetime
) -> str:
    """The fail-loud message for ``units`` (the first cause present, in the strict check order)."""
    for cause in (
        SkipCause.NO_CONTRACT_SPEC,
        SkipCause.PREWARM_GAP,
        SkipCause.BARS_OUTSIDE_WINDOW,
        SkipCause.NO_BARS,
    ):
        group = [u for u in units if u.cause is cause]
        if not group:
            continue
        if cause is SkipCause.NO_CONTRACT_SPEC:
            return group[0].detail
        if cause is SkipCause.PREWARM_GAP:
            shown = group[:_MAX_DETAILED_PREWARM_GAPS]
            detail = "; ".join(u.detail for u in shown)
            if len(group) > len(shown):
                detail += f"; +{len(group) - len(shown)} more"
            return (
                f"Backtest prediction prewarm manifest does not cover the requested "
                f"window for {len(group)} instrument/frequency pair(s): {detail}. The trusted "
                "parent's materialized-window manifest is the authoritative record of what it "
                "prewarmed (recorded even when zero bars landed) — a missing or truncated entry "
                "means the durable cache/materialize step did not cover this window, "
                "independent of what bars densify would otherwise fabricate. Run the "
                "prewarm/materialize step so the manifest covers this window before running "
                "this backtest."
            )
        if cause is SkipCause.BARS_OUTSIDE_WINDOW:
            return (
                "NBA game bar files are not wholly inside the replay window "
                f"[{start.isoformat()}, {end.isoformat()}): " + ", ".join(u.detail for u in group)
            )
        return (
            "Streaming backtest prewarm coverage is missing for: "
            + ", ".join(u.detail for u in group)
            + f" over [{start.isoformat()}, {end.isoformat()}). Streaming never "
            "live-fetches — run the prewarm/materialize step so the tiered/durable "
            "cache is populated before launching a streaming backtest."
        )
    raise ValueError("no unusable bar units to describe")


def assert_manifest_covers_window(
    declared_keys: set[Tuple[str, str]],
    contract_specs: Mapping[str, PredictionContractSpec],
    fetcher: WindowedBarFetcher,
    start: datetime,
    end: datetime,
) -> None:
    """Fail loud unless every declared prediction trade-bar key's manifest entry covers
    ``contract_fetch_window(spec, start, end)``.

    Strict form of :func:`trade_bar_manifest_gaps`. The executor does not call this: both replay
    paths exclude gap keys instead (standing order 13). Densification can fabricate bars, so a
    window the parent never materialized must not be replayed. Only
    ``is_trade_bar_instrument`` keys are checked.

    ``start``/``end`` must be the raw replay window, NOT warmup-extended: the manifest writer
    derives its window the same way. ``declared_keys`` may include non-prediction keys.

    Raises:
        RuntimeError: a prediction key has no ``PredictionContractSpec`` (a resolution bug), or
            keys have a missing or truncated manifest entry (names up to
            :data:`_MAX_DETAILED_PREWARM_GAPS`, then "+N more").
    """
    units = trade_bar_manifest_gaps(declared_keys, contract_specs, fetcher, start, end)
    if units:
        raise RuntimeError(unusable_bar_units_message(units, start, end))


@dataclass(frozen=True)
class WindowedBarSource:
    """Yields one UTC-day bar slice per call from the tiered/durable cache.

    Attributes:
        fetcher: The already-wired ``HistoricalDataFetcher`` the eager path uses.
            Reuses its ``load_bars_tiered`` disk→S3 routing so a day slice is a
            sub-slice of the corresponding eager fetch.
        instruments: Ordered instrument ids. The order MUST match the eager
            ``bars`` insertion order (both come from ``_all_data_instruments``)
            so equal-timestamp tie-breaks in the merge sort match the eager
            global sort exactly.
        frequencies_by_instrument: Per-instrument bar frequencies (same source as
            the eager fetch loop: ``_frequencies_for_instrument``).
        contract_specs: Resolved prediction-contract specs, keyed by instrument
            id. Drives :meth:`is_settled_before`. Non-prediction instruments
            (crypto/equity) are absent and never settle.
    """

    fetcher: WindowedBarFetcher
    instruments: Sequence[str]
    frequencies_by_instrument: Mapping[str, Sequence[str]]
    contract_specs: Mapping[str, PredictionContractSpec] = field(default_factory=dict)
    # Cross-day densify carry state, keyed by ``(instrument_id, frequency)`` —
    # mutated in place across successive ``day_slice()`` calls (see the ordering
    # contract on that method). NEVER read/written by ``assert_prewarmed``,
    # which threads its own throwaway local dict so its prepare-time scan
    # cannot leave this primed to the end of the window before real replay's
    # ``day_slice()`` calls start.
    _carry_state: Dict[Tuple[str, str], DensifyCarryState] = field(
        default_factory=dict, repr=False, compare=False
    )
    _last_served_day: _LastServedDay = field(
        default_factory=_LastServedDay, repr=False, compare=False
    )
    # Built once from `instruments` + `contract_specs`; `day_slice`
    # and `assert_prewarmed` both iterate `live_on_day` instead of walking the
    # full `instruments` list on every day. Must be the SAME index instance
    # consumed by both -- a second, subtly different filter on one of the two
    # paths is the failure mode this index exists to prevent.
    _liveness_index: ContractLivenessIndex = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_liveness_index",
            ContractLivenessIndex(instruments=self.instruments, contract_specs=self.contract_specs),
        )

    def _instrument_day_slice(
        self,
        instrument_id: str,
        day_start: datetime,
        carry_state: Dict[Tuple[str, str], DensifyCarryState],
    ) -> Dict[str, List[Bar]]:
        """Return ``{frequency: [Bar]}`` for one instrument over ``[day, day+1)``.

        The upper bound is HALF-OPEN on the bar's close instant (prediction markets keep inclusive
        close): a bar closing at UTC midnight belongs to the next slice, so the slices' union equals
        the eager read with no double dispatch (streaming has no per-timestamp dedupe).

        Lists are sorted and clipped. Prediction instruments are densified BEFORE conversion,
        threading ``carry_state``: ``self._carry_state`` for real replay, a throwaway dict for
        scans. Reads use ``load_bars_tiered`` (no live fetch) and the eager path's
        ``convert_rest_bars_to_engine_bars``.
        """

        day_end = day_start + _ONE_DAY
        should_densify = densifies_missing_buckets(instrument_id) and self.fetcher.dense_trade_bars
        spec = self.contract_specs.get(instrument_id)
        # Default to the instrument's own convention (see the docstring): an
        # inclusive upper bound for prediction trade bars (and per-game NBA bars,
        # which are then assigned by start stamp below), half-open by close for
        # everything else.
        inclusive_day_end = has_precise_trade_bar_window(
            instrument_id
        ) or is_per_game_bar_instrument(instrument_id)
        # REST bars (``load_bars_tiered`` return type) before conversion — typed as
        # a bare list to match ``convert_rest_bars_to_engine_bars``'s signature.
        raw: Dict[str, list] = {}
        for frequency in self.frequencies_by_instrument[instrument_id]:
            bars = self.fetcher.load_bars_tiered(
                instrument_id,
                frequency,
                day_start,
                day_end,
                inclusive_end=inclusive_day_end,
            )
            # Re-clip via the SAME venue-aware boundary check `load_bars_tiered`
            # already applied internally — NOT a generic `[day_start, day_end)`
            # filter, because the prediction family's close-instant predicate ignores the
            # flag and NBA bars still need their own start-stamp assignment below.
            window = BarWindow(day_start, day_end, inclusive_day_end)
            in_window = filter_bars_in_window(bars, instrument_id, frequency, window)
            if is_per_game_bar_instrument(instrument_id):
                # A per-game NBA file spans several UTC days and is served to each, and
                # an inclusive upper bound admits a bar ending exactly at midnight to
                # BOTH adjacent slices. Assign every bar to exactly one day: the day of
                # its start stamp.
                in_window = [bar for bar in in_window if day_start <= bar.timestamp < day_end]
            in_window.sort(key=lambda bar: bar.timestamp)
            if should_densify:
                key = (instrument_id, frequency)
                carry = carry_state.get(key, DensifyCarryState())
                dense, carry = densify_trade_day_slice(
                    in_window,
                    DensifyDaySlice(
                        instrument_id=instrument_id,
                        day_start=day_start,
                        day_end=day_end,
                        frequency=frequency,
                        spec=spec,
                    ),
                    carry,
                )
                carry_state[key] = carry
                raw[frequency] = dense
            else:
                raw[frequency] = in_window
        return convert_rest_bars_to_engine_bars({instrument_id: raw})[instrument_id]

    def day_slice(self, day: datetime) -> Dict[str, Dict[str, List[Bar]]]:
        """Return bars for ``[day, day+1)`` across all live instruments/frequencies.

        ``day`` is floored to UTC midnight. Instruments not live that day
        (``ContractLivenessIndex.live_on_day``) are omitted; the rest keep declared order, so
        merge-sort ties reproduce the eager global sort.

        MUST be called in strictly ascending day order, once per day: densification carries state
        across calls, and a repeated or out-of-order call raises ``RuntimeError``.
        """
        day_start = utc_day_floor(day)
        last_served = self._last_served_day.value
        if last_served is not None and day_start <= last_served:
            raise RuntimeError(
                f"WindowedBarSource.day_slice called out of order: {day_start.isoformat()} "
                f"is not strictly after the last served day {last_served.isoformat()}. "
                "day_slice must be called in strictly ascending day order exactly once "
                "per day — the prediction densify carry state is order-dependent and a "
                "repeated or out-of-order call would silently corrupt forward-fill."
            )
        self._last_served_day.value = day_start

        live_instruments = self._liveness_index.live_on_day(day_start)
        slice_: Dict[str, Dict[str, List[Bar]]] = {}
        total_bars = 0
        for instrument_id in live_instruments:
            per_freq = self._instrument_day_slice(instrument_id, day_start, self._carry_state)
            slice_[instrument_id] = per_freq
            total_bars += sum(len(bars) for bars in per_freq.values())
        logger.info(
            "windowed_day_slice",
            extra={
                "day": day_start.isoformat(),
                "instruments": len(self.instruments),
                "live_instruments": len(live_instruments),
                "bars": total_bars,
            },
        )
        return slice_

    def assert_prewarmed(
        self, start: datetime, end: datetime
    ) -> Dict[Tuple[str, str], RealizedBarCoverage]:
        """Fail loud unless every instrument/frequency has cached bars in-window.

        1. Each prediction trade-bar key must be covered by the parent's recorded manifest
           (``materialized_prewarm_window`` vs the same ``contract_fetch_window``). Never inferred
           from bars, which densify can fabricate. A missing entry always fails.
        2. Then every day of ``[start, end)`` is scanned for every live declared instrument (no
           short-circuit, so a hole in the middle is seen). A key with zero bars over the whole
           window raises ``RuntimeError`` (streaming never live-fetches).

        Uses a throwaway densify carry-state, never ``self._carry_state``.

        Returns:
            ``RealizedBarCoverage`` (count and first-bar time only, ``O(instruments x
            frequencies)`` memory) per declared key, for the same density gate the eager path runs.
        """
        scan = self.scan_prewarmed(start, end)
        if scan.unusable:
            raise RuntimeError(unusable_bar_units_message(scan.unusable, start, end))
        return dict(scan.realized)

    def scan_prewarmed(self, start: datetime, end: datetime) -> PrewarmScan:
        """Scan every declared key; report unusable ones instead of raising
        (:meth:`assert_prewarmed` is the strict wrapper).

        An uncovered key is never read, so nothing is densified into it: excluded, not
        filled.
        """
        window_start = utc_day_floor(start)
        declared_keys = {
            (instrument_id, frequency)
            for instrument_id in self.instruments
            for frequency in self.frequencies_by_instrument[instrument_id]
        }
        manifest_gaps = trade_bar_manifest_gaps(
            declared_keys, self.contract_specs, self.fetcher, start, end
        )
        gap_ids = {u.instrument_id for u in manifest_gaps}

        covered: Dict[Tuple[str, str], bool] = {}
        counts: Dict[Tuple[str, str], int] = {}
        first_closes: Dict[Tuple[str, str], datetime] = {}
        carry_state: Dict[Tuple[str, str], DensifyCarryState] = {}
        day = window_start
        while day < end:
            for instrument_id in self._liveness_index.live_on_day(day):
                if instrument_id in gap_ids:
                    continue
                per_freq = self._instrument_day_slice(instrument_id, day, carry_state)
                for frequency, bars in per_freq.items():
                    if not bars:
                        continue
                    key = (instrument_id, frequency)
                    covered[key] = True
                    counts[key] = counts.get(key, 0) + len(bars)
                    if key not in first_closes:
                        first_closes[key] = min(bar.end_ts for bar in bars)
            day += _ONE_DAY

        # Per-game NBA bars: admission is whole-span-inside-window (nba_span_inside_window,
        # the same rule the universe filter applies). A game whose bar file lies partly or
        # wholly outside [start, end) cannot be fully replayed by day_slice: it is reported
        # unusable (the executor excludes it), never passed as covered.
        outside_units = [
            UnusableBarUnit(
                instrument_id,
                frequency,
                SkipCause.BARS_OUTSIDE_WINDOW,
                f"{instrument_id} @ {frequency} (bar span {span[0].date()}..{span[1].date()})",
            )
            for instrument_id, frequency in sorted(declared_keys)
            if is_per_game_bar_instrument(instrument_id)
            for span in [self.fetcher.nba_game_bar_span(instrument_id, frequency)]
            if span is not None and not nba_span_inside_window(span, start, end)
        ]
        flagged_ids = gap_ids | {u.instrument_id for u in outside_units}
        no_bar_units = [
            UnusableBarUnit(
                instrument_id, frequency, SkipCause.NO_BARS, f"{instrument_id} @ {frequency}"
            )
            for instrument_id, frequency in sorted(declared_keys)
            if instrument_id not in flagged_ids and not covered.get((instrument_id, frequency))
        ]
        unusable = (*manifest_gaps, *outside_units, *no_bar_units)
        unusable_ids = {u.instrument_id for u in unusable}
        return PrewarmScan(
            realized={
                key: RealizedBarCoverage(count=counts[key], first_close=first_closes[key])
                for key in declared_keys
                if key[0] not in unusable_ids
            },
            unusable=unusable,
        )

    def is_settled_before(self, instrument_id: str, day: datetime) -> bool:
        """True when the contract expired strictly before ``day``; instruments without a spec
        never settle and are never evicted
        (:func:`~rivus.core.prediction_markets.contracts.liveness.is_expired_strictly_before`).
        """
        spec = self.contract_specs.get(instrument_id)
        if spec is None:
            return False
        return is_expired_strictly_before(spec, day)

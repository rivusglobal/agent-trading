"""DecisionLogScoreSource — AlphaScoreSource backed by an append-only DecisionLog.

Enforces strict ``AS_OF`` visibility (``visible_from <= ctx.timestamp``: ``recorded_at`` for a
forward-recorded decision, else ``decision_instant``). Of the visible records the newest
``decision_instant`` wins, so an older decision recorded late never replaces a newer one; equal
instants resolve by when they became visible, then file order. An explicit
:class:`HoldPolicy`: under ``HOLD_UNTIL_NEXT_DECISION`` (the default), sparse decisions (such as
a daily agent replayed on an hourly grid) remain active until the next decision without tripping
:data:`ALPHA_SIGNAL_MAX_STALENESS_PERIODS`. Under ``EXPIRE_AFTER_DURATION``, exceeding
``max_hold_duration`` raises :class:`StaleDecisionError`.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import ClassVar

import numpy as np
import pandas as pd

from rivus.core.contracts.decision_log import (
    DecisionAction,
    DecisionLog,
    DecisionLogError,
    DecisionProvenance,
    DecisionRecord,
    HoldPolicy,
    require_utc_datetime,
)
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.research.analysis.instrument_key import (
    InstrumentColumnClaim,
    InstrumentSkip,
    InstrumentSkipReason,
    resolve_instrument_columns,
)
from rivus.core.strategies.pipeline.alpha.errors import AlphaCoverageError
from rivus.core.strategies.pipeline.alpha.types import AlphaOmission
from rivus.core.strategies.pipeline.combination_method import CombinationMethod
from rivus.core.strategies.pipeline.coverage_verdict import CoverageVerdict
from rivus.core.strategies.pipeline.inline.types import InlineAlphaTiming
from rivus.core.strategies.pipeline.instrument.errors import InstrumentCoverageGapError
from rivus.core.strategies.pipeline.types import BarAlphaScores
from rivus.core.strategies.pipeline.warmup.hold_ledger import WarmupHoldLedger


class StaleDecisionError(RuntimeError):
    """A decision exceeded ``max_hold_duration`` under ``HoldPolicy.EXPIRE_AFTER_DURATION``."""

    def __init__(
        self,
        *,
        run_id: str,
        instrument_id: str,
        last_decision_instant: datetime,
        as_of: datetime,
        max_hold_duration: timedelta,
    ) -> None:
        self.run_id = run_id
        self.instrument_id = instrument_id
        self.last_decision_instant = last_decision_instant
        self.as_of = as_of
        self.max_hold_duration = max_hold_duration
        super().__init__(
            f"Decision for {run_id}/{instrument_id} is stale at {as_of.isoformat()}: "
            f"last decision at {last_decision_instant.isoformat()} "
            f"({as_of - last_decision_instant} ago, exceeds max_hold_duration={max_hold_duration})"
        )


@dataclass(frozen=True)
class _InstrumentTimeline:
    """Resolved scores for one (run_id, instrument_id), ordered by when each became visible."""

    instants: tuple[datetime, ...]
    decided: tuple[datetime, ...]
    scores: tuple[float, ...]


def _resolve_timeline(records: list[tuple[int, DecisionRecord]]) -> _InstrumentTimeline:
    ordered = sorted(records, key=lambda item: (item[1].visible_from, item[0]))
    instants: list[datetime] = []
    decided: list[datetime] = []
    scores: list[float] = []
    current: float | None = None
    for _, record in ordered:
        if decided and record.decision_instant < decided[-1]:
            continue  # recorded late: a newer decision is already visible
        if record.target_weight is not None:
            current = float(record.target_weight)
        elif record.action is DecisionAction.BUY:
            current = 1.0
        elif record.action is DecisionAction.SELL:
            current = -1.0
        elif record.action is DecisionAction.EXIT:
            current = 0.0
        elif record.action is DecisionAction.HOLD:
            current = 0.0 if current is None else current
        else:
            raise DecisionLogError(f"unsupported decision action: {record.action!r}")
        instants.append(record.visible_from)
        decided.append(record.decision_instant)
        scores.append(current)
    return _InstrumentTimeline(
        instants=tuple(instants), decided=tuple(decided), scores=tuple(scores)
    )


def _validate_hold_policy(hold_policy: HoldPolicy, max_hold_duration: timedelta | None) -> None:
    if hold_policy is HoldPolicy.HOLD_UNTIL_NEXT_DECISION:
        if max_hold_duration is not None:
            raise DecisionLogError(
                "max_hold_duration is only allowed with HoldPolicy.EXPIRE_AFTER_DURATION"
            )
    elif hold_policy is HoldPolicy.EXPIRE_AFTER_DURATION:
        if max_hold_duration is None or max_hold_duration <= timedelta(0):
            raise DecisionLogError(
                "HoldPolicy.EXPIRE_AFTER_DURATION requires max_hold_duration > 0"
            )
    else:
        raise DecisionLogError(f"unsupported hold_policy: {hold_policy!r}")


def _resolve_run_ids(log: DecisionLog, run_ids: tuple[str, ...] | None) -> tuple[str, ...]:
    if run_ids is None:
        resolved = log.run_ids
    else:
        for run_id in run_ids:
            if not run_id.strip():
                raise DecisionLogError("DecisionLogScoreSource.run_ids must be non-empty")
        if len(set(run_ids)) != len(run_ids):
            raise DecisionLogError("DecisionLogScoreSource.run_ids must not contain duplicates")
        resolved = run_ids
    if not resolved:
        raise DecisionLogError("DecisionLogScoreSource requires at least one run_id")
    return resolved


@dataclass(frozen=True)
class DecisionLogScoreSource:
    """Implements :class:`AlphaScoreSource` over a :class:`DecisionLog` with AS_OF visibility."""

    log: DecisionLog
    run_ids: tuple[str, ...] | None = None
    hold_policy: HoldPolicy = HoldPolicy.HOLD_UNTIL_NEXT_DECISION
    max_hold_duration: timedelta | None = None
    _resolved_run_ids: tuple[str, ...] = field(init=False, repr=False, compare=False)
    _source_columns: frozenset[str] = field(init=False, repr=False, compare=False)
    _timelines: dict[str, dict[str, _InstrumentTimeline]] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        _validate_hold_policy(self.hold_policy, self.max_hold_duration)
        resolved = _resolve_run_ids(self.log, self.run_ids)

        selected = frozenset(resolved)
        grouped: dict[str, dict[str, list[tuple[int, DecisionRecord]]]] = {
            run_id: {} for run_id in resolved
        }
        columns: set[str] = set()
        for seq, entry in enumerate(self.log.entries):
            if entry.run_id not in selected:
                continue
            columns.add(entry.instrument_id)
            grouped[entry.run_id].setdefault(entry.instrument_id, []).append((seq, entry))

        timelines: dict[str, dict[str, _InstrumentTimeline]] = {
            run_id: {
                instrument_id: _resolve_timeline(records)
                for instrument_id, records in by_instrument.items()
            }
            for run_id, by_instrument in grouped.items()
        }
        object.__setattr__(self, "_resolved_run_ids", resolved)
        object.__setattr__(self, "_source_columns", frozenset(columns))
        object.__setattr__(self, "_timelines", timelines)

    @classmethod
    def from_jsonl_text(
        cls,
        text: str,
        *,
        run_ids: tuple[str, ...] | None = None,
        hold_policy: HoldPolicy = HoldPolicy.HOLD_UNTIL_NEXT_DECISION,
        max_hold_duration: timedelta | None = None,
    ) -> DecisionLogScoreSource:
        """Parse decision-log JSONL text and wrap it as an :class:`AlphaScoreSource`."""
        return cls(
            log=DecisionLog.from_jsonl_text(text),
            run_ids=run_ids,
            hold_policy=hold_policy,
            max_hold_duration=max_hold_duration,
        )

    @property
    def alpha_ids(self) -> tuple[str, ...]:
        """Run ids exposed in score-vector order."""
        return self._resolved_run_ids

    @property
    def provenance(self) -> DecisionProvenance:
        """Provenance label of the underlying decision log."""
        return self.log.provenance

    def scores_at(self, ctx: DataContext) -> BarAlphaScores:
        """Return AS_OF scores at ``ctx.timestamp`` (visible iff ``visible_from <= cut``)."""
        cut = require_utc_datetime(ctx.timestamp, "ctx.timestamp")
        active = tuple(ctx.universe.active())
        claims = {
            claim.instrument_id: claim
            for claim in resolve_instrument_columns(active, self._source_columns)
        }
        values: dict[str, np.ndarray] = {}
        skipped: dict[str, InstrumentSkip] = {}
        for instrument_id in active:
            claim: InstrumentColumnClaim = claims[instrument_id]
            if claim.column is None:
                reason = claim.reason or InstrumentSkipReason.NO_FRAME
                skipped[instrument_id] = InstrumentSkip(instrument_id, reason)
                continue
            row = np.full(len(self._resolved_run_ids), np.nan, dtype=float)
            for idx, run_id in enumerate(self._resolved_run_ids):
                timeline = self._timelines[run_id].get(claim.column)
                if timeline is None:
                    continue
                pos = bisect_right(timeline.instants, cut)
                if pos == 0:
                    continue
                last_instant = timeline.decided[pos - 1]
                if (
                    self.hold_policy is HoldPolicy.EXPIRE_AFTER_DURATION
                    and self.max_hold_duration is not None
                    and cut - last_instant > self.max_hold_duration
                ):
                    raise StaleDecisionError(
                        run_id=run_id,
                        instrument_id=instrument_id,
                        last_decision_instant=last_instant,
                        as_of=cut,
                        max_hold_duration=self.max_hold_duration,
                    )
                row[idx] = timeline.scores[pos - 1]
            values[instrument_id] = row
        return BarAlphaScores(values=values, skipped=skipped)

    def first_score_ahead(
        self, alpha_id: str, instrument_id: str, ctx: DataContext
    ) -> pd.Timestamp | None:
        """First visible instant strictly ahead of ``ctx.timestamp`` (leading warmup)."""
        active = tuple(ctx.universe.active())
        requested = active if instrument_id in active else (*active, instrument_id)
        claims = {
            claim.instrument_id: claim
            for claim in resolve_instrument_columns(requested, self._source_columns)
        }
        claim = claims[instrument_id]
        if claim.column is None:
            return None
        by_instrument = self._timelines.get(alpha_id)
        if by_instrument is None:
            return None
        timeline = by_instrument.get(claim.column)
        if timeline is None or not timeline.instants:
            return None
        cut = require_utc_datetime(ctx.timestamp, "ctx.timestamp")
        first = timeline.instants[0]
        if first > cut:
            return pd.Timestamp(first)
        return None

    def frame_keys(self) -> tuple[str, ...]:
        """Sorted instrument keys present in the selected runs."""
        return tuple(sorted(self._source_columns))

    def recorded_timings(self) -> tuple[InlineAlphaTiming, ...]:
        """Decision replay computes no inline alphas."""
        return ()

    def required_lookback_bars(self) -> int:
        """Stored decision replay needs zero bar history."""
        return 0


@dataclass(frozen=True)
class DecisionLogAlphaFamily:
    """Adapts :class:`DecisionLogScoreSource` for :class:`CrossSectionalStrategy`."""

    source: DecisionLogScoreSource
    method: CombinationMethod = CombinationMethod.EQUAL_WEIGHT
    source_label: str = "decision_log"
    _last_coverage: dict[datetime, tuple[int, dict[str, int], bool]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _first_omitted_at: dict[str, datetime] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _last_leading: dict[str, tuple[str, pd.Timestamp]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _last_unjoined: list[str] = field(default_factory=list, init=False, repr=False, compare=False)
    _recorded_skips: dict[InstrumentSkip, None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    warmup_ledger: WarmupHoldLedger = field(init=False, repr=False, compare=False)

    FEATURE_NAME: ClassVar[str] = "decision_score"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "warmup_ledger", WarmupHoldLedger(f"decision log {self.source_label}")
        )

    @property
    def provenance(self) -> DecisionProvenance:
        """Provenance label of the underlying decision log."""
        return self.source.provenance

    def warmup_ledgers(self) -> tuple[WarmupHoldLedger, ...]:
        """Warmup-hold ledger checked by the engine at run end."""
        return (self.warmup_ledger,)

    def recorded_signal_frame_skips(self) -> tuple[InstrumentSkip, ...]:
        """Every distinct instrument skip observed during the run."""
        return tuple(self._recorded_skips)

    def required_lookback_bars(self) -> int:
        """History bars needed by the underlying decision source."""
        return self.source.required_lookback_bars()

    def compute(self, ctx: DataContext) -> dict[str, dict[str, float]]:
        """Return ``{instrument_id: {"decision_score": score}}`` for the active universe."""
        bar_scores = self.source.scores_at(ctx)
        run_ids = self.source.alpha_ids
        omitted = np.zeros(len(run_ids), dtype=int)
        leading_only = True
        leading: dict[str, tuple[str, pd.Timestamp]] = {}
        panel: dict[str, dict[str, float]] = {}
        unjoined: list[str] = []
        skipped: list[InstrumentSkip] = []
        for instrument_id in ctx.universe.active():
            if instrument_id in bar_scores.skipped:
                unjoined.append(instrument_id)
                skipped.append(bar_scores.skipped[instrument_id])
                continue
            values = bar_scores.values[instrument_id]
            missing = ~np.isfinite(values)
            if missing.any():
                partial = not missing.all()
                if partial:
                    omitted += missing
                for run_id, is_missing in zip(run_ids, missing.tolist(), strict=False):
                    if not is_missing:
                        continue
                    first = self.source.first_score_ahead(run_id, instrument_id, ctx)
                    if first is not None:
                        if run_id not in leading or first < leading[run_id][1]:
                            leading[run_id] = (instrument_id, first)
                    elif partial:
                        leading_only = False
                continue
            panel[instrument_id] = {self.FEATURE_NAME: self._reduce(values)}
        omitted_by_run = {
            run_id: count
            for run_id, count in zip(run_ids, omitted.tolist(), strict=False)
            if count > 0
        }
        for run_id in omitted_by_run:
            self._first_omitted_at.setdefault(run_id, ctx.timestamp)
        self._last_leading.clear()
        self._last_leading.update(leading)
        self._last_coverage.clear()
        self._last_coverage[ctx.timestamp] = (len(panel), omitted_by_run, leading_only)
        self._last_unjoined.clear()
        self._last_unjoined.extend(unjoined)
        self._recorded_skips.update(dict.fromkeys(skipped))
        return panel

    def require_scored(self, ctx: DataContext, required: int) -> CoverageVerdict:
        """Hold flat during leading warmup; raise typed coverage errors on real gaps."""
        scored, omitted_by_run, leading_only = self._last_coverage[ctx.timestamp]
        if scored >= required:
            self.warmup_ledger.record_built()
            return CoverageVerdict.READY
        requested = tuple(ctx.universe.active())
        nothing_joined = bool(requested) and set(self._last_unjoined) == set(requested)
        if scored == 0 and not self._last_leading and nothing_joined and not omitted_by_run:
            raise InstrumentCoverageGapError(
                worldview_id=self.source_label,
                timestamp=ctx.timestamp,
                requested=requested,
                unjoined=tuple(self._last_unjoined),
                frame_keys=self.source.frame_keys(),
            )
        if not omitted_by_run and not self._last_leading:
            return CoverageVerdict.READY
        if leading_only:
            self.warmup_ledger.record_hold(
                ctx.timestamp,
                {
                    run_id: f"{instrument} first decided at {first.isoformat()}"
                    for run_id, (instrument, first) in self._last_leading.items()
                },
            )
            return CoverageVerdict.AWAITING_WARMUP
        raise AlphaCoverageError(
            worldview_id=self.source_label,
            timestamp=ctx.timestamp,
            required=required,
            scored=scored,
            omissions={
                run_id: AlphaOmission(count, self._first_omitted_at[run_id])
                for run_id, count in omitted_by_run.items()
            },
        )

    def _reduce(self, values: np.ndarray) -> float:
        if self.method is CombinationMethod.EQUAL_WEIGHT:
            return float(values.mean())
        if self.method is CombinationMethod.MAJORITY_VOTE:
            positives = values[values > 0.0]
            negatives = values[values < 0.0]
            if positives.size > negatives.size:
                return float(positives.mean())
            if negatives.size > positives.size:
                return float(negatives.mean())
            return 0.0
        raise ValueError(f"unsupported combination method: {self.method!r}")

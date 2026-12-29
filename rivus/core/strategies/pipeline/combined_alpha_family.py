"""CombinedAlphaFamily — an AlphaFamilyLike that blends N accepted alpha signals.

The one place multi-alpha combination logic lives. A templated strategy
(``rivus.agents.research.strategy.templates``) composes this family through
:class:`~rivus.core.strategies.pipeline.cross_sectional_strategy.CrossSectionalStrategy`;
the generated strategy source carries only the alpha ids and the reduction it
asked for, never the reduction itself.

**Scoring modes** (:class:`AlphaScoring`). ``INLINE`` runs each pool alpha's own family on
the engine's ``DataContext`` at ``ctx.timestamp`` (:class:`InlineScores`), with the source
loaded only through the hash-verified :class:`AlphaSourceLoader`; ``STORED`` (the paragraphs
below) reads persisted signal parquets and never imports alpha code. Both feed the same
combination, coverage and warm-up logic.

**Signal resolution (STORED).** Each alpha id names an accepted alpha-pool entry whose
scores are already persisted as a signal parquet. The key is a pure string
computation off ``worldview_id`` + ``alpha_id``, resolved through
``rivus.core.research.analysis.signal_store.signal_artifact_key`` — the single
owner of the signal-key convention — so locating an alpha's scores needs no DAO
round trip and — critically — no dynamic
import of the alpha's own code. Re-running an alpha's ``compute`` outside the
mining child's sandbox is exactly what this family does NOT do.

**As-of discipline.** This family reads persisted parquet rows rather than
``DataContext.get_field``, so it enforces the point-in-time cut itself, per alpha,
by the artifact's recorded ``row_key`` (:class:`SignalRowKey`, 5b1d):

- ``BAR_START`` (AlphaIcRunner): row ``t`` carries the close of the bar starting
  at ``t``, knowable only at that bar's END. ``ctx.timestamp`` is the end of the
  last completed bar, so the row is visible iff ``t + signal_period <=
  ctx.timestamp`` — the row keyed AT ``ctx.timestamp`` belongs to the bar still
  open. The same sealed-bar rule ``FieldStore`` applies to bar fields.
- ``AS_OF`` (FieldIcEvaluator, engine-recorded scores): row ``t`` is knowable at
  ``t``, so it is visible iff ``t <= ctx.timestamp``.
- No ``row_key`` (written before it was recorded): read exactly as before, ``t <=
  ctx.timestamp``, with a WARNING once per alpha per family — correct for an AS_OF artifact, a
  one-bar look-ahead for a BAR_START one, and the artifact does not say which.

The signal period is the artifact's own recorded ``bar_frequency``; an
artifact that records none (an older artifact, or a parquet-only promoted
alpha) is read at the context grid's frequency, the worldview's.

**Staleness.** Signal parquets are written by offline evaluation only; nothing
produces scores live. Past an artifact's newest row the as-of cut would hand back
that row on every bar, i.e. a frozen ranking. ``compute`` therefore raises
:class:`StaleAlphaSignalError` when ``as_of - newest_score_at >
ALPHA_SIGNAL_MAX_STALENESS_PERIODS * signal_period``, where ``as_of`` is the cut's
own reference instant (the newest row key that may be visible: ``ctx.timestamp``
less ``signal_period`` for ``BAR_START``, ``ctx.timestamp`` otherwise). The
``.meta.json`` is read on the first ``compute`` (the cut needs it every bar). On
an engine's final backtest bar (built at the bar END instant) the score
is at most one period behind ``as_of``, which is in-period, so in-window backtests
never fail; a run (backtest or engine) that goes further past its scores fails,
on whichever bar that happens, not only the first.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, ClassVar, Iterator

import numpy as np
import pandas as pd

from rivus.core.contracts.errors import CandidateContractViolationError
from rivus.core.infra.storage.alpha_identity import OwnerSegment
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.research.analysis.instrument_key import InstrumentSkip
from rivus.core.research.analysis.signal_store import (
    SIGNAL_META_SUFFIX,
    SIGNAL_PARQUET_SUFFIX,
    signal_artifact_key,
)
from rivus.core.strategies.pipeline.alpha.errors import AlphaCoverageError
from rivus.core.strategies.pipeline.alpha.score_source import AlphaScoreSource
from rivus.core.strategies.pipeline.alpha.scoring import AlphaScoring
from rivus.core.strategies.pipeline.alpha.types import AlphaOmission
from rivus.core.strategies.pipeline.combination_method import CombinationMethod
from rivus.core.strategies.pipeline.constant import PARTIAL_ROW_REWARN_MIN_BARS
from rivus.core.strategies.pipeline.coverage_verdict import CoverageVerdict
from rivus.core.strategies.pipeline.declared_alpha_source import DeclaredAlphaSource
from rivus.core.strategies.pipeline.inline.types import InlineAlphaTiming
from rivus.core.strategies.pipeline.inline_alpha_scores import InlineScores
from rivus.core.strategies.pipeline.instrument.errors import InstrumentCoverageGapError
from rivus.core.strategies.pipeline.stored_alpha_scores import StoredScores
from rivus.core.strategies.pipeline.warmup.hold_ledger import WarmupHoldLedger

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend

logger = logging.getLogger(__name__)


#: Sink for the signal keys constructed families declare, or ``None`` when no
#: collector is active (every context but the trusted parent's strategy build).
#: A ``ContextVar`` rather than a module global: the worker builds closures for
#: several jobs concurrently, and a leaked global would stage one job's alphas
#: into another job's sandbox scratch.
_DECLARED_KEY_SINK: ContextVar["list[str] | None"] = ContextVar(
    "combined_alpha_declared_key_sink", default=None
)


@contextmanager
def collect_declared_signal_keys() -> "Iterator[list[str]]":
    """Collect the signal keys every ``CombinedAlphaFamily`` built in this block declares.

    The trusted parent wraps its one strategy build in this so it can pre-stage
    exactly those artifacts into the network-isolated child's scratch (the child
    holds no AWS credential and cannot read them itself). Construction IS the
    declaration — no reflection over the built strategy, so a family held in a
    closure or a container is caught the same as one held on an attribute.
    """
    keys: list[str] = []
    token = _DECLARED_KEY_SINK.set(keys)
    try:
        yield keys
    finally:
        _DECLARED_KEY_SINK.reset(token)


#: Sink for the pool alphas inline-scoring families declare; same contract and ContextVar
#: rationale as ``_DECLARED_KEY_SINK``. The trusted parent resolves each declared alpha to a
#: hash-pinned source file for the engine child (``AlphaSourceLoader`` is the only importer).
_DECLARED_SOURCE_SINK: ContextVar["list[DeclaredAlphaSource] | None"] = ContextVar(
    "combined_alpha_declared_source_sink", default=None
)


@contextmanager
def collect_declared_alpha_sources() -> "Iterator[list[DeclaredAlphaSource]]":
    """Collect the pool alphas every inline ``CombinedAlphaFamily`` built in this block declares.

    Construction IS the declaration (like :func:`collect_declared_signal_keys`); the family
    imports nothing at construction, so the parent's strategy build runs no alpha code.
    """
    declared: list[DeclaredAlphaSource] = []
    token = _DECLARED_SOURCE_SINK.set(declared)
    try:
        yield declared
    finally:
        _DECLARED_SOURCE_SINK.reset(token)


@dataclass(frozen=True)
class FrameJoinResult:
    """Skip count and reasons for the last compute. Not a log line."""

    skipped: tuple[InstrumentSkip, ...]

    @property
    def skip_count(self) -> int:
        return len(self.skipped)


@dataclass(frozen=True)
class CombinedAlphaFamily:
    """Reduce N accepted alphas' persisted scores into one feature per instrument.

    Parameters
    ----------
    alpha_ids:
        The accepted alpha-pool ids to combine. Must be non-empty.
    owner:
        Encoded owner segment for signal keys.
    worldview_id:
        The worldview the alphas belong to — part of the owned alpha identity.
    method:
        The per-instrument reduction (:class:`CombinationMethod`).
    backend:
        Storage backend the signal parquets are read through. ``None`` defers to
        the configured framework backend, matching every other pipeline reader.
    """

    alpha_ids: tuple[str, ...]
    owner: OwnerSegment
    worldview_id: str
    method: CombinationMethod
    backend: "StorageBackend | None" = None
    scoring: AlphaScoring = AlphaScoring.STORED
    # alpha_id -> (instruments left out, bar) at its last partial-row WARNING.
    _partial_warned: dict[str, tuple[int, datetime]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    # alpha_id -> first bar it left a partially-scored instrument out.
    _first_omitted_at: dict[str, datetime] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    # The last compute's bar -> (instruments scored, alpha_id -> instruments it left
    # out, whether every omission is leading warmup); read by require_scored for that
    # same bar.
    _last_coverage: dict[datetime, tuple[int, dict[str, int], bool]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    # Requested ids whose signal frame did not join on the last compute (SO-13).
    _last_unjoined: list[str] = field(default_factory=list, init=False, repr=False, compare=False)
    _last_skipped: list[InstrumentSkip] = field(
        default_factory=list, init=False, repr=False, compare=False
    )
    # Distinct (instrument, reason) skips this run, in first-seen order; the report
    # writer stamps these. A set-like dict, so memory is bounded by instruments x
    # reasons, never by bars.
    _recorded_skips: dict[InstrumentSkip, None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    # Decision bars held for leading warmup vs bars past it; the engine fails a run
    # that ends with holds and no built bar (BookNeverFormedError).
    warmup_ledger: WarmupHoldLedger = field(init=False, repr=False, compare=False)
    # alpha_id -> (instrument, first score bar) of the earliest still-ahead first
    # score among the omissions of the last compute.
    _last_leading: dict[str, tuple[str, pd.Timestamp]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _source: AlphaScoreSource = field(init=False, repr=False, compare=False)

    FEATURE_NAME: ClassVar[str] = "combined_score"

    def __post_init__(self) -> None:
        if not self.alpha_ids:
            raise CandidateContractViolationError(
                "CombinedAlphaFamily requires at least one alpha_id"
            )
        if not self.worldview_id.strip():
            raise CandidateContractViolationError("CombinedAlphaFamily requires a worldview_id")
        object.__setattr__(
            self, "warmup_ledger", WarmupHoldLedger(f"alpha blend {self.worldview_id}")
        )
        if self.scoring is AlphaScoring.INLINE:
            object.__setattr__(self, "_source", InlineScores(alpha_ids=self.alpha_ids))
            source_sink = _DECLARED_SOURCE_SINK.get()
            if source_sink is not None:
                source_sink.extend(
                    DeclaredAlphaSource(self.owner, self.worldview_id, alpha_id)
                    for alpha_id in self.alpha_ids
                )
        elif self.scoring is AlphaScoring.STORED:
            object.__setattr__(
                self,
                "_source",
                StoredScores(
                    alpha_ids=self.alpha_ids,
                    owner=self.owner,
                    worldview_id=self.worldview_id,
                    backend=self.backend,
                ),
            )
            key_sink = _DECLARED_KEY_SINK.get()
            if key_sink is not None:
                key_sink.extend(self.required_signal_keys())
        else:
            raise CandidateContractViolationError(f"unsupported alpha scoring: {self.scoring!r}")

    def warmup_ledgers(self) -> tuple[WarmupHoldLedger, ...]:
        """The alpha-blend ledger the engine checks when the backtest window ends."""
        return (self.warmup_ledger,)

    @property
    def join_result(self) -> FrameJoinResult:
        """Skips from the last :meth:`compute`, with a count and a reason each."""
        return FrameJoinResult(skipped=tuple(self._last_skipped))

    def recorded_inline_alpha_timings(self) -> tuple[InlineAlphaTiming, ...]:
        """Per-alpha compute time this run (empty for stored scoring)."""
        return self._source.recorded_timings()

    def required_lookback_bars(self) -> int:
        """History bars the blended alphas need (0 for stored scoring)."""
        return self._source.required_lookback_bars()

    def recorded_signal_frame_skips(self) -> tuple[InstrumentSkip, ...]:
        """Every distinct instrument skip this run. Not cleared each bar."""
        return tuple(self._recorded_skips)

    def compute(self, ctx: DataContext) -> dict[str, dict[str, float]]:
        """Return ``{instrument_id: {"combined_score": score}}`` for the active universe.

        An instrument is scored ONLY when every alpha in ``alpha_ids`` has a
        finite score for it in its row visible at ``ctx.timestamp`` (see the module
        docstring); otherwise it is OMITTED — never zero-filled, and never blended
        from the subset of alphas that happen to be present, which would silently
        run an N-alpha strategy on fewer alphas. The first bar an alpha leaves a
        partially-scored instrument out is logged, and again whenever it leaves more
        out (at most every ``PARTIAL_ROW_REWARN_MIN_BARS`` bars). Alphas whose scores
        start on different dates therefore leave the panel empty until the
        latest-starting one has a visible row; :meth:`require_scored` turns a panel
        too small for the book into an :class:`AlphaCoverageError` naming them.

        Raises:
            StaleAlphaSignalError: An alpha's newest stored score is more than
                ``ALPHA_SIGNAL_MAX_STALENESS_PERIODS`` signal periods behind the
                newest row key visible at ``ctx.timestamp``.
        """
        bar_scores = self._source.scores_at(ctx)
        omitted = np.zeros(len(self.alpha_ids), dtype=int)
        leading_only = True
        leading: dict[str, tuple[str, pd.Timestamp]] = {}
        panel: dict[str, dict[str, float]] = {}
        unjoined: list[str] = []
        skipped: list[InstrumentSkip] = []
        for instrument_id in ctx.universe.active():
            if instrument_id in bar_scores.skipped:
                # SO-13: one missing or ambiguous frame is skipped and counted.
                # The run fails only when nothing usable remains (see require_scored).
                unjoined.append(instrument_id)
                skipped.append(bar_scores.skipped[instrument_id])
                continue
            values = bar_scores.values[instrument_id]
            missing = ~np.isfinite(values)
            if missing.any():
                # Only a PARTIAL row is a dropped blend (counted, warned about); an
                # instrument no alpha scores yet is merely not blendable. Either way,
                # an alpha whose first score for the instrument is still ahead of the
                # cut is leading warmup.
                partial = not missing.all()
                if partial:
                    omitted += missing
                for alpha_id, is_missing in zip(self.alpha_ids, missing.tolist(), strict=False):
                    if not is_missing:
                        continue
                    first = self._source.first_score_ahead(alpha_id, instrument_id, ctx)
                    if first is not None:
                        if alpha_id not in leading or first < leading[alpha_id][1]:
                            leading[alpha_id] = (instrument_id, first)
                    elif partial:
                        # Interior hole, or an alpha that never scores it: a defect.
                        leading_only = False
                continue
            panel[instrument_id] = {self.FEATURE_NAME: self._reduce(values)}
        omitted_by_alpha = {
            alpha_id: count
            for alpha_id, count in zip(self.alpha_ids, omitted.tolist(), strict=False)
            if count > 0
        }
        self._last_leading.clear()
        self._last_leading.update(leading)
        self._last_coverage.clear()
        self._last_coverage[ctx.timestamp] = (len(panel), omitted_by_alpha, leading_only)
        if unjoined and unjoined != self._last_unjoined:
            logger.warning(
                "combined_alpha.instrument_frame_skipped",
                extra={
                    "worldview_id": self.worldview_id,
                    "skipped": len(unjoined),
                    "instruments": unjoined,
                    "reasons": [str(item.reason) for item in skipped],
                    "frame_keys": list(self._source.frame_keys()),
                    "timestamp": ctx.timestamp.isoformat(),
                },
            )
        self._last_unjoined.clear()
        self._last_unjoined.extend(unjoined)
        self._recorded_skips.update(dict.fromkeys(skipped))
        self._last_skipped.clear()
        self._last_skipped.extend(skipped)
        self._warn_partial_rows(ctx, omitted_by_alpha)
        return panel

    def require_scored(self, ctx: DataContext, required: int) -> CoverageVerdict:
        """Return AWAITING_WARMUP when the panel is short ONLY because blended alphas have not
        started scoring yet (the caller must hold flat this bar); raise
        :class:`AlphaCoverageError` when partial rows left it short for any other
        reason (interior hole, an alpha that never scores an instrument).

        Must follow ``compute(ctx)`` for the same bar. A panel short of
        ``required`` that still scored something, with NO partial rows, is left
        to the constructor. A panel that scored nothing because no frame joined
        is an instrument-coverage gap and is refused here. A frame that joined
        but is missing scores (an interior hole, an all-NaN column) is a partial
        row and raises AlphaCoverageError below, as before. Returns READY when
        the panel is sufficient.
        """
        scored, omitted_by_alpha, leading_only = self._last_coverage[ctx.timestamp]
        if scored >= required:
            self.warmup_ledger.record_built()
            return CoverageVerdict.READY
        requested = tuple(ctx.universe.active())
        nothing_joined = bool(requested) and set(self._last_unjoined) == set(requested)
        if scored == 0 and not self._last_leading and nothing_joined and not omitted_by_alpha:
            raise InstrumentCoverageGapError(
                worldview_id=self.worldview_id,
                timestamp=ctx.timestamp,
                requested=requested,
                unjoined=tuple(self._last_unjoined),
                frame_keys=self._source.frame_keys(),
            )
        if not omitted_by_alpha and not self._last_leading:
            return CoverageVerdict.READY
        if leading_only:
            self.warmup_ledger.record_hold(
                ctx.timestamp,
                {
                    alpha_id: f"{instrument} first scored at {first.isoformat()}"
                    for alpha_id, (instrument, first) in self._last_leading.items()
                },
            )
            logger.info(
                "combined_alpha.awaiting_warmup",
                extra={
                    "worldview_id": self.worldview_id,
                    "timestamp": ctx.timestamp.isoformat(),
                    "required": required,
                    "scored": scored,
                    "omitted_by_alpha": omitted_by_alpha,
                },
            )
            return CoverageVerdict.AWAITING_WARMUP
        raise AlphaCoverageError(
            worldview_id=self.worldview_id,
            timestamp=ctx.timestamp,
            required=required,
            scored=scored,
            omissions={
                alpha_id: AlphaOmission(count, self._first_omitted_at[alpha_id])
                for alpha_id, count in omitted_by_alpha.items()
            },
        )

    def _warn_partial_rows(self, ctx: DataContext, omitted_by_alpha: dict[str, int]) -> None:
        """Warn when an alpha first leaves instruments out, and again when it leaves
        more out, at most every ``PARTIAL_ROW_REWARN_MIN_BARS`` context bars."""
        spacing = FREQUENCY_DELTAS[ctx.bar_grid.bar_frequency] * PARTIAL_ROW_REWARN_MIN_BARS
        for alpha_id, count in omitted_by_alpha.items():
            self._first_omitted_at.setdefault(alpha_id, ctx.timestamp)
            if alpha_id in self._partial_warned:
                warned_count, warned_at = self._partial_warned[alpha_id]
                if count <= warned_count or ctx.timestamp - warned_at < spacing:
                    continue
            self._partial_warned[alpha_id] = (count, ctx.timestamp)
            first_omitted_at = self._first_omitted_at[alpha_id].isoformat()
            logger.warning(
                "combined_alpha.partial_row_omitted worldview=%s alpha=%s at=%s "
                "instruments=%d first_omitted_at=%s: this alpha has no score where the "
                "other blended alphas do, so those instruments are left out of the blend "
                "rather than scored on a subset of its alphas.",
                self.worldview_id,
                alpha_id,
                ctx.timestamp.isoformat(),
                count,
                first_omitted_at,
                extra={
                    "worldview_id": self.worldview_id,
                    "alpha_id": alpha_id,
                    "timestamp": ctx.timestamp.isoformat(),
                    "omitted_instruments": count,
                    "first_omitted_at": first_omitted_at,
                },
            )

    def required_signal_keys(self) -> tuple[str, ...]:
        """The signal artifact keys this family reads — the parent staging input.

        Pure string computation off ``worldview_id`` + ``alpha_id`` (no DAO round
        trip, no dynamic import of the alpha's own code), so the trusted parent
        can pre-stage exactly these keys into the sandbox child's scratch. Both
        halves of each pair: the parquet holds the scores (required), the
        ``.meta.json`` the recorded ``bar_frequency`` and ``row_key`` the
        point-in-time cut and the staleness guard read (optional: a promoted alpha
        may have none, and is then read as a legacy artifact).
        """
        return tuple(
            signal_artifact_key(
                owner=self.owner,
                worldview_id=self.worldview_id,
                alpha_id=alpha_id,
                suffix=suffix,
            )
            for alpha_id in self.alpha_ids
            for suffix in (SIGNAL_PARQUET_SUFFIX, SIGNAL_META_SUFFIX)
        )

    def _reduce(self, values: np.ndarray) -> float:
        """Reduce one instrument's alpha values (one finite value per alpha) to a score."""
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

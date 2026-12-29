"""Lightweight alpha IC runner — test predictive power without a full backtester."""

from __future__ import annotations

import inspect
import logging
import time
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from typing import (
    TYPE_CHECKING,
    Dict,
    Final,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    cast,
)

import numpy as np
import pandas as pd

from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Bar, Frequency
from rivus.core.market_data.bars.provider import (
    HistoricalBarProvider,
    NoBarsAvailableError,
    VendorSymbolFormatRejectedError,
)
from rivus.core.market_data.baskets.client import BasketClient
from rivus.core.market_data.catalog.index_membership import MembershipSchedule
from rivus.core.market_data.closure.constant import SKIP_FRACTION_LIMIT
from rivus.core.market_data.closure.invalid_vendor_bars import check_invalid_vendor_bars_cap
from rivus.core.market_data.closure.types import SkipCause
from rivus.core.market_data.closure.universe_skip import display_id
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.errors.unclassifiable_instrument_error import (
    UnclassifiableInstrumentError,
)
from rivus.core.market_data.fields.constant import BAR_EVAL_CARRY_MAX_GAP_BARS
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.alpha.columnar_bar_loader import (
    ColumnarInstrumentBars,
    TimestampDatetimeCache,
    bars_to_columnar,
    load_historical_bars_columnar,
)
from rivus.core.research.features.alpha.errors import AlphaIcReferenceBarsError
from rivus.core.research.features.alpha.eval_progress import (
    EvalProgressWriter,
    require_bar_load_within_budget,
    require_replay_pace,
)
from rivus.core.research.features.alpha.family import (
    AlphaFamily,
    DeclaresFeatureDefinitions,
    family_label,
)
from rivus.core.research.features.alpha.freshness import (
    contiguous_forward_mask,
    contiguous_suffix,
    fresh_trail,
    offgrid_timestamp_count,
    sealed_trail,
)
from rivus.core.research.features.alpha.ic_loaded_bars import AlphaIcLoadedBars
from rivus.core.research.features.alpha.ic_replay_outcome import AlphaIcReplayOutcome
from rivus.core.research.features.alpha.ic_run_request import AlphaIcRunRequest
from rivus.core.research.features.alpha.ic_runner_setup import AlphaIcRunnerSetup
from rivus.core.research.features.alpha.lookback import (
    MAX_PANEL_BARS,
    MIN_INSTRUMENTS,
    MIN_TIMESERIES_OBSERVATIONS,
    MIN_TIMESTAMPS,
    SINGLE_INSTRUMENT_UNIVERSE,
    SUPPORTED_IC_RUNNER_FREQUENCIES,
    AlphaPanelTooLargeError,
    LookbackSource,
    ResolvedLookback,
    fetch_window_bars,
    get_bars_frequencies_from_source,
    get_bars_lookback_depths_from_source,
    resolve_lookback,
)
from rivus.core.research.features.alpha.replay_panel import (
    AlphaReplayPanel,
    ColumnarReplaySpec,
)
from rivus.core.research.features.alpha.types import MetricGeneration
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.research.features.bar.validation import BarValidationError
from rivus.core.research.features.batch_alpha_family import (
    BatchAlphaFamily,
    BatchPanelScores,
    PanelBatchAlphaFamily,
)
from rivus.core.research.features.frequency_kwarg_context import LegacyFrequencyKwargContext
from rivus.core.research.features.price_level import price_level_fields
from rivus.core.research.features.score_usability import ScoreUsability, measure_score_usability
from rivus.core.research.features.types import IcEvidenceStatus, PanelCounts

if TYPE_CHECKING:
    from rivus.core.market_data.baskets.client import BasketClient


class AlphaIcGridMisalignmentError(RuntimeError):
    """Every IC evaluation timestamp has too few instruments.

    A data-integrity failure (disjoint panel, usually mixed bar-stamp conventions), which
    an uninformative alpha cannot produce. Also raised when two bars of one instrument map
    to one session: never double counted.
    """


@dataclass(frozen=True)
class AlphaIcHorizonSummary:
    """Every horizon's curve; the declared gate horizon is read out of these, never chosen."""

    raw_ic_by_horizon: Dict[int, Optional[float]]
    raw_ir_by_horizon: Dict[int, Optional[float]]
    raw_ic_std_by_horizon: Dict[int, Optional[float]]
    n_obs_by_horizon: Dict[int, Optional[int]]
    flipped_ic_by_horizon: Dict[int, Optional[float]]
    flipped_ir_by_horizon: Dict[int, Optional[float]]


class AlphaIcNoScoresError(RuntimeError):
    """A sufficient data panel yields no scores (``compute()`` returns ``{}`` everywhere).

    Lookback starvation or an unpopulated frequency look identical, so the type names
    neither; the message names the defect from the family's source.
    """


@dataclass(frozen=True)
class AlphaIcRunFacts:
    """The null result template, the skip fields and the score-universe panel diagnostics."""

    null_result: Mapping[str, object]
    skip_fields: Mapping[str, object]
    n_bars_per_instrument: Mapping[str, int]
    score_instrument_ids: Tuple[str, ...]
    panel_density: Optional[float]
    n_evaluation_timestamps: int
    min_instruments_per_timestamp: int
    selected_transform: str
    ran_on_sufficient_data: bool
    n_offgrid_timestamps: Optional[int] = None


# SO-13 row 11. Only data absence for ONE instrument is skippable (the closure stage's typed set,
# minus ``BarEnsureFailedError``: the ensure step runs in the trusted parent only, never behind
# ``get_bars`` here, and importing it would break test_bar_single_writer): a vendor outage, a
# store/auth error or a programming error is not about one instrument and stays loud.
#
# ``BarValidationError`` rides here for the lazy path: this reader can be the one that triggers a
# live backfill (``HistoricalBarProvider.get_bars`` -> ``_try_backfill``) when the eval's scratch
# cache is short a series, and a vendor batch that breaks an OHLC invariant is refused there before
# it is written. That refusal is about ONE instrument's vendor bytes, never repaired (no fill, no
# clamp, no second vendor), so the instrument is skipped for this evaluation — and its own share cap
# (``rivus.core.market_data.closure.invalid_vendor_bars``) still fails an eval where the vendor
# served malformed rows for too much of the universe.
_SKIPPABLE_INSTRUMENT_LOAD_FAILURES: Final = (
    NoBarsAvailableError,
    UnclassifiableInstrumentError,
    VendorSymbolFormatRejectedError,
    BarValidationError,
)
# SO-13 N4: what ``_snap_to_session_grid`` raises for ONE instrument's bars. ``ValueError`` covers
# exactly: the naive-stamp refusal in ``BarGrid.nominal_stamp`` and the calendar-lookup errors on an
# out-of-range stamp (exchange_calendars ``DateOutOfBounds`` is a ``ValueError``). That call is pure
# and store-free, so no auth/tenant/DSN error can be a ``ValueError`` here; OSError and
# TypeError/AttributeError stay loud. Coverage is judged downstream: a skipped instrument has no
# signal column, so ``_coverage_metrics`` lowers ``instrument_coverage`` and the existing
# MIN_INSTRUMENT_COVERAGE gate rejects a starved eval.
_SKIPPABLE_INSTRUMENT_GRID_FAILURES: Final = (AlphaIcGridMisalignmentError, ValueError)
# A family's ``compute`` that fails on ONE timestamp's data (a NaN window, a zero divide, a missing
# key). TypeError/AttributeError/NameError are the alpha's own bugs and keep failing the run.
_SKIPPABLE_COMPUTE_FAILURES: Final = (ValueError, ArithmeticError, LookupError)


def _compute_failure_label(exc: BaseException) -> str:
    """Fixed label for a skipped compute failure: the family is agent-authored, so its own
    exception class name (attacker-chosen, unbounded) never reaches the result or the log."""
    for kind in _SKIPPABLE_COMPUTE_FAILURES:
        if isinstance(exc, kind):
            return kind.__name__
    return "Exception"


# Bound on the instrument ids named in the result; the count is always exact.
_SKIPPED_INSTRUMENTS_LISTED_MAX: Final = 50

logger = logging.getLogger(__name__)

_STAGE_LOG_EVERY_INSTRUMENTS: Final = 50
_STAGE_LOG_EVERY_TIMESTAMPS: Final = 5_000

SignalTransform = Literal["auto", "identity", "negate"]
SIGNAL_TRANSFORM_AUTO: Final[SignalTransform] = "auto"
SIGNAL_TRANSFORM_IDENTITY: Final[SignalTransform] = "identity"
SIGNAL_TRANSFORM_NEGATE: Final[SignalTransform] = "negate"


def _infer_target_feature(scores: Dict[str, Dict[str, float]]) -> Optional[str]:
    """Return the first feature key from the first non-empty per-instrument dict."""
    for feats in scores.values():
        if feats:
            return next(iter(feats))
    return None


def _no_scores_message(
    *,
    family: AlphaFamily,
    lookback: ResolvedLookback,
    replay_frequency: str,
    panel: PanelCounts,
) -> Optional[str]:
    """The concrete declaration defect, or ``None`` when it cannot be established.

    ``None`` keeps the null result: a sparse or event-gated family can legitimately score
    nothing, and a wrong attribution would send repairs after a correct declaration.
    """
    label = family_label(family)
    bar_counts = sorted(panel.n_bars_per_instrument.values())
    try:
        source = inspect.getsource(type(family))
    except (OSError, TypeError):
        # getsource reads the filesystem via linecache and raises for a type
        # with no retrievable source. Narrow and non-fatal: with no source there
        # is simply no defect to name, and this function returns None.
        source = ""
    requested = get_bars_lookback_depths_from_source(source)
    over_requested = [d for d in requested.folded if d > lookback.bars]
    requested_frequencies = sorted(set(get_bars_frequencies_from_source(source)))
    wrong_frequencies = [f for f in requested_frequencies if f != replay_frequency]

    # Frequency is checked FIRST because it masks the lookback question
    # entirely: a get_bars whose frequency key the runner never populated is
    # served [] regardless of how deep it asked, so blaming the depth would
    # send the reader to fix a number that is already correct.
    # Keep the remedy sentences below in sync with the parser in
    # rivus/application/research/alpha/eval/declaration_defect.py, which reads "Pass frequency='X'
    # to
    # context.get_bars" and "Set lookback_bars=N on the AlphaDefinition" back out.
    if wrong_frequencies:
        diagnosis = (
            f"compute() asks context.get_bars for frequency {wrong_frequencies!r} but "
            f"this evaluation replays {replay_frequency!r} bars. SimpleBarContext "
            f"resolves the frequency with a dict lookup that returns an empty list "
            f"for a key the runner never populated, so compute() was served no bars "
            f"at all -- the declared lookback_bars={lookback.bars} is not the "
            f"problem here."
        )
        remedy = (
            f"Pass frequency={replay_frequency!r} to context.get_bars, or take the "
            f"frequency from the evaluation context rather than hardcoding it."
        )
    elif over_requested:
        diagnosis = (
            f"compute() asks context.get_bars for {max(over_requested)} bars but "
            f"feature_definitions declares lookback_bars={lookback.bars}. "
            f"Those two numbers must be equal."
        )
        remedy = (
            f"Set lookback_bars={max(over_requested)} on the AlphaDefinition, or lower "
            f"the get_bars lookback to {lookback.bars} -- bind the depth to one "
            f"name (window = N; lookback = window + 1) and pass that same name to "
            f"both AlphaDefinition(...) and get_bars(..., lookback=lookback)."
        )
    else:
        # No concrete defect established. Say nothing rather than guess.
        return None

    # Only worth saying when the depth was NOT declared: it means the family
    # shipped no feature_definitions at all and is being replayed at the
    # undeclared fallback, which is a different bug from a wrong integer.
    provenance = (
        ""
        if lookback.source is LookbackSource.DECLARED
        else (
            f" Note the family declares no lookback_bars at all -- {lookback.bars} is "
            f"the undeclared fallback, not this family's own number."
        )
    )
    return (
        f"alpha family {label!r} scored nothing: compute() returned no values "
        f"at any of {panel.n_evaluation_timestamps} evaluation timestamp(s) across "
        f"{panel.n_instruments} instrument(s), even though every instrument carried at "
        f"least {lookback.bars + MIN_TIMESTAMPS} bars "
        f"(lookback {lookback.bars} + {MIN_TIMESTAMPS} minimum evaluation bars; "
        f"actual per-instrument bar counts ranged {bar_counts[0]}..{bar_counts[-1]}). "
        f"The bar data was sufficient, so the alpha declaration is at fault: "
        f"{diagnosis}{provenance} {remedy}"
    )


def _cross_sectional_ic(
    signal_df: pd.DataFrame,
    fwd_ret_df: pd.DataFrame,
) -> Tuple[Optional[np.ndarray], int]:
    """Compute per-timestamp cross-sectional Spearman IC."""
    # Align columns and index
    common_cols = signal_df.columns.intersection(fwd_ret_df.columns)
    common_idx = signal_df.index.intersection(fwd_ret_df.index)
    if len(common_cols) == 0 or len(common_idx) == 0:
        return None, 0

    sig = signal_df.loc[common_idx, common_cols]
    fwd = fwd_ret_df.loc[common_idx, common_cols]

    # Cross-sectional rank then correlate. Ranks are taken over the WHOLE row
    # before masking (an instrument with a score but no forward return still
    # occupies a rank), then the invalid entries are dropped from the
    # correlation — the exact order the per-timestamp loop this replaces used.
    sig_rank = sig.rank(axis=1, method="average")
    fwd_rank = fwd.rank(axis=1, method="average")

    # Mask rows where fewer than MIN_INSTRUMENTS instruments have valid data in both
    valid_mask = sig.notna() & fwd.notna()
    enough = valid_mask.sum(axis=1) >= MIN_INSTRUMENTS
    if not bool(enough.any()):
        return None, 0

    # Per-row (timestamp) Pearson correlation of the ranks = Spearman IC, computed
    # for every timestamp at once: row-wise demean of the masked ranks,
    # then sum(x*y) / sqrt(sum(x^2) * sum(y^2)). NaN entries are skipped by every
    # pandas reduction here, so each row's statistics are taken over exactly the
    # instruments the loop's per-row mask selected.
    sig_dm = sig_rank.where(valid_mask)
    sig_dm = sig_dm.sub(sig_dm.mean(axis=1), axis=0)
    fwd_dm = fwd_rank.where(valid_mask)
    fwd_dm = fwd_dm.sub(fwd_dm.mean(axis=1), axis=0)
    numer = (sig_dm * fwd_dm).sum(axis=1)
    denom = np.sqrt((sig_dm**2).sum(axis=1) * (fwd_dm**2).sum(axis=1))

    # A degenerate row (every rank identical in either panel) carried no IC in the
    # loop either — it was skipped, not recorded as zero.
    keep = enough & (denom >= 1e-10)
    if not bool(keep.any()):
        return None, 0

    ic_values = (numer[keep] / denom[keep]).to_numpy(dtype=np.float64)
    return ic_values, int(ic_values.size)


def _time_series_ic(
    signal_df: pd.DataFrame,
    fwd_ret_df: pd.DataFrame,
) -> Tuple[Optional[float], int]:
    """Time-series Spearman IC of a single-instrument panel.

    The mining path here ranks (SPEARMAN) while ``alpha_evaluator._evaluate_timeseries`` is
    PEARSON on raw values, so the same alpha reports different IC on the backtest path
    (deliberate, not parity). Shared: the routing, the ``n_obs >= 2`` gate, ``IR = 0.0`` for one
    IC value per horizon.

    Returns ``(None, 0)`` with fewer than ``MIN_TIMESERIES_OBSERVATIONS`` paired non-NaN
    observations, or when either ranked series is constant.
    """
    column = signal_df.columns[0]
    if column not in fwd_ret_df.columns:
        return None, 0
    common_idx = signal_df.index.intersection(fwd_ret_df.index)
    if len(common_idx) == 0:
        return None, 0

    sig = signal_df.loc[common_idx, column]
    fwd = fwd_ret_df.loc[common_idx, column]
    paired = sig.notna() & fwd.notna()
    n_obs = int(paired.sum())
    if n_obs < MIN_TIMESERIES_OBSERVATIONS:
        return None, 0

    sig_rank = sig[paired].rank(method="average").to_numpy(dtype=np.float64)
    fwd_rank = fwd[paired].rank(method="average").to_numpy(dtype=np.float64)
    sig_dm = sig_rank - sig_rank.mean()
    fwd_dm = fwd_rank - fwd_rank.mean()
    denom = np.sqrt((sig_dm**2).sum() * (fwd_dm**2).sum())
    if denom < 1e-10:
        return None, 0
    return float((sig_dm * fwd_dm).sum() / denom), n_obs


def _forward_returns(
    close_df: pd.DataFrame,
    hz: int,
    grid: BarGrid,
    horizon_bars_list: Sequence[int],
    target_by_horizon: Optional[Mapping[int, pd.DataFrame]],
) -> tuple[pd.DataFrame, bool]:
    """Forward-return panel at ``hz`` as the IC sees it, plus whether the grid mask dropped any."""
    if target_by_horizon is not None:
        # Component 8 (SP500-alpha): an externally-supplied target series
        # (e.g. TargetStore-persisted residualized returns) replaces the
        # raw close-to-close forward return. The target must cover every
        # requested horizon -- fail loud rather than silently mixing raw
        # and target-derived rows. Validity is still adjudicated by the
        # same grid mask below, so a
        # target-injected run hangs off the same expected-bar grid as the
        # raw path (Component 7 sequencing).
        if hz not in target_by_horizon:
            raise ValueError(
                f"target_by_horizon must cover every horizon in "
                f"{list(horizon_bars_list)}; missing {hz}"
            )
        target = target_by_horizon[hz]
        fwd_ret = target.reindex(index=close_df.index, columns=close_df.columns)
    else:
        fwd_ret = close_df.shift(-hz) / close_df - 1.0
    # A forward-return observation is valid only
    # when it is exactly hz positions apart on grid's expected-bar grid,
    # not merely hz rows of the union index. Rows failing this are
    # dropped before the IC.
    mask = contiguous_forward_mask(close_df.index, hz, grid)
    fwd_ret = grid.members_only(fwd_ret)
    had_real_value = fwd_ret.notna().any(axis=1).to_numpy()
    gap_dropped = bool(np.any((~mask) & had_real_value))
    fwd_ret = fwd_ret.copy()
    fwd_ret.iloc[~mask, :] = np.nan
    return fwd_ret, gap_dropped


def summarize_ic_array(
    ic_arr: Optional[np.ndarray], n_obs: int
) -> tuple[Optional[float], Optional[float], Optional[float], Optional[int]]:
    """``(mean IC, IR, IC std, observations)`` of one horizon's per-timestamp IC array.

    All ``None`` when there was no IC array. A single IC observation has no sample std (ddof=1),
    and a degenerate all-identical series has a true std of 0 no significance floor can divide
    by: both report ``None``, never a 0.0 that is not a measurement.
    """
    if ic_arr is None:
        return None, None, None, None
    mean_ic = float(np.mean(ic_arr))
    std_ic = float(np.std(ic_arr, ddof=1)) if len(ic_arr) > 1 else 0.0
    ir = mean_ic / std_ic if std_ic > 1e-10 else 0.0
    return mean_ic, ir, (std_ic if std_ic > 1e-10 else None), int(n_obs)


def _compute_ic_summary(
    signal_df: pd.DataFrame,
    close_df: pd.DataFrame,
    horizon_bars_list: Sequence[int],
    grid: BarGrid,
    target_by_horizon: Optional[Mapping[int, pd.DataFrame]] = None,
) -> tuple[
    dict[int, Optional[float]],
    dict[int, Optional[float]],
    dict[int, Optional[float]],
    dict[int, Optional[int]],
    bool,
]:
    """Per-horizon IC/IR/IC-std/observation curves for one panel, selecting NONE: the gate
    horizon is the worldview's declared one, never an argmax.
    """
    ic_by_horizon: Dict[int, Optional[float]] = {}
    ir_by_horizon: Dict[int, Optional[float]] = {}
    # Realised cross-sectional IC std, recorded first-class rather than left to
    # be back-derived as ``ic / ir`` by a downstream reader: that identity is
    # undefined exactly when ``ir == 0``, which happens whenever ``mean_ic`` is
    # 0 on a perfectly well-defined non-zero std, and on the single-instrument
    # path where ``ir`` is a 0.0 convention rather than a measurement.
    ic_std_by_horizon: Dict[int, Optional[float]] = {}
    n_obs_by_horizon: Dict[int, Optional[int]] = {}
    forward_return_gap_dropped = False

    for hz in horizon_bars_list:
        fwd_ret, gap_dropped = _forward_returns(
            close_df, hz, grid, horizon_bars_list, target_by_horizon
        )
        forward_return_gap_dropped = forward_return_gap_dropped or gap_dropped
        if len(signal_df.columns) == SINGLE_INSTRUMENT_UNIVERSE:
            # One instrument: no cross-section exists, so the IC is the
            # time-series SPEARMAN correlation instead. Exactly one IC value per
            # horizon, hence IR = 0.0 (no dispersion to divide by) and n_obs =
            # the paired observation count. The IR=0.0 and n_obs>=2 conventions
            # match ``alpha_evaluator._evaluate_timeseries``; the correlation
            # statistic does NOT (that one is raw-value Pearson) — see
            # _time_series_ic's docstring.
            ts_ic, ts_n_obs = _time_series_ic(signal_df, fwd_ret)
            ic_by_horizon[hz] = ts_ic
            ir_by_horizon[hz] = None if ts_ic is None else 0.0
            # No cross-section exists, so there is no cross-sectional dispersion
            # to report — None, never the 0.0 the IR convention uses.
            ic_std_by_horizon[hz] = None
            n_obs_by_horizon[hz] = None if ts_ic is None else ts_n_obs
            continue
        ic_arr, n_obs = _cross_sectional_ic(signal_df, fwd_ret)
        (
            ic_by_horizon[hz],
            ir_by_horizon[hz],
            ic_std_by_horizon[hz],
            n_obs_by_horizon[hz],
        ) = summarize_ic_array(ic_arr, n_obs)

    return (
        ic_by_horizon,
        ir_by_horizon,
        ic_std_by_horizon,
        n_obs_by_horizon,
        forward_return_gap_dropped,
    )


def _selected_signal_transform(requested_transform: SignalTransform) -> str:
    """Return the explicit score orientation ``requested_transform`` names."""
    if requested_transform == SIGNAL_TRANSFORM_IDENTITY:
        return SIGNAL_TRANSFORM_IDENTITY
    if requested_transform == SIGNAL_TRANSFORM_NEGATE:
        return SIGNAL_TRANSFORM_NEGATE
    if requested_transform == SIGNAL_TRANSFORM_AUTO:
        raise ValueError(
            f"signal_transform={SIGNAL_TRANSFORM_AUTO!r} is no longer resolvable: "
            f"picking the better-scoring sign is a post-hoc selection over the evaluation "
            f"sample. Declare {SIGNAL_TRANSFORM_IDENTITY!r} or {SIGNAL_TRANSFORM_NEGATE!r}."
        )
    raise ValueError(
        f"signal_transform must be one of: {SIGNAL_TRANSFORM_IDENTITY}, {SIGNAL_TRANSFORM_NEGATE}"
    )


def _snap_to_session_grid(
    instrument_id: str,
    bars: List[Bar],
    grid: BarGrid,
    day_cache: Dict[date, Optional[datetime]],
) -> List[Bar]:
    """Move calendar-bound daily bars onto the grid's nominal session stamps.

    A daily equity bar may be stamped at its close (21:00 UTC) rather than UTC midnight, and
    instruments can disagree, which splits one session into two half-empty rows and ends in
    ``no_gate_horizon_ic``. Done once, before the window slice.

    Precondition: the stamp's UTC date is the session date. True for XNYS and XSHG closes, FALSE
    for local-midnight stamps east of UTC (no in-repo adapter does that). Two bars of one
    instrument in one session raise. ``day_cache`` memoises the lookup per date.
    """
    snapped: Dict[datetime, Bar] = {}
    for bar in bars:
        # BarGrid is the sole authority for a panel timestamp; it also
        # refuses a naive stamp instead of silently localising it.
        nominal = grid.nominal_stamp(bar.timestamp, day_cache)
        existing = snapped.get(nominal)
        if existing is not None:
            raise AlphaIcGridMisalignmentError(
                f"{instrument_id}: two daily bars map to the session "
                f"{nominal.date()} ({existing.timestamp.isoformat()} and "
                f"{bar.timestamp.isoformat()}); the IC panel is one row per session, so "
                "one of them is a duplicate or the shard mixes conventions."
            )
        snapped[nominal] = bar if nominal == bar.timestamp else replace(bar, timestamp=nominal)
    return [snapped[key] for key in sorted(snapped)]


_SKIP_FIELD_KEYS: Final = (
    "skipped_instruments",
    "skipped_instrument_count",
    "invalid_vendor_instruments",
    "skipped_timestamps",
    "skipped_timestamp_causes",
)


def _require_declared_gate_horizon(horizon_bars_list: List[int], gate_horizon_bars: int) -> None:
    if not horizon_bars_list:
        raise ValueError("AlphaIcRunner.run: horizon_bars_list must be non-empty")
    if gate_horizon_bars not in horizon_bars_list:
        raise ValueError(
            f"AlphaIcRunner.run: gate_horizon_bars={gate_horizon_bars} is not in "
            f"horizon_bars_list={horizon_bars_list}; the declared horizon must be one "
            f"of the horizons actually measured"
        )


def _null_ic_result(
    horizon_bars_list: List[int], gate_horizon_bars: int, selected_transform: str
) -> Dict[str, object]:
    """The all-``None`` result every early return starts from."""
    return {
        "ic": None,
        "peak_ir": None,
        "ic_std": None,
        "ic_horizon": gate_horizon_bars,
        "metric_generation": MetricGeneration.WORLDVIEW_HORIZON.value,
        "ic_by_horizon": {h: None for h in horizon_bars_list},
        "ir_by_horizon": {h: None for h in horizon_bars_list},
        "ic_n_observations_by_horizon": {h: None for h in horizon_bars_list},
        "ic_n_observations": None,
        "raw_ic_by_horizon": {h: None for h in horizon_bars_list},
        "raw_ir_by_horizon": {h: None for h in horizon_bars_list},
        "raw_ic": None,
        "raw_ir": None,
        "raw_ic_horizon": gate_horizon_bars,
        "flipped_ic_by_horizon": {h: None for h in horizon_bars_list},
        "flipped_ir_by_horizon": {h: None for h in horizon_bars_list},
        "flipped_ic": None,
        "flipped_ir": None,
        "flipped_ic_horizon": gate_horizon_bars,
        "signal_transform": selected_transform,
        # Default for every null return; the abstention and gate-horizon
        # paths override it. Only the success path stamps VALID.
        "ic_evidence_status": IcEvidenceStatus.DATA_STARVED.value,
        # ScoreUsability.to_dict() on the no-gate-horizon-IC path only.
        "score_usability": None,
        "n_bars_per_instrument": {},
        "panel_density": None,
        "n_evaluation_timestamps": 0,
        "n_offgrid_timestamps": None,
        # SO-13 row 11: units skipped instead of failing the evaluation. Overwritten from
        # ``skip_fields`` on every return that follows the load/replay loops.
        "skipped_instruments": {},
        "skipped_instrument_count": 0,
        # The subset skipped for the closed ``invalid_vendor_bars`` cause (never repaired).
        "invalid_vendor_instruments": {},
        "skipped_timestamps": 0,
        "skipped_timestamp_causes": {},
    }


def _log_instrument_skipped(inst: str, exc: BaseException) -> None:
    logger.warning(
        "alpha_ic_runner_instrument_skipped",
        extra={"instrument": display_id(inst), "cause": stored_class_name(exc)},
    )


def _window_bars(
    raw_bars: List[Bar],
    start: datetime,
    end: datetime,
    effective_lookback: int,
    warmup_floor: Optional[datetime] = None,
) -> Tuple[List[Bar], List[Bar]]:
    """Cap at ``end``, keep the trailing ``effective_lookback`` bars (warmup before ``start``
    included, post-``end`` bars not) and the ``[start, end]`` evaluation subset of them.
    """
    capped = [
        b
        for b in raw_bars
        if b.timestamp <= end and (warmup_floor is None or b.timestamp >= warmup_floor)
    ]
    bars = capped[-effective_lookback:] if effective_lookback > 0 else capped
    return bars, [b for b in bars if b.timestamp >= start]


@dataclass
class _ColumnarLoadAcc:
    """Mutable per-run accumulator for ``AlphaIcRunner._load_bars_columnar``."""

    calendar_bound: bool
    session_day_cache: Dict[date, Optional[datetime]]
    dt_cache: TimestampDatetimeCache
    skipped_instruments: Dict[str, str]
    invalid_vendor_ids: List[str]
    first_load_error: Optional[BaseException] = None
    first_grid_skip_cause: Optional[str] = None

    def record_skip(
        self, inst: str, exc: BaseException, from_grid: bool, n_instruments: int
    ) -> None:
        cause = stored_class_name(exc)
        if from_grid:
            self.first_grid_skip_cause = self.first_grid_skip_cause or cause
        else:
            self.first_load_error = self.first_load_error or exc
        if BarValidationError in type(exc).__mro__:
            self.invalid_vendor_ids.append(inst)
            check_invalid_vendor_bars_cap(n_instruments, self.invalid_vendor_ids)
        self.skipped_instruments[inst] = cause


def _dt_to_utc_ns(dt: datetime) -> int:
    ts = pd.Timestamp(dt)
    ts_utc = ts.tz_convert("UTC") if ts.tzinfo is not None else ts.tz_localize("UTC")
    return int(ts_utc.as_unit("ns").value)


def _snap_columnar_to_session_grid(
    instrument_id: str,
    raw: ColumnarInstrumentBars,
    grid: BarGrid,
    day_cache: Dict[date, Optional[datetime]],
) -> ColumnarInstrumentBars:
    """Columnar counterpart of ``_snap_to_session_grid``."""
    n = raw.timestamps_ns.size
    if n == 0:
        return raw
    seen: Dict[datetime, datetime] = {}
    snapped_ns = np.empty(n, dtype=np.int64)
    for idx, ns_val in enumerate(raw.timestamps_ns):
        bar_ts = datetime.fromtimestamp(int(ns_val) / 1e9, tz=timezone.utc)
        nominal = grid.nominal_stamp(bar_ts, day_cache)
        existing = seen.get(nominal)
        if existing is not None:
            raise AlphaIcGridMisalignmentError(
                f"{instrument_id}: two daily bars map to the session "
                f"{nominal.date()} ({existing.isoformat()} and "
                f"{bar_ts.isoformat()}); the IC panel is one row per session, so "
                "one of them is a duplicate or the shard mixes conventions."
            )
        seen[nominal] = bar_ts
        snapped_ns[idx] = _dt_to_utc_ns(nominal)
    if n > 1 and not bool(np.all(snapped_ns[1:] > snapped_ns[:-1])):
        order = np.argsort(snapped_ns, kind="stable")
        return ColumnarInstrumentBars(timestamps_ns=snapped_ns[order], data=raw.data[:, order])
    return ColumnarInstrumentBars(timestamps_ns=snapped_ns, data=raw.data)


def _window_columnar_bars(
    raw: ColumnarInstrumentBars,
    start_ns: int,
    end_ns: int,
    effective_lookback: int,
    warmup_floor_ns: Optional[int],
) -> Tuple[ColumnarInstrumentBars, np.ndarray]:
    """Columnar counterpart of ``_window_bars``."""
    ts = raw.timestamps_ns
    mask = ts <= end_ns
    if warmup_floor_ns is not None:
        mask = mask & (ts >= warmup_floor_ns)
    capped_ts = ts[mask]
    capped_data = raw.data[:, mask]
    if effective_lookback > 0 and capped_ts.size > effective_lookback:
        capped_ts = capped_ts[-effective_lookback:]
        capped_data = capped_data[:, -effective_lookback:]
    eval_mask = capped_ts >= start_ns
    return ColumnarInstrumentBars(timestamps_ns=capped_ts, data=capped_data), eval_mask


def _evaluation_timestamps_columnar(
    score_bars: Mapping[str, ColumnarInstrumentBars], start_ns: int, end_ns: int
) -> Tuple[np.ndarray, List[datetime]]:
    """Sorted unique timestamps in ``[start_ns, end_ns]`` over columnar score instruments."""
    parts: List[np.ndarray] = []
    first: Optional[np.ndarray] = None
    all_identical = True
    for cb in score_bars.values():
        ts = cb.timestamps_ns
        in_range = ts[(ts >= start_ns) & (ts <= end_ns)]
        if first is None:
            first = in_range
        elif all_identical and not (
            in_range.shape == first.shape and np.array_equal(in_range, first)
        ):
            all_identical = False
        parts.append(in_range)
    if not parts:
        return np.empty(0, dtype=np.int64), []
    if all_identical and first is not None:
        unique_ns = first
    else:
        unique_ns = np.unique(np.concatenate(parts))
    dts = [datetime.fromtimestamp(int(ns) / 1e9, tz=timezone.utc) for ns in unique_ns]
    return unique_ns, dts


def _member_density_columnar(
    membership: MembershipSchedule,
    score_bars: Mapping[str, ColumnarInstrumentBars],
    timestamps: List[datetime],
    timestamps_ns: np.ndarray,
) -> Optional[float]:
    """Columnar counterpart of ``_member_density``."""
    owed = present = 0
    for inst, cb in score_bars.items():
        member_mask = np.array(
            [membership.is_member(inst, ts.date()) for ts in timestamps], dtype=bool
        )
        member_ns = timestamps_ns[member_mask]
        owed += int(member_ns.size)
        if member_ns.size:
            present += int(np.isin(member_ns, cb.timestamps_ns).sum())
    return None if owed == 0 else present / owed


def _raise_if_nothing_usable(
    loaded: AlphaIcLoadedBars, instruments: List[str], reference_instrument_ids: frozenset[str]
) -> None:
    """Fail loud with the first underlying error when every score instrument was skipped."""
    if not loaded.skipped_instruments or (
        loaded.first_load_error is None and loaded.first_grid_skip_cause is None
    ):
        return
    loaded_ids = loaded.columnar_bars if loaded.columnar_bars is not None else loaded.all_bars
    if any(inst in loaded_ids for inst in instruments if inst not in reference_instrument_ids):
        return
    if loaded.first_load_error is not None:
        raise loaded.first_load_error
    # Class-only text: the original grid error embeds bar timestamps (tenant data).
    raise AlphaIcGridMisalignmentError(
        "every score instrument was skipped for a session-grid defect "
        f"(first cause: {loaded.first_grid_skip_cause})"
    )


def _skipped_instrument_fields(loaded: AlphaIcLoadedBars) -> Dict[str, object]:
    """The runner's skipped instruments, and which were skipped for invalid VENDOR bars."""
    return {
        "skipped_instruments": {
            display_id(inst): cause
            for inst, cause in list(loaded.skipped_instruments.items())[
                :_SKIPPED_INSTRUMENTS_LISTED_MAX
            ]
        },
        "skipped_instrument_count": len(loaded.skipped_instruments),
        "invalid_vendor_instruments": {
            display_id(inst): SkipCause.INVALID_VENDOR_BARS.value
            for inst in loaded.invalid_vendor_ids[:_SKIPPED_INSTRUMENTS_LISTED_MAX]
        },
    }


def _evaluation_timestamps(
    score_bars: Dict[str, List[Bar]], start: datetime, end: datetime
) -> List[datetime]:
    """Sorted unique timestamps in ``[start, end]`` of the SCORE universe's bars only: warmup
    bars have no forward return inside the evaluation window."""
    return sorted(
        {b.timestamp for bars in score_bars.values() for b in bars if start <= b.timestamp <= end}
    )


def _member_density(
    membership: MembershipSchedule,
    score_bars: Dict[str, List[Bar]],
    timestamps: List[datetime],
) -> Optional[float]:
    """Share of member cells with a bar; a name owes no bar on a day it was not a member."""
    owed = present = 0
    for inst, bars in score_bars.items():
        stamps = {bar.timestamp for bar in bars}
        member_stamps = [ts for ts in timestamps if membership.is_member(inst, ts.date())]
        owed += len(member_stamps)
        present += sum(ts in stamps for ts in member_stamps)
    return None if owed == 0 else present / owed


def _panel_density(
    n_bars_per_instrument: Dict[str, int],
    score_bars: Mapping[str, object],
    n_timestamps: int,
) -> Optional[float]:
    """A diagnostic, not a gate, over the SCORE universe only."""
    if n_timestamps <= 0 or len(score_bars) <= 0:
        return None
    density = sum(n_bars_per_instrument.get(inst, 0) for inst in score_bars) / (
        n_timestamps * len(score_bars)
    )
    if density < 1.0:
        logger.warning(
            "alpha_ic_runner_gapped_panel",
            extra={
                "panel_density": density,
                "n_evaluation_timestamps": n_timestamps,
                "n_score_instruments": len(score_bars),
            },
        )
    return density


def _score_row(scores: Dict[str, Dict[str, float]], target_feat: str) -> Dict[str, float]:
    row: Dict[str, float] = {}
    for inst, feats in scores.items():
        val = feats.get(target_feat)
        score = float(val) if val is not None else float("nan")
        # +-inf is a missing score: sig.rank() would rank it as a value.
        row[inst] = score if np.isfinite(score) else float("nan")
    return row


def _record_skipped_timestamp(ts: datetime, exc: BaseException, causes: Dict[str, int]) -> None:
    cause = _compute_failure_label(exc)
    causes[cause] = causes.get(cause, 0) + 1
    logger.warning(
        "alpha_ic_runner_timestamp_skipped",
        extra={"timestamp": ts.isoformat(), "cause": cause},
    )


def _skipped_timestamp_fields(outcome: AlphaIcReplayOutcome) -> Dict[str, object]:
    """The skip counters, or the family's own error when it failed on too many timestamps."""
    n_skipped = sum(outcome.skipped_timestamp_causes.values())
    if not n_skipped or outcome.first_compute_error is None:
        return {}
    if n_skipped / (n_skipped + outcome.n_compute_calls) > SKIP_FRACTION_LIMIT:
        # compute() failed on more than SKIP_FRACTION_LIMIT of the timestamps it was asked
        # to score (all of them included): that is the family's defect, not a bad day, so
        # its own error is the failure and it reaches the repair loop.
        raise outcome.first_compute_error
    return {
        "skipped_timestamps": n_skipped,
        "skipped_timestamp_causes": dict(outcome.skipped_timestamp_causes),
    }


def _warn_stale_instruments(stale_drop_counts: Dict[str, int], n_timestamps: int) -> None:
    """Once per affected instrument, never per timestamp."""
    for inst, n_dropped in stale_drop_counts.items():
        logger.warning(
            "alpha_ic_runner_stale_instrument_dropped",
            extra={
                "instrument": inst,
                "n_timestamps_dropped": n_dropped,
                "n_evaluation_timestamps": n_timestamps,
            },
        )


def _raise_if_panel_disjoint(
    n_timestamps: int, n_below_min: int, score_bars: Mapping[str, object]
) -> None:
    """Grid-collapse canary: every grid point fell short of MIN_INSTRUMENTS, so the
    instruments' bar timestamps never coincide. Only the bar data can produce that, so fail
    attributably instead of returning all-None metrics that read as "no signal"."""
    if n_timestamps > 0 and n_below_min == n_timestamps:
        raise AlphaIcGridMisalignmentError(
            f"alpha IC evaluation panel is fully disjoint: all "
            f"{n_timestamps} evaluation timestamp(s) were skipped because "
            f"fewer than {MIN_INSTRUMENTS} of the {len(score_bars)} score instrument(s) "
            f"had a bar on them. The instruments' bar timestamps never coincide, so no "
            f"cross-section can be formed. The likely cause is bar shards written under "
            f"mixed bar-timestamp conventions (end-labeled vs start-labeled) — use "
            f"the bar_convention_verify job (dry run) to inspect the shards backing "
            f"{sorted(score_bars)[:MIN_INSTRUMENTS]}."
        )


def _target_fields(
    request: AlphaIcRunRequest,
    ic_by_horizon: Dict[int, Optional[float]],
    ir_by_horizon: Dict[int, Optional[float]],
    ic: Optional[float],
    ir: Optional[float],
) -> Dict[str, object]:
    """The distinct ``target_*`` keys, only when an external target was supplied."""
    if request.target_by_horizon is None:
        return {}
    return {
        "target_ic_by_horizon": ic_by_horizon,
        "target_ir_by_horizon": ir_by_horizon,
        "target_ic": ic,
        "target_ir": ir,
    }


def _gate_missing_fields(
    request: AlphaIcRunRequest,
    facts: AlphaIcRunFacts,
    usability: ScoreUsability,
    summary: AlphaIcHorizonSummary,
) -> Dict[str, object]:
    """No measurable IC AT THE DECLARED HORIZON. This previously fell through whenever ANY
    horizon produced a number, and the argmax then reported that other horizon's IC."""
    # Scores existed but none were usable, on sufficient data AND a live forward-return panel:
    # the alpha's own outcome. Usable scores with no gate-horizon IC, or a degenerate return
    # panel (flat closes), point at the data/window/grid side and keep failing.
    no_usable_scores = facts.ran_on_sufficient_data and usability.is_alpha_side
    return {
        **facts.null_result,
        **facts.skip_fields,
        "ic_evidence_status": (
            IcEvidenceStatus.NO_USABLE_SCORES.value
            if no_usable_scores
            else IcEvidenceStatus.NO_GATE_HORIZON_IC.value
        ),
        "score_usability": usability.to_dict(),
        "ic_by_horizon": summary.raw_ic_by_horizon,
        "ir_by_horizon": summary.raw_ir_by_horizon,
        "ic_n_observations_by_horizon": summary.n_obs_by_horizon,
        "raw_ic_by_horizon": summary.raw_ic_by_horizon,
        "raw_ir_by_horizon": summary.raw_ir_by_horizon,
        "flipped_ic_by_horizon": summary.flipped_ic_by_horizon,
        "flipped_ir_by_horizon": summary.flipped_ir_by_horizon,
        "n_bars_per_instrument": facts.n_bars_per_instrument,
        "panel_density": facts.panel_density,
        "n_evaluation_timestamps": facts.n_evaluation_timestamps,
        "n_offgrid_timestamps": facts.n_offgrid_timestamps,
        **_target_fields(request, summary.raw_ic_by_horizon, summary.raw_ir_by_horizon, None, None),
    }


def _success_fields(
    request: AlphaIcRunRequest,
    facts: AlphaIcRunFacts,
    selected_signal_df: pd.DataFrame,
    close_df: pd.DataFrame,
    summary: AlphaIcHorizonSummary,
) -> Dict[str, object]:
    """One horizon, declared by the worldview, indexed directly. Nothing above chose
    it and nothing below compares it to another."""
    gate_hz = request.gate_horizon_bars
    negate = facts.selected_transform == SIGNAL_TRANSFORM_NEGATE
    ic_by_horizon = summary.flipped_ic_by_horizon if negate else summary.raw_ic_by_horizon
    ir_by_horizon = summary.flipped_ir_by_horizon if negate else summary.raw_ir_by_horizon
    return {
        # Measured, never a default gate. Score universe only (close_df).
        **price_level_fields(selected_signal_df, close_df),
        "ic": ic_by_horizon[gate_hz],
        "peak_ir": ir_by_horizon[gate_hz],
        # First-class realised IC std at the DECLARED horizon. The
        # significance floor reads this directly; back-derivation from
        # (ic, peak_ir) survives only as the legacy branch for rows
        # written before this.
        "ic_std": summary.raw_ic_std_by_horizon[gate_hz],
        "ic_horizon": gate_hz,
        "metric_generation": MetricGeneration.WORLDVIEW_HORIZON.value,
        "ic_n_observations": summary.n_obs_by_horizon[gate_hz],
        "ic_n_observations_by_horizon": summary.n_obs_by_horizon,
        "ic_by_horizon": ic_by_horizon,
        "ir_by_horizon": ir_by_horizon,
        "ic_std_by_horizon": summary.raw_ic_std_by_horizon,
        "raw_ic": summary.raw_ic_by_horizon[gate_hz],
        "raw_ir": summary.raw_ir_by_horizon[gate_hz],
        "raw_ic_horizon": gate_hz,
        "raw_ic_by_horizon": summary.raw_ic_by_horizon,
        "raw_ir_by_horizon": summary.raw_ir_by_horizon,
        "flipped_ic": summary.flipped_ic_by_horizon[gate_hz],
        "flipped_ir": summary.flipped_ir_by_horizon[gate_hz],
        "flipped_ic_horizon": gate_hz,
        "flipped_ic_by_horizon": summary.flipped_ic_by_horizon,
        "flipped_ir_by_horizon": summary.flipped_ir_by_horizon,
        "signal_transform": facts.selected_transform,
        "ic_evidence_status": IcEvidenceStatus.VALID.value,
        **facts.skip_fields,
        "n_bars_per_instrument": facts.n_bars_per_instrument,
        "panel_density": facts.panel_density,
        "n_evaluation_timestamps": facts.n_evaluation_timestamps,
        "n_offgrid_timestamps": facts.n_offgrid_timestamps,
        **_target_fields(
            request, ic_by_horizon, ir_by_horizon, ic_by_horizon[gate_hz], ir_by_horizon[gate_hz]
        ),
    }


def _panel_stale_and_evaluated(
    panel: AlphaReplayPanel, min_instruments_per_timestamp: int
) -> Tuple[Dict[str, int], np.ndarray]:
    stale_drop_counts: Dict[str, int] = {}
    for i, inst in enumerate(panel.instruments):
        n_stale = int((panel.started[i] & ~panel.present[i]).sum())
        if n_stale:
            stale_drop_counts[inst] = n_stale
    n_scored_present = panel.present[panel.scored].sum(axis=0)
    evaluated = np.flatnonzero(n_scored_present >= min_instruments_per_timestamp)
    return stale_drop_counts, evaluated


def _signal_df_from_batch_scores(
    batch: BatchPanelScores,
    all_ts: List[datetime],
    evaluated: np.ndarray,
) -> Optional[pd.DataFrame]:
    """Convert dense ``BatchPanelScores`` directly to ``signal_df`` with exact dict-path parity."""
    row_has_live = batch.live_mask.any(axis=0)
    if not bool(row_has_live.any()):
        return None
    col_has_live = batch.live_mask.any(axis=1)
    kept_ts_indices = evaluated[row_has_live]
    kept_inst_indices = np.flatnonzero(col_has_live)
    sub_mask = batch.live_mask[np.ix_(kept_inst_indices, row_has_live)]
    sub_scores = batch.scores[np.ix_(kept_inst_indices, row_has_live)]
    clean = np.where(sub_mask & np.isfinite(sub_scores), sub_scores, np.nan)
    kept_index = pd.DatetimeIndex([all_ts[int(j)] for j in kept_ts_indices])
    kept_cols = [batch.instruments[int(i)] for i in kept_inst_indices]
    return pd.DataFrame(clean.T, index=kept_index, columns=kept_cols, dtype=np.float64)


def _score_batch_panel(
    family: PanelBatchAlphaFamily,
    panel: AlphaReplayPanel,
    all_ts: List[datetime],
    min_instruments_per_timestamp: int,
) -> Optional[Tuple[Optional[pd.DataFrame], Dict[str, int], int]]:
    """Array-native batch path; returns ``None`` to fall back to ``_score_batch``."""
    stale_drop_counts, evaluated = _panel_stale_and_evaluated(panel, min_instruments_per_timestamp)
    batch = family.compute_batch_scores(panel, evaluated.tolist())
    if batch is None:
        return None
    signal_df = _signal_df_from_batch_scores(batch, all_ts, evaluated)
    return signal_df, stale_drop_counts, len(all_ts) - len(evaluated)


def _score_batch(
    family: BatchAlphaFamily,
    panel: AlphaReplayPanel,
    all_ts: List[datetime],
    min_instruments_per_timestamp: int,
) -> Tuple[Dict[datetime, Dict[str, Dict[str, float]]], Dict[str, int], int]:
    """Batch path: membership is read off the pre-built panel (same rules as the per-timestamp
    loop, vectorised) and the family scores every evaluated timestamp from it in one call.
    Returns the scores, the stale-drop counts and the number of timestamps below the floor."""
    stale_drop_counts, evaluated = _panel_stale_and_evaluated(panel, min_instruments_per_timestamp)
    batch_scores = family.compute_batch(panel, evaluated.tolist())
    if set(batch_scores) != {all_ts[j] for j in evaluated}:
        raise ValueError(
            f"{type(family).__name__}.compute_batch must return exactly one "
            f"entry per requested timestamp ({len(evaluated)} requested, "
            f"{len(batch_scores)} returned)"
        )
    return batch_scores, stale_drop_counts, len(all_ts) - len(evaluated)


class AlphaIcRunner:
    """Measure IC of an ``AlphaFamily`` over a date range.

    Only ``feature_definitions[0]`` is evaluated. ``provider`` satisfies ``BarProvider``;
    ``frequency`` is ``"1h"``, ``"4h"`` or ``"1d"`` (else ``ValueError`` at construction).

    Lookback is derived, not passed: ``resolve_lookback(family)`` is the max declared
    ``lookback_bars``, or ``UNDECLARED_LOOKBACK_FALLBACK_BARS`` when none declare (never a floor
    or ceiling on a declaration). ``run()`` caps bars at ``end`` itself (the provider truncates at
    the dataset tail), keeps ``bars_for_period + lookback`` trailing bars and evaluates only
    ``[start, end]``; ``n_bars_per_instrument`` reports the effective count.
    """

    def __init__(self, setup: AlphaIcRunnerSetup) -> None:
        family = setup.family
        instruments = setup.instruments
        frequency = setup.frequency
        market_calendar = setup.market_calendar
        provider = setup.provider
        basket_root = setup.basket_root
        score_instruments = setup.score_instruments
        supported = sorted(member.value for member in SUPPORTED_IC_RUNNER_FREQUENCIES)
        if frequency not in supported:
            raise ValueError(
                f"AlphaIcRunner: unsupported bar frequency {frequency!r}. Supported: {supported}"
            )
        self._family = family
        self._batch_family: Optional[BatchAlphaFamily] = (
            family if isinstance(family, BatchAlphaFamily) else None
        )
        self._panel_batch_family: Optional[PanelBatchAlphaFamily] = (
            cast(PanelBatchAlphaFamily, family)
            if any("compute_batch_scores" in cls.__dict__ for cls in type(family).__mro__)
            else None
        )
        self._declared_features = (
            family.feature_definitions if isinstance(family, DeclaresFeatureDefinitions) else None
        )
        self._provider = provider
        self._instruments = list(instruments)
        self._frequency = frequency
        # Each instrument's load frequency: the panel's, or a reference's own declared one.
        self._frequencies = {
            **dict.fromkeys(self._instruments, frequency),
            **setup.reference_frequencies,
        }
        self._bar_deltas = {
            inst: FREQUENCY_DELTAS[Frequency(freq)] for inst, freq in self._frequencies.items()
        }
        # The grid is passed in, not derived from self._instruments —
        # `instruments` is the LOAD universe (basket/reference constituents
        # included) while the panel index is the SCORE universe's own
        # timestamp union; deriving from the wrong one would let an off-venue
        # constituent choose the grid. Resolution happens once, in the single
        # product resolution point (AlphaFamilyEvaluator.__init__).
        self._bar_grid = BarGrid(Frequency(self._frequency), market_calendar, setup.membership)
        resolved = resolve_lookback(family)
        self._lookback = resolved.bars
        self._lookback_source = resolved.source
        logger.info(
            "alpha_ic_runner_lookback_resolved",
            extra={
                "family": family_label(family),
                "lookback_bars": resolved.bars,
                "lookback_source": resolved.source.value,
            },
        )
        self._basket_root = basket_root
        # Data-universe vs score-universe split: None means every instrument
        # in `instruments` is scored. When set, `instruments`
        # is still the LOAD universe (every instrument's bars are fetched so a
        # basket family can read constituent history), but MIN_INSTRUMENTS /
        # MIN_TIMESTAMPS gates and the `all_ts` evaluation-timestamp union
        # restrict to `score_instruments` only — constituents must not rescue
        # or trip the gates, and must not inject extra evaluation timestamps.
        self._score_instruments = list(score_instruments) if score_instruments is not None else None
        self._run_started = 0.0

    def _can_use_columnar_load(self) -> bool:
        return (
            self._batch_family is not None
            and type(self._provider) is HistoricalBarProvider
            and all(self._frequencies[inst] == self._frequency for inst in self._instruments)
        )

    def _apply_membership_mask(
        self,
        panel: AlphaReplayPanel,
        reference_instrument_ids: frozenset[str],
        all_ts: List[datetime],
    ) -> AlphaReplayPanel:
        if self._bar_grid.membership is None:
            return panel
        shown = np.array(
            [
                [self._shown_at(inst, ts, reference_instrument_ids) for ts in all_ts]
                for inst in panel.instruments
            ]
        )
        return replace(
            panel,
            present=panel.present & shown,
            started=panel.started & shown,
            trail_len=np.where(shown, panel.trail_len, 0),
        )

    def _replay_from_panel(
        self,
        panel: AlphaReplayPanel,
        all_ts: List[datetime],
        min_instruments_per_timestamp: int,
    ) -> Optional[AlphaIcReplayOutcome]:
        """Try the array-native batch path; return ``None`` if the family requires dict replay."""
        panel_family = self._panel_batch_family
        if panel_family is None:
            return None
        panel_result = _score_batch_panel(
            panel_family, panel, all_ts, min_instruments_per_timestamp
        )
        if panel_result is None:
            return None
        signal_df, stale_drop_counts, n_ts_below = panel_result
        progress = EvalProgressWriter.from_env()
        logger.info("alpha_ic_replay_start", extra={"timestamps_total": len(all_ts)})
        if progress is not None:
            progress.tick(len(all_ts), len(all_ts))
        return AlphaIcReplayOutcome(
            signal_rows={},
            stale_drop_counts=stale_drop_counts,
            n_ts_below_min_instruments=n_ts_below,
            n_compute_calls=len(all_ts) - n_ts_below,
            skipped_timestamp_causes={},
            first_compute_error=None,
            signal_df=signal_df,
        )

    def _prepare_eval_panel_inputs(
        self,
        loaded: AlphaIcLoadedBars,
        start: datetime,
        end: datetime,
    ) -> Tuple[
        Dict[str, int],
        Mapping[str, object],
        List[datetime],
        Optional[np.ndarray],
        Optional[float],
    ]:
        membership = self._bar_grid.membership
        if loaded.columnar_bars is not None:
            col_bars = loaded.columnar_bars
            start_ns = _dt_to_utc_ns(start)
            end_ns = _dt_to_utc_ns(end)
            n_bars_per_instrument = {
                inst: int(
                    np.count_nonzero((cb.timestamps_ns >= start_ns) & (cb.timestamps_ns <= end_ns))
                )
                for inst, cb in col_bars.items()
            }
            score_col: Mapping[str, ColumnarInstrumentBars] = (
                {inst: cb for inst, cb in col_bars.items() if inst in self._score_instruments}
                if self._score_instruments is not None
                else col_bars
            )
            all_ts_ns, all_ts = _evaluation_timestamps_columnar(score_col, start_ns, end_ns)
            density = (
                _panel_density(n_bars_per_instrument, score_col, len(all_ts))
                if membership is None
                else _member_density_columnar(membership, score_col, all_ts, all_ts_ns)
            )
            return n_bars_per_instrument, score_col, all_ts, all_ts_ns, density

        all_bars = loaded.all_bars
        n_bars_per_instrument = {
            inst: len([b for b in bars if start <= b.timestamp <= end])
            for inst, bars in all_bars.items()
        }
        score_bars: Dict[str, List[Bar]] = (
            {inst: bars for inst, bars in all_bars.items() if inst in self._score_instruments}
            if self._score_instruments is not None
            else all_bars
        )
        all_ts = _evaluation_timestamps(score_bars, start, end)
        density = (
            _panel_density(n_bars_per_instrument, score_bars, len(all_ts))
            if membership is None
            else _member_density(membership, score_bars, all_ts)
        )
        return n_bars_per_instrument, score_bars, all_ts, None, density

    def run(self, request: AlphaIcRunRequest) -> Dict[str, object]:
        """Run IC analysis over [start, end] for each horizon in horizon_bars_list.

        Gate metrics are the value at exactly ``gate_horizon_bars``, never the best of the curve.
        Early exits omit ``signal_df``; ``target_ic*`` keys are never conflated with
        ``residual_ic``.
        """
        self._run_started = time.monotonic()
        start = request.start
        end = request.end
        gate_horizon_bars = request.gate_horizon_bars
        horizon_bars_list = list(request.horizon_bars_list)
        _require_declared_gate_horizon(horizon_bars_list, gate_horizon_bars)
        selected_transform = _selected_signal_transform(request.signal_transform)
        null_result = _null_ic_result(horizon_bars_list, gate_horizon_bars, selected_transform)
        skip_fields: Dict[str, object] = {key: null_result[key] for key in _SKIP_FIELD_KEYS}

        # reference_instrument_ids: the constituents that are loaded (in
        # all_bars, hence bars_at_ts) but excluded from the family's
        # active_instruments/full_instruments — the SAME exclusion concept as
        # MarketContext, so a family driven by context.active_instruments
        # scores identically on the eval and trading paths.
        reference_instrument_ids: frozenset[str] = (
            frozenset(self._instruments) - frozenset(self._score_instruments)
            if self._score_instruments is not None
            else frozenset()
        )
        loaded = (
            self._load_bars_columnar(start, end, reference_instrument_ids)
            if self._can_use_columnar_load()
            else self._load_bars(start, end, reference_instrument_ids)
        )
        _raise_if_nothing_usable(loaded, self._instruments, reference_instrument_ids)
        skip_fields.update(_skipped_instrument_fields(loaded))

        n_bars_per_instrument, score_bars, all_ts, all_ts_ns, panel_density = (
            self._prepare_eval_panel_inputs(loaded, start, end)
        )

        # A one-instrument score universe is evaluated by time-series IC, so the
        # cross-sectional floor must not apply to it — here, at the per-timestamp
        # gate below, or in the grid-collapse canary. The instrument count is the
        # only discriminator (alpha_lookback.SINGLE_INSTRUMENT_UNIVERSE).
        single_instrument = len(score_bars) == SINGLE_INSTRUMENT_UNIVERSE
        min_instruments_per_timestamp = (
            SINGLE_INSTRUMENT_UNIVERSE if single_instrument else MIN_INSTRUMENTS
        )
        if not single_instrument and len(score_bars) < MIN_INSTRUMENTS:
            return {**null_result, **skip_fields, "n_bars_per_instrument": n_bars_per_instrument}

        n_evaluation_timestamps = len(all_ts)
        if loaded.columnar_bars is not None:
            panel = self._replay_panel_columnar(
                loaded.columnar_bars, reference_instrument_ids, all_ts, all_ts_ns
            )
            outcome = self._replay_batch_panel(panel, all_ts, min_instruments_per_timestamp)
        else:
            outcome = self._replay(
                loaded.all_bars, reference_instrument_ids, all_ts, min_instruments_per_timestamp
            )
        skip_fields.update(_skipped_timestamp_fields(outcome))
        _warn_stale_instruments(outcome.stale_drop_counts, n_evaluation_timestamps)
        if not single_instrument:
            _raise_if_panel_disjoint(
                n_evaluation_timestamps, outcome.n_ts_below_min_instruments, score_bars
            )

        # `n_bars_per_instrument` is built from `all_bars` and `score_bars`
        # is a subset of it, so every key is present -- indexed, not `.get`
        # with a default that would quietly read a missing instrument as 0
        # bars and turn a data gap into a lookback accusation.
        required_bars = self._lookback + MIN_TIMESTAMPS
        starved_by_data = sorted(
            inst for inst in score_bars if n_bars_per_instrument[inst] < required_bars
        )
        facts = AlphaIcRunFacts(
            null_result=null_result,
            skip_fields=skip_fields,
            n_bars_per_instrument=n_bars_per_instrument,
            score_instrument_ids=tuple(score_bars),
            panel_density=panel_density,
            n_evaluation_timestamps=n_evaluation_timestamps,
            min_instruments_per_timestamp=min_instruments_per_timestamp,
            selected_transform=selected_transform,
            # The family ran on enough data that an empty / unusable score panel is
            # ITS outcome (an abstention), not a data fault that must keep failing.
            ran_on_sufficient_data=(
                outcome.n_compute_calls >= MIN_TIMESTAMPS
                and n_evaluation_timestamps >= MIN_TIMESTAMPS
                and not starved_by_data
            ),
        )
        if outcome.signal_df is not None:
            signal_df = outcome.signal_df
        elif outcome.signal_rows:
            signal_df = pd.DataFrame.from_dict(outcome.signal_rows, orient="index").sort_index()
        else:
            return self._no_scores_result(facts, starved_by_data)
        if request.scores_only:
            return {
                **skip_fields,
                "signal_df": (
                    -signal_df if selected_transform == SIGNAL_TRANSFORM_NEGATE else signal_df
                ),
            }
        return self._measure(request, signal_df, loaded, facts)

    def _fetch_raw_columnar(
        self,
        inst: str,
        frequency: str,
        is_reference: bool,
        acc: _ColumnarLoadAcc,
    ) -> Tuple[Optional[ColumnarInstrumentBars], Optional[BaseException], bool]:
        """Direct columnar Arrow shard load with fallback to ``provider.get_bars``."""
        provider = cast(HistoricalBarProvider, self._provider)
        try:
            col = load_historical_bars_columnar(provider, inst, frequency, acc.dt_cache)
            if col is None:
                col = bars_to_columnar(provider.get_bars(inst, 0, frequency))
        except _SKIPPABLE_INSTRUMENT_LOAD_FAILURES as exc:
            if is_reference:
                raise
            _log_instrument_skipped(inst, exc)
            return None, exc, False
        if not acc.calendar_bound or frequency != self._frequency:
            return col, None, False
        try:
            return (
                _snap_columnar_to_session_grid(inst, col, self._bar_grid, acc.session_day_cache),
                None,
                False,
            )
        except _SKIPPABLE_INSTRUMENT_GRID_FAILURES as exc:
            if is_reference:
                raise
            _log_instrument_skipped(inst, exc)
            return None, exc, True

    def _load_bars_columnar(
        self, start: datetime, end: datetime, reference_instrument_ids: frozenset[str]
    ) -> AlphaIcLoadedBars:
        """Direct columnar Arrow -> NumPy load path for batch families on HistoricalBarProvider."""
        columnar_bars: Dict[str, ColumnarInstrumentBars] = {}
        per_inst_closes: Dict[str, pd.Series] = {}
        per_inst_volumes: Dict[str, pd.Series] = {}
        acc = _ColumnarLoadAcc(
            calendar_bound=self._bar_grid.market_calendar is not MarketCalendar.CONTINUOUS,
            session_day_cache={},
            dt_cache=TimestampDatetimeCache(),
            skipped_instruments={},
            invalid_vendor_ids=[],
        )
        n_instruments = len(self._instruments)
        start_ns, end_ns = _dt_to_utc_ns(start), _dt_to_utc_ns(end)
        panel_bars = 0

        for n_loaded, inst in enumerate(self._instruments, start=1):
            load_elapsed = time.monotonic() - self._run_started
            require_bar_load_within_budget(load_elapsed, n_loaded - 1, n_instruments)
            if n_loaded % _STAGE_LOG_EVERY_INSTRUMENTS == 0:
                logger.info(
                    "alpha_ic_bar_load_progress",
                    extra={
                        "instruments_loaded": n_loaded - 1,
                        "instruments_total": n_instruments,
                        "elapsed_s": round(load_elapsed, 1),
                    },
                )
            is_reference = inst in reference_instrument_ids
            frequency = self._frequencies[inst]
            raw_col, skip_exc, from_grid = self._fetch_raw_columnar(
                inst, frequency, is_reference, acc
            )
            if skip_exc is not None or raw_col is None:
                if skip_exc is not None:
                    acc.record_skip(inst, skip_exc, from_grid, n_instruments)
                continue
            warmup_floor = self._warmup_floor(start, inst)
            windowed, eval_mask = _window_columnar_bars(
                raw_col,
                start_ns,
                end_ns,
                fetch_window_bars(start, end, frequency, self._lookback),
                None if warmup_floor is None else _dt_to_utc_ns(warmup_floor),
            )
            panel_bars += int(windowed.timestamps_ns.size)
            if panel_bars > MAX_PANEL_BARS:
                raise AlphaPanelTooLargeError(
                    instruments_loaded=n_loaded,
                    instruments_total=n_instruments,
                    bars=panel_bars,
                    limit=MAX_PANEL_BARS,
                )
            n_eval = int(np.count_nonzero(eval_mask))
            if n_eval < MIN_TIMESTAMPS:
                if is_reference:
                    raise AlphaIcReferenceBarsError(inst, n_eval, MIN_TIMESTAMPS)
                continue
            columnar_bars[inst] = windowed
            eval_idx = pd.DatetimeIndex(windowed.timestamps_ns[eval_mask], tz="UTC")
            per_inst_closes[inst] = pd.Series(
                windowed.data[0, eval_mask], index=eval_idx, dtype=np.float64
            )
            per_inst_volumes[inst] = pd.Series(
                windowed.data[4, eval_mask], index=eval_idx, dtype=np.float64
            )
        logger.info(
            "alpha_ic_bar_load_done",
            extra={
                "instruments_loaded": len(columnar_bars),
                "instruments_total": n_instruments,
                "bars_total": sum(int(cb.timestamps_ns.size) for cb in columnar_bars.values()),
                "elapsed_s": round(time.monotonic() - self._run_started, 1),
            },
        )
        return AlphaIcLoadedBars(
            all_bars={},
            closes=per_inst_closes,
            volumes=per_inst_volumes,
            skipped_instruments=acc.skipped_instruments,
            first_load_error=acc.first_load_error,
            first_grid_skip_cause=acc.first_grid_skip_cause,
            invalid_vendor_ids=tuple(acc.invalid_vendor_ids),
            columnar_bars=columnar_bars,
        )

    def _replay_panel_columnar(
        self,
        columnar_bars: Mapping[str, ColumnarInstrumentBars],
        reference_instrument_ids: frozenset[str],
        all_ts: List[datetime],
        all_ts_ns: Optional[np.ndarray],
    ) -> AlphaReplayPanel:
        bridge_limited = self._bar_grid.market_calendar is MarketCalendar.CONTINUOUS
        spec = ColumnarReplaySpec(
            reference_instrument_ids=reference_instrument_ids,
            timestamps=all_ts,
            timestamps_ns=all_ts_ns,
            lookback=self._lookback,
            bridge_bar_delta=self._bar_grid.bar_delta if bridge_limited else None,
        )
        panel = AlphaReplayPanel.build_from_columnar(columnar_bars, spec)
        return self._apply_membership_mask(panel, reference_instrument_ids, all_ts)

    def _replay_batch_panel(
        self,
        panel: AlphaReplayPanel,
        all_ts: List[datetime],
        min_instruments_per_timestamp: int,
    ) -> AlphaIcReplayOutcome:
        """Replay a pre-built ``AlphaReplayPanel`` via array-native or dict batch path."""
        fast = self._replay_from_panel(panel, all_ts, min_instruments_per_timestamp)
        if fast is not None:
            return fast
        family = self._batch_family
        if family is None:
            raise TypeError(f"{type(self._family).__name__} does not implement BatchAlphaFamily")
        declared = self._declared_features
        target_feat: Optional[str] = declared[0].name if declared else None
        batch_scores, stale_drop_counts, n_ts_below = _score_batch(
            family, panel, all_ts, min_instruments_per_timestamp
        )
        signal_rows: Dict[datetime, Dict[str, float]] = {}
        progress = EvalProgressWriter.from_env()
        logger.info("alpha_ic_replay_start", extra={"timestamps_total": len(all_ts)})
        for n_done, ts in enumerate(all_ts):
            if progress is not None:
                progress.tick(n_done, len(all_ts))
            if ts not in batch_scores:
                continue
            scores = batch_scores[ts]
            if target_feat is None:
                target_feat = _infer_target_feature(scores)
                if target_feat is None:
                    continue
            row = _score_row(scores, target_feat)
            if row:
                signal_rows[ts] = row
        return AlphaIcReplayOutcome(
            signal_rows=signal_rows,
            stale_drop_counts=stale_drop_counts,
            n_ts_below_min_instruments=n_ts_below,
            n_compute_calls=len(all_ts) - n_ts_below,
            skipped_timestamp_causes={},
            first_compute_error=None,
        )

    def _load_bars(
        self, start: datetime, end: datetime, reference_instrument_ids: frozenset[str]
    ) -> AlphaIcLoadedBars:
        """Load every instrument's bars.

        Asks for ALL bars (``lookback=0``) because the provider truncates from the latest
        shard, then caps at ``end`` and keeps the trailing lookback so warmup anchors at the
        boundary. ``eval_bars`` (``[start, end]``) drive MIN_TIMESTAMPS and the evaluation
        timestamps.
        """
        # Bars spanning the requested IS/OOS period plus the family's own
        # declared warmup depth — one shared arithmetic helper (alpha_lookback)
        # so the dispatch admission check and the runner cannot drift.
        all_bars: Dict[str, List[Bar]] = {}
        per_inst_closes: Dict[str, pd.Series] = {}
        # Volume rides alongside close so the metric layer can build a SIZE factor.
        # Collected here rather than re-read from the provider later:
        # the same eval_bars slice must back both panels or the factor would be
        # computed on a different window than the IC it neutralises.
        per_inst_volumes: Dict[str, pd.Series] = {}
        calendar_bound = self._bar_grid.market_calendar is not MarketCalendar.CONTINUOUS
        # One session lookup per calendar date, shared across instruments.
        session_day_cache: Dict[date, Optional[datetime]] = {}
        skipped_instruments: Dict[str, str] = {}
        invalid_vendor_ids: list[str] = []
        first_load_error: Optional[BaseException] = None
        first_grid_skip_cause: Optional[str] = None
        n_instruments = len(self._instruments)
        panel_bars = 0
        for n_loaded, inst in enumerate(self._instruments, start=1):
            load_elapsed = time.monotonic() - self._run_started
            require_bar_load_within_budget(load_elapsed, n_loaded - 1, n_instruments)
            if n_loaded % _STAGE_LOG_EVERY_INSTRUMENTS == 0:
                logger.info(
                    "alpha_ic_bar_load_progress",
                    extra={
                        "instruments_loaded": n_loaded - 1,
                        "instruments_total": n_instruments,
                        "elapsed_s": round(load_elapsed, 1),
                    },
                )
            is_reference = inst in reference_instrument_ids
            frequency = self._frequencies[inst]
            raw_bars, skip_exc, from_grid = self._fetch_raw_bars(
                inst, frequency, is_reference, calendar_bound, session_day_cache
            )
            if skip_exc is not None:
                cause = stored_class_name(skip_exc)
                if from_grid:
                    first_grid_skip_cause = first_grid_skip_cause or cause
                else:
                    first_load_error = first_load_error or skip_exc
                if isinstance(skip_exc, BarValidationError):
                    # One instrument's vendor batch broke an invariant and was refused unwritten.
                    # Skipped (never repaired), and its own share cap applies on top of the
                    # evaluator's MIN_INSTRUMENT_COVERAGE gate.
                    invalid_vendor_ids.append(inst)
                    check_invalid_vendor_bars_cap(n_instruments, invalid_vendor_ids)
                skipped_instruments[inst] = cause
                continue
            # An off-grid reference's newest sealed bar at ``start`` may start before it, and its
            # last one is the bar sealed when the ``end`` row is decided.
            on_grid = frequency == self._frequency
            warmup = self._lookback if on_grid else self._lookback + 1
            last = end if on_grid else end + self._bar_grid.bar_delta - self._bar_deltas[inst]
            bars, eval_bars = _window_bars(
                raw_bars,
                start,
                last,
                fetch_window_bars(start, last, frequency, warmup),
                self._warmup_floor(start, inst),
            )
            panel_bars += len(bars)
            if panel_bars > MAX_PANEL_BARS:
                raise AlphaPanelTooLargeError(
                    instruments_loaded=n_loaded,
                    instruments_total=n_instruments,
                    bars=panel_bars,
                    limit=MAX_PANEL_BARS,
                )
            if len(eval_bars) < MIN_TIMESTAMPS:
                # A thin SCORE instrument is dropped (the MIN_INSTRUMENTS gate
                # below judges what is left). A thin DECLARED reference is not
                # droppable: the family needs it at every timestamp.
                if is_reference:
                    raise AlphaIcReferenceBarsError(inst, len(eval_bars), MIN_TIMESTAMPS)
                continue
            all_bars[inst] = bars  # full history including warmup before start
            idx = pd.DatetimeIndex([b.timestamp for b in eval_bars])
            per_inst_closes[inst] = pd.Series(
                [float(b.close) for b in eval_bars], index=idx, dtype=np.float64
            )
            per_inst_volumes[inst] = pd.Series(
                [float(b.volume) for b in eval_bars], index=idx, dtype=np.float64
            )
        logger.info(
            "alpha_ic_bar_load_done",
            extra={
                "instruments_loaded": len(all_bars),
                "instruments_total": n_instruments,
                "bars_total": sum(len(b) for b in all_bars.values()),
                "elapsed_s": round(time.monotonic() - self._run_started, 1),
            },
        )
        return AlphaIcLoadedBars(
            all_bars=all_bars,
            closes=per_inst_closes,
            volumes=per_inst_volumes,
            skipped_instruments=skipped_instruments,
            first_load_error=first_load_error,
            first_grid_skip_cause=first_grid_skip_cause,
            invalid_vendor_ids=tuple(invalid_vendor_ids),
        )

    def _warmup_floor(self, start: datetime, inst: str) -> Optional[datetime]:
        """Earliest bar of ``inst`` a trail can use on a continuous grid: ``lookback`` of its bars,
        each at most one gap apart (``contiguous_suffix``). Session-bound grids skip weekends, so
        no time bound."""
        if self._bar_grid.market_calendar is not MarketCalendar.CONTINUOUS:
            return None
        return start - self._bar_deltas[inst] * self._lookback * (BAR_EVAL_CARRY_MAX_GAP_BARS + 1)

    def _fetch_raw_bars(
        self,
        inst: str,
        frequency: str,
        is_reference: bool,
        calendar_bound: bool,
        session_day_cache: Dict[date, Optional[datetime]],
    ) -> Tuple[List[Bar], Optional[BaseException], bool]:
        """One instrument's bars, or ``([], error, from_grid)`` when it is skippable.

        A declared reference is not droppable (the family needs it at every timestamp), so its
        failure re-raises.
        """
        try:
            raw_bars = self._provider.get_bars(inst, 0, frequency)
        except _SKIPPABLE_INSTRUMENT_LOAD_FAILURES as exc:
            if is_reference:
                raise
            _log_instrument_skipped(inst, exc)
            return [], exc, False
        # Only panel-frequency bars become panel rows; an off-grid reference is read as-of.
        if not calendar_bound or frequency != self._frequency:
            return raw_bars, None, False
        # Mixed intraday/close stamps would make the panel two rows per
        # session; normalise to the grid's nominal stamps once, here.
        try:
            return (
                _snap_to_session_grid(inst, raw_bars, self._bar_grid, session_day_cache),
                None,
                False,
            )
        except _SKIPPABLE_INSTRUMENT_GRID_FAILURES as exc:
            # SO-13 N4: a duplicate session bar or a naive stamp is ONE instrument's data
            # defect (skipped loudly, never deduped: that would hide a vendor defect and
            # change IC).
            if is_reference:
                raise
            _log_instrument_skipped(inst, exc)
            return [], exc, True

    def _replay(
        self,
        all_bars: Dict[str, List[Bar]],
        reference_instrument_ids: frozenset[str],
        all_ts: List[datetime],
        min_instruments_per_timestamp: int,
    ) -> AlphaIcReplayOutcome:
        """Replay the family timestamp by timestamp (or via batch panel when supported)."""
        # The batch panel matches bars to rows by exact stamp, which is lookahead for a
        # reference at another frequency; such a run takes the per-timestamp path instead.
        if self._batch_family is not None and all(
            self._frequencies[inst] == self._frequency for inst in all_bars
        ):
            panel = self._replay_panel(all_bars, reference_instrument_ids, all_ts)
            return self._replay_batch_panel(panel, all_ts, min_instruments_per_timestamp)

        basket_client = self._basket_client()
        declared = self._declared_features
        target_feat: Optional[str] = declared[0].name if declared else None
        signal_rows: Dict[datetime, Dict[str, float]] = {}
        stale_drop_counts: Dict[str, int] = {}
        n_ts_below_min_instruments = 0
        n_compute_calls = 0
        skipped_timestamp_causes: Dict[str, int] = {}
        first_compute_error: Optional[BaseException] = None
        progress = EvalProgressWriter.from_env()
        replay_started = time.monotonic()
        logger.info("alpha_ic_replay_start", extra={"timestamps_total": len(all_ts)})
        for n_done, ts in enumerate(all_ts):
            if progress is not None:
                progress.tick(n_done, len(all_ts))
            if n_done and n_done % _STAGE_LOG_EVERY_TIMESTAMPS == 0:
                replay_elapsed = time.monotonic() - replay_started
                logger.info(
                    "alpha_ic_replay_progress",
                    extra={
                        "timestamps_done": n_done,
                        "timestamps_total": len(all_ts),
                        "replay_elapsed_s": round(replay_elapsed, 1),
                    },
                )
                require_replay_pace(
                    time.monotonic() - self._run_started, replay_elapsed, n_done, len(all_ts)
                )
            bars_at_ts = self._trails_at(ts, all_bars, reference_instrument_ids, stale_drop_counts)
            scored = [inst for inst in bars_at_ts if inst not in reference_instrument_ids]
            if len(scored) < min_instruments_per_timestamp:
                n_ts_below_min_instruments += 1
                continue
            try:
                scores = self._compute_scores(
                    ts, bars_at_ts, reference_instrument_ids, basket_client
                )
            except _SKIPPABLE_COMPUTE_FAILURES as exc:
                first_compute_error = first_compute_error or exc
                _record_skipped_timestamp(ts, exc, skipped_timestamp_causes)
                continue
            n_compute_calls += 1
            if target_feat is None:
                # Lock the target feature once, from the first non-empty result,
                # so every row reads the same column for the rest of the run.
                target_feat = _infer_target_feature(scores)
                if target_feat is None:
                    continue
            row = _score_row(scores, target_feat)
            if row:
                signal_rows[ts] = row
        return AlphaIcReplayOutcome(
            signal_rows=signal_rows,
            stale_drop_counts=stale_drop_counts,
            n_ts_below_min_instruments=n_ts_below_min_instruments,
            n_compute_calls=n_compute_calls,
            skipped_timestamp_causes=skipped_timestamp_causes,
            first_compute_error=first_compute_error,
        )

    def _basket_client(self) -> Optional[BasketClient]:
        """ONE BasketClient shared across all replay contexts: each ETF's parsed BasketSeries
        loads at most once per run and basket-agnostic families pay zero I/O. ``None`` when
        ``basket_root`` is None (surface not offered)."""
        if self._basket_root is None:
            return None

        return BasketClient(basket_root=self._basket_root)

    def _replay_panel(
        self,
        all_bars: Dict[str, List[Bar]],
        reference_instrument_ids: frozenset[str],
        all_ts: List[datetime],
    ) -> AlphaReplayPanel:
        bridge_limited = self._bar_grid.market_calendar is MarketCalendar.CONTINUOUS
        panel = AlphaReplayPanel.build(
            all_bars,
            reference_instrument_ids,
            all_ts,
            self._lookback,
            self._bar_grid.bar_delta if bridge_limited else None,
        )
        return self._apply_membership_mask(panel, reference_instrument_ids, all_ts)

    def _shown_at(self, inst: str, ts: datetime, reference_instrument_ids: frozenset[str]) -> bool:
        """Whether the family may see ``inst`` at ``ts``: a reference, or a member that day."""
        return (
            self._bar_grid.membership is None
            or inst in reference_instrument_ids
            or self._bar_grid.membership.is_member(inst, ts.date())
        )

    def _trails_at(
        self,
        ts: datetime,
        all_bars: Dict[str, List[Bar]],
        reference_instrument_ids: frozenset[str],
        stale_drop_counts: Dict[str, int],
    ) -> Dict[str, Dict[str, List[Bar]]]:
        """Each instrument's trailing bars as of ``ts``; counts real mid-history staleness."""
        bridge_limited = self._bar_grid.market_calendar is MarketCalendar.CONTINUOUS
        bars_at_ts: Dict[str, Dict[str, List[Bar]]] = {}
        panel_delta = self._bar_grid.bar_delta
        for inst, bars in all_bars.items():
            if not self._shown_at(inst, ts, reference_instrument_ids):
                continue
            frequency = self._frequencies[inst]
            bar_delta = self._bar_deltas[inst]
            # Row ``ts`` is decided at the close of the panel bar stamped ``ts``; an off-grid
            # reference shows only the bars sealed by then (no lookahead).
            trail = (
                fresh_trail(bars, ts, self._lookback)
                if frequency == self._frequency
                else sealed_trail(bars, ts + panel_delta, bar_delta, self._lookback)
            )
            if bridge_limited:
                trail = contiguous_suffix(trail, bar_delta, BAR_EVAL_CARRY_MAX_GAP_BARS)
            if trail:
                bars_at_ts[inst] = {frequency: trail}
            elif bars and bars[0].timestamp <= ts:
                # Real staleness: this instrument HAD history as of `ts`
                # (its earliest bar is at-or-before `ts`) but no bar lands
                # exactly at `ts` — a gap, not a not-yet-listed instrument.
                stale_drop_counts[inst] = stale_drop_counts.get(inst, 0) + 1
        return bars_at_ts

    def _compute_scores(
        self,
        ts: datetime,
        bars_at_ts: Dict[str, Dict[str, List[Bar]]],
        reference_instrument_ids: frozenset[str],
        basket_client: Optional[BasketClient],
    ) -> Dict[str, Dict[str, float]]:
        # LegacyFrequencyKwargContext, not SimpleBarContext: stored alpha
        # source compiled with the older signature still passes `frequency=` and is
        # content-addressed, so it cannot be rewritten in place. It reaches
        # here without passing the call-signature validator gate (compute_eval_
        # dispatch skips the smoke check when an alpha_source_ref is
        # present), so this boundary is where the legacy call shape has to
        # be met. The subclass cross-checks the literal against the
        # provisioned frequency and discards it only when they agree — it
        # never lets the literal select bars. Newly authored source is
        # unaffected: it still fails at the validator's TypeError.
        context = LegacyFrequencyKwargContext(
            timestamp=ts,
            bars=bars_at_ts,
            basket_client=basket_client,
            reference_instrument_ids=reference_instrument_ids,
        )
        return self._family.compute(context)

    def _no_scores_result(
        self, facts: AlphaIcRunFacts, starved_by_data: List[str]
    ) -> Dict[str, object]:
        if facts.n_evaluation_timestamps >= MIN_TIMESTAMPS and not starved_by_data:
            # Every score instrument carried enough bars and the grid was
            # wide enough, yet compute() scored nothing at any timestamp, so
            # the data is not the cause. Raise ONLY when a concrete
            # declaration defect can be named from the family's own source.
            # A legitimately sparse or event-gated family may correctly
            # score nothing, and the agent repairs from this error -- so an
            # undiagnosable case falls back to the pre-existing null result
            # rather than asserting a fault that was never established.
            message = _no_scores_message(
                family=self._family,
                lookback=ResolvedLookback(bars=self._lookback, source=self._lookback_source),
                replay_frequency=self._frequency,
                panel=PanelCounts(
                    n_instruments=len(facts.score_instrument_ids),
                    n_evaluation_timestamps=facts.n_evaluation_timestamps,
                    n_bars_per_instrument=facts.n_bars_per_instrument,
                ),
            )
            if message is not None:
                raise AlphaIcNoScoresError(message)
        return {
            **facts.null_result,
            **facts.skip_fields,
            "ic_evidence_status": (
                IcEvidenceStatus.FAMILY_ABSTAINED.value
                if facts.ran_on_sufficient_data
                else IcEvidenceStatus.DATA_STARVED.value
            ),
            "n_bars_per_instrument": facts.n_bars_per_instrument,
            "panel_density": facts.panel_density,
            "n_evaluation_timestamps": facts.n_evaluation_timestamps,
        }

    def _measure(
        self,
        request: AlphaIcRunRequest,
        signal_df: pd.DataFrame,
        loaded: AlphaIcLoadedBars,
        facts: AlphaIcRunFacts,
    ) -> Dict[str, object]:
        # The forward-return panel is the SCORE universe's, like signal_df and
        # all_ts. A data-only reference (a 24/7 BTC series under an equity score
        # universe) would otherwise add weekend rows to the union index, so
        # ``shift(-hz)`` and ``contiguous_forward_mask`` count reference rows
        # rather than sessions, mask nearly every row, and end
        # ``no_gate_horizon_ic`` with scores that did exist.
        close_df = pd.DataFrame(
            {inst: loaded.closes[inst] for inst in facts.score_instrument_ids}
        ).sort_index()

        # Diagnostic only, gates nothing. Without it a wrong or
        # stale exchange calendar is invisible -- rows simply stop qualifying
        # and the IC looks like a weak alpha rather than a broken grid.
        n_offgrid_timestamps = offgrid_timestamp_count(close_df.index, self._bar_grid)
        if n_offgrid_timestamps:
            logger.warning(
                "alpha_ic_runner_offgrid_timestamps",
                extra={
                    "n_offgrid_timestamps": n_offgrid_timestamps,
                    "market_calendar": self._bar_grid.market_calendar.value,
                },
            )
        facts = replace(facts, n_offgrid_timestamps=n_offgrid_timestamps)
        summary = self._summarize(request, signal_df, close_df)
        if summary.raw_ic_by_horizon[request.gate_horizon_bars] is None:
            usability = self._measure_usability(request, facts, signal_df, close_df)
            fields = _gate_missing_fields(request, facts, usability, summary)
            selected_signal_df = signal_df
        else:
            selected_signal_df = (
                -signal_df if facts.selected_transform == SIGNAL_TRANSFORM_NEGATE else signal_df
            )
            fields = _success_fields(request, facts, selected_signal_df, close_df, summary)
        if request.return_data:
            fields["signal_df"] = selected_signal_df
            fields["close_df"] = close_df
            fields["volume_df"] = pd.DataFrame(
                {inst: loaded.volumes[inst] for inst in facts.score_instrument_ids}
            ).sort_index()
        return fields

    def _summarize(
        self, request: AlphaIcRunRequest, signal_df: pd.DataFrame, close_df: pd.DataFrame
    ) -> AlphaIcHorizonSummary:
        horizon_bars_list = list(request.horizon_bars_list)
        (
            raw_ic_by_horizon,
            raw_ir_by_horizon,
            raw_ic_std_by_horizon,
            n_obs_by_horizon,
            raw_gap_dropped,
        ) = _compute_ic_summary(
            signal_df,
            close_df,
            horizon_bars_list,
            self._bar_grid,
            request.target_by_horizon,
        )
        # Negating the signal flips IC signs but leaves the valid (non-NaN)
        # cross-sectional mask untouched, so the per-horizon observation counts
        # are identical to the raw pass — compute once and reuse. The IC std is
        # reused on the same grounds and one stronger: std(-x) == std(x)
        # exactly, so the flipped pass cannot produce a different dispersion.
        (
            flipped_ic_by_horizon,
            flipped_ir_by_horizon,
            _,
            _,
            flipped_gap_dropped,
        ) = _compute_ic_summary(
            -signal_df,
            close_df,
            horizon_bars_list,
            self._bar_grid,
            request.target_by_horizon,
        )
        if raw_gap_dropped or flipped_gap_dropped:
            logger.warning(
                "alpha_ic_runner_forward_return_gap_dropped",
                extra={"horizon_bars_list": horizon_bars_list},
            )
        return AlphaIcHorizonSummary(
            raw_ic_by_horizon=raw_ic_by_horizon,
            raw_ir_by_horizon=raw_ir_by_horizon,
            raw_ic_std_by_horizon=raw_ic_std_by_horizon,
            n_obs_by_horizon=n_obs_by_horizon,
            flipped_ic_by_horizon=flipped_ic_by_horizon,
            flipped_ir_by_horizon=flipped_ir_by_horizon,
        )

    def _measure_usability(
        self,
        request: AlphaIcRunRequest,
        facts: AlphaIcRunFacts,
        signal_df: pd.DataFrame,
        close_df: pd.DataFrame,
    ) -> ScoreUsability:
        gate = request.gate_horizon_bars
        fwd_gate, _ = _forward_returns(
            close_df,
            gate,
            self._bar_grid,
            list(request.horizon_bars_list),
            request.target_by_horizon,
        )
        usability = measure_score_usability(
            signal_df,
            fwd_gate,
            n_score_instruments=len(facts.score_instrument_ids),
            min_scores_per_row=facts.min_instruments_per_timestamp,
            gate_horizon_bars=gate,
        )
        logger.warning(
            "alpha_ic_runner_no_gate_horizon_ic",
            extra={"score_usability": usability.to_dict(), "diagnosis": usability.message()},
        )
        return usability

"""Reusable alpha metric sessions."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Mapping, Protocol, cast, runtime_checkable

import numpy as np
import pandas as pd

from rivus.core.infra.code_process_hook import require_user_code_process
from rivus.core.infra.storage.block_field import optional_stored_text
from rivus.core.research.analysis.rank import spearman_correlation
from rivus.core.research.features.alpha.brain_sim import (
    SimMode,
    SimSettings,
    book_return_series_for_horizon,
    build_target_weights,
    compute_alpha_sim_metrics_by_horizon,
    compute_alpha_sim_metrics_by_horizon_chunked,
)
from rivus.core.research.features.alpha.freshness import contiguous_forward_mask
from rivus.core.research.features.alpha.ic_runner import _compute_ic_summary
from rivus.core.research.features.alpha.types import MetricGeneration
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.research.features.field.chunked_panel import (
    ChunkedPanel,
    ChunkedPanels,
    backward_block,
    forward_block,
)
from rivus.core.research.features.field.ic_measurement import (
    IcSummary,
    chunked_ic_summary,
)
from rivus.core.research.features.types import MetricSessionWindow
from rivus.core.research.residual_book import (
    RESIDUAL_BOOK_FIELDS,
    flatten_sim_block_to_residual_book,
    sim_block_for_horizon,
)


@dataclass(frozen=True)
class AlphaMetricSession:
    """Immutable inputs for one alpha metric calculation window."""

    period: str
    start: datetime
    end: datetime
    signal_df: pd.DataFrame
    close_df: pd.DataFrame
    horizon_bars_list: tuple[int, ...]
    gate_horizon_bars: int
    signal_transform: str | None
    bar_grid: BarGrid
    # Optional because an older runner result carries no volume panel.
    # A metric that needs it must report absence, never substitute a proxy.
    volume_df: pd.DataFrame | None = None
    # Fields the criteria block asked to compute. None = all.
    requested_fields: frozenset[str] | None = None
    # Chunked panels from FieldIcEvaluator: when present, built-in metrics stay chunked
    # without materialising dense (timestamps x instruments) frames.
    signal_panel: ChunkedPanel | None = None
    close_panel: ChunkedPanel | None = None


@runtime_checkable
class AlphaMetric(Protocol):
    """Interface implemented by built-in and user-submitted alpha metrics."""

    @property
    def metric_name(self) -> str:
        """Stable metric identifier."""

    def compute(self, session: AlphaMetricSession) -> dict[str, object]:
        """Return JSON-serializable metric values for ``session``."""


@runtime_checkable
class _ArrayScalar(Protocol):
    """A numpy or pandas scalar holder."""

    def item(self) -> object: ...


def json_safe_metric(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): json_safe_metric(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe_metric(v) for v in value]
    if isinstance(value, tuple):
        return [json_safe_metric(v) for v in value]
    if isinstance(value, _ArrayScalar):
        return value.item()
    return value


def has_metric_value(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, dict):
        return any(has_metric_value(v) for v in value.values())
    if isinstance(value, list):
        return any(has_metric_value(v) for v in value)
    return True


def _json_safe_mapping(values: dict[str, Any]) -> dict[str, object]:
    return {str(k): json_safe_metric(v) for k, v in values.items()}


#: Fewest measured horizons for which "fraction of horizons with a positive IC"
#: is a statistic rather than a restatement of one IC's sign. At n=1 the only
#: possible values are 0.0 and 1.0 — i.e. ``sign(ic)`` wearing a ratio's
#: name — and a consumer reading 1.0 cannot tell it from a genuine 4-of-4.
#: Reached routinely since the diagnostic horizon curve became opt-in
#: (``DIAGNOSTIC_HORIZON_CURVE_CFG_KEY``): with it off the only horizon measured
#: is the declared gate horizon. It is also reachable with the curve ON, on a
#: panel where every horizon but one is unmeasurable, and that case was
#: fabricating the same number before the opt-in existed.
#:
#: Why 2 and not more, given that two horizons can only yield 0, 0.5 or 1?
#: Because the line being drawn is not "is this estimate precise" but "is this
#: metric a deterministic function of a number the row already carries". At n=1
#: the ratio IS ``sign(ic)`` — it adds literally nothing to a row that
#: already reports ``ic``, so publishing it invites a reader to treat one
#: fact as two. At n=2 it distinguishes three states (both positive, mixed, both
#: negative) that ``ic``'s sign does not determine, so it carries its own
#: information however coarse. Coarseness is the caller's problem to judge from
#: the curve beside it; redundancy disguised as a measurement is not judgeable
#: at all, which is why the floor sits exactly here. A higher floor would be a
#: precision policy, and this module does not own one.
MIN_HORIZONS_FOR_POSITIVE_IC_RATIO: int = 2


def positive_ic_ratio(ic_by_horizon: Mapping[int, float | None]) -> float | None:
    """Fraction of non-null horizon ICs that are positive, or None below 2 of them."""

    vals = [float(v) for v in ic_by_horizon.values() if v is not None]
    if len(vals) < MIN_HORIZONS_FOR_POSITIVE_IC_RATIO:
        return None
    return sum(1 for v in vals if v > 0.0) / len(vals)


# Minimum instruments in a cross-section before a residualisation is meaningful,
# expressed as names PER FITTED PARAMETER rather than as a bare count.
#
# A k-parameter fit on n names has an expected R² of k/(n-1) even when every
# factor is pure noise, so the floor has to move with k. The old bare `8` was
# written for three factors plus an intercept (k=4) and gives 4/7 ≈ 57% — the fit
# consumes more than half the cross-section before the signal is consulted. At
# 3 names per parameter the floor is 12 for k=4 and the noise-R² is 4/11 ≈ 36%.
#
# A bare constant could not stay correct once the factor set varies: SIZE is
# already dropped when no volume panel exists (k=3), and a wider declared factor
# set would silently inherit a floor calibrated for a narrower one.
_RESIDUAL_NAMES_PER_PARAMETER: int = 3

# Fingerprint fields, named so the recorded null distribution in
# `residual_ic_calibration` can assert it was measured against THIS estimator.
# `size` is dropped at runtime when no volume panel exists; the reported
# `factor_names_used` remains the authority on what a given number used.
RESIDUAL_FACTORS: Final[tuple[str, ...]] = ("beta", "momentum", "size")
RESIDUAL_BENCHMARK: Final[str] = "leave_one_out_equal_weight"


def min_instruments_for_residual(n_factors: int) -> int:
    """Names required before residualising against ``n_factors`` plus an intercept."""
    return _RESIDUAL_NAMES_PER_PARAMETER * (n_factors + 1)


# Trailing windows for the three factors. All deliberately NOT configurable per
# alpha: the neutralisation target must be a property of the UNIVERSE, not of the
# alpha being judged, or two alphas would be residualised against different
# benchmarks and their residual ICs would not be comparable.
#
# They are SEPARATE constants because the three quantities are different kinds of
# thing on different timescales, and collapsing them into one number broke the
# metric: a short beta window estimates beta so badly that a pure market-beta bet
# scores a non-zero residual IC.
#
# BETA is an estimation problem, but LONGER IS NOT MONOTONICALLY BETTER: the
# window is consumed from the evaluation panel itself (AlphaIcRunner builds
# close_df from eval_bars only, with no pre-start warmup), so a long window spends
# the sample the residual IC is averaged over, and under drifting beta it is stale.
# No fixed window closes the leak, so the acceptance bound comes from a recorded
# null calibration (`residual_ic_calibration.py`), not a hand-picked constant. That
# calibration is on synthetic data only.
#
# MOMENTUM is a signal definition, not an estimate; a multi-week crypto momentum
# factor is the conventional horizon and does not improve by lengthening. SIZE is
# slow-moving and only needs enough bars to average out one volume spike.
_BETA_LOOKBACK_BARS: int = 120
_MOMENTUM_LOOKBACK_BARS: int = 24
_SIZE_LOOKBACK_BARS: int = 24


def leave_one_out_benchmark(
    returns: pd.DataFrame, pool: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Equal-weight benchmark per instrument EXCLUDING itself, so neutralising does not
    delete the instrument's own signal (most for the largest names).
    """
    return _leave_one_out_benchmark_with_zeros(returns, pool, extra_zero_count=0)


def _leave_one_out_benchmark_with_zeros(
    returns: pd.DataFrame,
    pool: pd.DataFrame | None,
    extra_zero_count: pd.Series | int,
) -> pd.DataFrame:
    """``leave_one_out_benchmark`` plus ``extra_zero_count`` off-block constant-0.0 pool names."""
    # Per-timestamp, not a constant: instruments enter and leave the cross-section,
    # and a fixed divisor would silently mis-weight the tail.
    # ``pool`` is the part of ``returns`` a benchmark may average (an index's members); a name
    # outside it is still benchmarked against it.
    averaged = returns if pool is None else pool
    pool_count = averaged.count(axis=1) + extra_zero_count
    n_others = (-averaged.notna().astype(int)).add(pool_count, axis=0)
    others = (-averaged.fillna(0.0)).add(averaged.sum(axis=1), axis=0).div(n_others)
    # No "others" to average means no benchmark.
    return others.where(returns.notna() & (n_others > 0))


# The session panels are whole-window (timestamps x every instrument), mostly NaN when contracts
# are short-lived, and a statistic over them copies them many times (257 NBA instruments at 15s:
# 5.8 GB). IC and residual IC only read a row plus its trailing and forward rows, so they run on
# one block of rows at a time.
_BLOCK_ROWS: Final[int] = 5_760


def _ic_summary(
    signal_df: pd.DataFrame,
    close_df: pd.DataFrame,
    horizon_bars_list: tuple[int, ...],
    bar_grid: BarGrid,
) -> IcSummary:
    """``_compute_ic_summary`` with each block carrying only the instruments alive in it."""
    # One scored instrument is a whole-window time-series IC, which cannot be blocked.
    if len(signal_df) <= _BLOCK_ROWS or signal_df.notna().any().sum() <= 1:
        return _compute_ic_summary(signal_df, close_df, horizon_bars_list, bar_grid)
    cuts = signal_df.index.union(close_df.index)[::_BLOCK_ROWS]

    def blocked(frame: pd.DataFrame) -> ChunkedPanel:
        edges = [*frame.index.searchsorted(cuts), len(frame)]
        return ChunkedPanel(
            tuple(
                frame.iloc[a:b].dropna(axis=1, how="all")
                for a, b in zip(edges[:-1], edges[1:], strict=True)
            )
        )

    return chunked_ic_summary(
        ChunkedPanels(blocked(signal_df), blocked(close_df)), horizon_bars_list, bar_grid, None
    )


@dataclass(frozen=True)
class _ResidualBlock:
    """One block's signal rows and the close rows (with warm-up and forward) they read."""

    signal: pd.DataFrame
    close: pd.DataFrame
    filled_close: pd.DataFrame
    volume: pd.DataFrame | None
    precomputed_returns: pd.DataFrame | None = None
    extra_zero_bench_count: pd.Series | int = 0


def _last_finite_per_column(frame: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    if not len(frame):
        return out
    for col in frame.columns:
        series = frame[col]
        last_idx = series.last_valid_index()
        if last_idx is not None:
            val = float(series.loc[last_idx])
            if np.isfinite(val):
                out[str(col)] = val
    return out


def _prior_closes_before(
    chunks: tuple[pd.DataFrame, ...],
    chunk_last_closes: list[dict[str, float]],
    chunk_idx: int,
    window_start_ts: pd.Timestamp,
) -> dict[str, float]:
    """Last finite close strictly before ``window_start_ts`` for every instrument."""
    prior: dict[str, float] = {}
    for prev_idx in range(chunk_idx):
        prev = chunks[prev_idx]
        if not len(prev):
            continue
        if pd.Timestamp(prev.index[-1]) < window_start_ts:
            prior.update(chunk_last_closes[prev_idx])
        elif pd.Timestamp(prev.index[0]) < window_start_ts:
            prior.update(_last_finite_per_column(prev.loc[prev.index < window_start_ts]))
    return prior


def _ended_bench_count(
    ended_cols: list[str], index: pd.Index, bar_grid: BarGrid
) -> pd.Series | int:
    if not ended_cols:
        return 0
    membership = bar_grid.membership
    if membership is None:
        return len(ended_cols)
    dates = pd.DatetimeIndex(index).date
    per_date: dict[object, int] = {}
    counts = np.empty(len(dates), dtype=np.int64)
    for pos, day in enumerate(dates):
        cached = per_date.get(day)
        if cached is None:
            cached = sum(1 for inst in ended_cols if membership.is_member(inst, day))
            per_date[day] = cached
        counts[pos] = cached
    return pd.Series(counts, index=index)


def _residual_ic_by_horizon_chunked(
    panels: ChunkedPanels,
    volume_df: pd.DataFrame | None,
    horizon_bars_list: tuple[int, ...],
    bar_grid: BarGrid,
) -> tuple[dict[int, float | None], tuple[str, ...]]:
    """:func:`_residual_ic_by_horizon` over chunked panels, exact parity without dense ffill."""
    warmup = max(_BETA_LOOKBACK_BARS, _MOMENTUM_LOOKBACK_BARS, _SIZE_LOOKBACK_BARS) + 1
    max_h = max(horizon_bars_list)
    close_chunks = panels.close.chunks
    chunk_last_closes = [_last_finite_per_column(chunk) for chunk in close_chunks]
    parts: dict[int, list[np.ndarray]] = {h: [] for h in horizon_bars_list}
    names: tuple[str, ...] = ()

    for idx, (sig_chunk, close_chunk) in enumerate(
        zip(panels.signal.chunks, close_chunks, strict=True)
    ):
        if not len(close_chunk) or not len(sig_chunk):
            continue
        back_frame, _ = backward_block(panels.close, idx, warmup)
        fwd_tail = forward_block(panels.close, idx, max_h).iloc[len(close_chunk) :]
        close_window = pd.concat([back_frame, fwd_tail]) if len(fwd_tail) else back_frame
        prior = _prior_closes_before(
            close_chunks, chunk_last_closes, idx, pd.Timestamp(close_window.index[0])
        )
        if prior:
            seed_vals = {
                col: prior[str(col)] if str(col) in prior else np.nan
                for col in close_window.columns
            }
            seed_row = pd.DataFrame([seed_vals], columns=close_window.columns)
            seeded = pd.concat([seed_row, close_window.reset_index(drop=True)], ignore_index=True)
            seeded_filled = seeded.ffill()
            seeded_returns = seeded_filled.pct_change(fill_method=None)
            filled_window = seeded_filled.iloc[1:].set_axis(close_window.index, axis=0)
            returns_window = seeded_returns.iloc[1:].set_axis(close_window.index, axis=0)
            window_col_set = set(map(str, close_window.columns))
            ended_cols = [
                col for col, val in prior.items() if col not in window_col_set and val != 0.0
            ]
            extra_zeros = _ended_bench_count(ended_cols, close_window.index, bar_grid)
        else:
            filled_window = close_window.ffill()
            returns_window = None
            extra_zeros = 0

        sig_in_chunk = sig_chunk[sig_chunk.index.isin(close_chunk.index)]
        block = _ResidualBlock(
            signal=sig_in_chunk,
            close=close_window,
            filled_close=filled_window,
            volume=(
                None
                if volume_df is None
                else volume_df.loc[close_window.index.min() : close_window.index.max()]
            ),
            precomputed_returns=returns_window,
            extra_zero_bench_count=extra_zeros,
        )
        ics, names = _residual_ics(block, horizon_bars_list, bar_grid)
        for h, block_ics in ics.items():
            parts[h].append(block_ics)

    joined = {h: np.concatenate(blocks) if blocks else np.empty(0) for h, blocks in parts.items()}
    return {h: float(np.mean(v)) if v.size else None for h, v in joined.items()}, names


def _residual_ic_by_horizon(
    signal_df: pd.DataFrame,
    close_df: pd.DataFrame,
    volume_df: pd.DataFrame | None,
    horizon_bars_list: tuple[int, ...],
    bar_grid: BarGrid,
) -> tuple[dict[int, float | None], tuple[str, ...]]:
    """Per-horizon IC against factor-neutral forward returns, with the factor names used
    (SIZE drops without a volume panel). A horizon with too few instruments is ``None``,
    never 0.0.
    """
    # Carried once over the whole window, so a block's returns see the same last close.
    filled = close_df.ffill()
    warmup = max(_BETA_LOOKBACK_BARS, _MOMENTUM_LOOKBACK_BARS, _SIZE_LOOKBACK_BARS) + 1
    parts: dict[int, list[np.ndarray]] = {h: [] for h in horizon_bars_list}
    names: tuple[str, ...] = ()
    for first in range(0, max(len(close_df), 1), _BLOCK_ROWS):
        window = slice(max(first - warmup, 0), first + _BLOCK_ROWS + max(horizon_bars_list))
        closes = close_df.iloc[window]
        block = _ResidualBlock(
            signal=signal_df[signal_df.index.isin(close_df.index[first : first + _BLOCK_ROWS])],
            close=closes,
            filled_close=filled.iloc[window],
            volume=None
            if volume_df is None
            else volume_df.loc[closes.index.min() : closes.index.max()],
        )
        ics, names = _residual_ics(block, horizon_bars_list, bar_grid)
        for h, block_ics in ics.items():
            parts[h].append(block_ics)
    joined = {h: np.concatenate(blocks) for h, blocks in parts.items()}
    return {h: float(np.mean(v)) if v.size else None for h, v in joined.items()}, names


def _residual_ics(
    block: _ResidualBlock,
    horizon_bars_list: tuple[int, ...],
    bar_grid: BarGrid,
) -> tuple[dict[int, np.ndarray], tuple[str, ...]]:
    """Residual IC of each timestamp of the block's signal rows, per horizon."""
    signal_df, close_df, volume_df = block.signal, block.close, block.volume
    filled_close_df = block.filled_close
    returns = (
        block.precomputed_returns
        if block.precomputed_returns is not None
        else filled_close_df.pct_change(fill_method=None)
    )
    fwd_by_h = {
        h: bar_grid.members_only(close_df.shift(-h) / close_df - 1.0) for h in horizon_bars_list
    }

    # Factor panels, all trailing-only so no future information enters a factor.
    #
    # LEAVE-ONE-OUT benchmark: instrument i is residualised against the equal-weight
    # mean of the OTHER instruments, never against a basket containing itself. A
    # shared equal-weight mean makes each coin 1/n of the thing it is neutralised
    # against, which deletes part of its own signal before the IC is taken — and
    # deletes MORE of it the more concentrated the benchmark is. Measured on the
    # adversarial drifting-beta panel, the zero-information beta probe leaks 0.0337
    # against a shared equal-weight mean, 0.0286 leave-one-out, and 0.0618 against
    # mean(BTC, ETH) — where a BTC alpha is scored against a benchmark that is half
    # BTC. Power on a genuine idiosyncratic signal is unchanged to four decimals.
    #
    loo_bench = _leave_one_out_benchmark_with_zeros(
        returns, bar_grid.members_only(returns), block.extra_zero_bench_count
    )

    # Elementwise rolling beta of each instrument on ITS OWN benchmark column.
    # Written from rolling means rather than DataFrame.rolling().cov(other) so it
    # stays a vectorised whole-panel operation instead of a per-instrument loop;
    # the ddof cancels between numerator and denominator, so the ratio is the same
    # estimator as before, only against a per-instrument benchmark.
    def _roll_mean(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.rolling(_BETA_LOOKBACK_BARS).mean()

    bench_mean = _roll_mean(loo_bench)
    cov = _roll_mean(returns * loo_bench) - _roll_mean(returns) * bench_mean
    var = _roll_mean(loo_bench**2) - bench_mean**2
    beta = cov / var
    momentum = filled_close_df.pct_change(_MOMENTUM_LOOKBACK_BARS, fill_method=None)
    factor_panels: dict[str, pd.DataFrame] = {"beta": beta, "momentum": momentum}
    if volume_df is not None:
        # Dollar volume, log-scaled: raw notional spans orders of magnitude across
        # a crypto cross-section, so an unlogged column would let one instrument
        # dominate the fit.
        factor_panels["size"] = np.log1p((volume_df * close_df).rolling(_SIZE_LOOKBACK_BARS).mean())
    factor_names = tuple(factor_panels)

    # The per-timestamp DataFrame this used to build unioned the Series indices,
    # so an instrument present in only one panel appeared as an all-NaN row and
    # was dropped. Reindexing every panel onto the union reproduces that exactly.
    columns = signal_df.columns.union(close_df.columns)
    for panel in factor_panels.values():
        columns = columns.union(panel.columns)

    out: dict[int, np.ndarray] = {}
    for h, fwd in fwd_by_h.items():
        # The same filter _compute_ic_summary applies to
        # the raw IC. Without it a forward return spanning a session gap — a
        # weekend on a calendar-bound worldview — enters the regression as though
        # it were a valid single-horizon observation, while peak_ic correctly
        # excludes it. The two numbers are only comparable ("how much of this IC
        # survives neutralisation") when they are computed over the same rows.
        # A no-op for continuous crypto grids, which is why it went unnoticed.
        valid = contiguous_forward_mask(close_df.index, h, bar_grid)
        index = signal_df.index[signal_df.index.isin(close_df.index[valid])]
        score = signal_df.reindex(index=index, columns=columns)
        fwd_at = fwd.reindex(index=index, columns=columns)

        # Every factor panel is derived above from `close_df` (and, for size, from
        # `volume_df * close_df`, whose index is a union and so a superset), and
        # `index` is a subset of `close_df.index` — so the parameter count, and
        # with it the names floor, is fixed for the whole call. The old loop
        # re-derived it per timestamp from a membership test that could not fail.
        # Stated as a check rather than as a comment: if a panel ever stops
        # covering the grid the floor would silently change, and a wrong floor is
        # not a visible failure.
        for panel in factor_panels.values():
            if not index.isin(panel.index).all():
                raise ValueError("factor panel does not cover the evaluated bar grid")

        ics = _residual_ic_block(
            score,
            fwd_at,
            [factor_panels[n].reindex(index=index, columns=columns) for n in factor_names],
        )
        out[h] = ics
    return out, factor_names


def _finite(frame: pd.DataFrame) -> pd.DataFrame:
    """``replace([inf, -inf], nan)`` on a float panel, as the old frame did."""
    return frame.replace([np.inf, -np.inf], np.nan)


def _residual_ic_block(
    score: pd.DataFrame,
    fwd: pd.DataFrame,
    factors: list[pd.DataFrame],
) -> np.ndarray:
    """Residual IC of every timestamp supporting a regression, computed over the whole panel
    (per-timestamp pandas/scipy calls were the cost). Unordered; callers take the mean.
    """
    score, fwd = _finite(score), _finite(fwd)
    factors = [_finite(f) for f in factors]
    keep = score.notna() & fwd.notna()
    for factor in factors:
        keep &= factor.notna()
    n_names = keep.sum(axis=1).to_numpy()
    # The floor moves with the number of factors actually fitted, so it can only
    # be applied once the block's factor set is known.
    enough = n_names >= min_instruments_for_residual(len(factors))
    if not enough.any():
        return np.empty(0)
    keep, n_names = keep.loc[enough], n_names[enough]
    score, fwd = score.loc[enough], fwd.loc[enough]

    # Rank-transform the factors before fitting: OLS on raw crypto factor levels
    # is dominated by outliers, and the IC we compare against is itself a rank
    # statistic. Ranks are taken over the SURVIVING names only, as the old
    # `frame[present].rank()` did after its dropna.
    n_ts, n_inst, n_params = len(score), len(score.columns), len(factors) + 1
    design = np.zeros((n_ts, n_inst, n_params))
    design[:, :, 0] = keep.to_numpy()
    for j, factor in enumerate(factors, start=1):
        design[:, :, j] = factor.loc[enough].where(keep).rank(axis=1).fillna(0.0).to_numpy()
    y = fwd.where(keep).fillna(0.0).to_numpy()
    # Excluded names are an all-zero design row against y=0: they contribute
    # nothing to the normal equations and nothing to the residual, so the fit is
    # the fit on the surviving names alone.

    # SVD, not a normal-equation solve: two crypto factors are routinely
    # near-collinear (large caps are also low-beta), and the minimum-norm
    # least-squares residual is well defined there instead of raising on a
    # singular matrix. This is what `lstsq(..., rcond=None)` did per timestamp —
    # same rank cutoff, batched over the block. The residual is the same for
    # every least-squares solution, so only the retained column space matters.
    left, singular, _ = np.linalg.svd(design, full_matrices=False)
    cutoff = np.maximum(n_names[:, None], n_params) * np.finfo(np.float64).eps * singular[:, :1]
    left = np.where((singular > cutoff)[:, None, :], left, 0.0)
    resid = y - np.einsum("tij,tj->ti", left, np.einsum("tij,ti->tj", left, y))

    # A perfectly fitted cross-section has no residual to correlate against.
    alive = ~np.all(np.abs(resid) <= 1e-8, axis=1)
    if not alive.any():
        return np.empty(0)
    keep_alive = keep.loc[alive]
    resid_ranks = (
        pd.DataFrame(resid[alive], index=keep_alive.index, columns=keep_alive.columns)
        .where(keep_alive)
        .rank(axis=1)
        .to_numpy()
    )
    score_ranks = score.loc[alive].where(keep_alive).rank(axis=1).to_numpy()
    # Spearman IC = Pearson correlation of the two rank vectors, which is what
    # `spearmanr(...).statistic` returns; NaN entries are the excluded names.
    a = score_ranks - np.nanmean(score_ranks, axis=1, keepdims=True)
    b = resid_ranks - np.nanmean(resid_ranks, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        ic = np.nansum(a * b, axis=1) / np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
    # A constant score or a constant residual makes the correlation undefined;
    # scipy returned NaN there and the timestamp was dropped.
    return ic[np.isfinite(ic)]


# Minimum TIME-SERIES observations (bars over the whole eval window) before the
# book-level factor-exposure statistic is meaningful. This is a bars-over-time
# floor, NOT the cross-sectional names-per-parameter floor:
# _RESIDUAL_NAMES_PER_PARAMETER / min_instruments_for_residual answer a
# different question (how many INSTRUMENTS per fitted parameter in ONE
# cross-section) and must not be reused here.
#
# 200 is MEASURED, replacing an unvalidated 30. The
# minimum-observations sweep in scripts/calibrate_book_factor_exposure_null.py
# scored a pure-idiosyncratic book — one whose true exposure is ~0 — at every
# sample length, over 10 seeds and both DGPs:
#
#   N=30   |value| mean 0.14, sd 0.09-0.15, max 0.38
#   N=100  |value| mean 0.04-0.08, sd 0.03-0.07, max 0.21
#   N=200  |value| mean 0.043-0.047, sd 0.03, max 0.13
#   N=900  |value| mean 0.018-0.029, sd 0.02, max 0.08
#
# At 30 bars the statistic's own null is five times its full-sample null and its
# across-seed spread is larger than the number itself: a reported 0.25 at that
# length is indistinguishable from a zero-exposure book. It stabilises by 200,
# where the null mean stops moving with N. Raising the floor makes a short window
# report None (absent) instead of a number nobody should read.
#
# Consequence if this field is ever gated: `None` classifies as `evaluating`, not
# `rejected` (rivus/application/research/alpha/criteria.py), so a higher floor silently PARKS
# short-window alphas rather than rejecting them. That is the correct trade for a
# statistic that is noise below the floor, and it is currently moot
# found the metric not viable as a gate, so nothing reads this field to decide
# anything.
_BOOK_FACTOR_EXPOSURE_MIN_OBSERVATIONS: Final[int] = 200


def _book_factor_exposure_ic_by_horizon(
    signal_df: pd.DataFrame,
    close_df: pd.DataFrame,
    horizon_bars_list: tuple[int, ...],
    bar_grid: BarGrid,
) -> dict[int, float | None]:
    """Portfolio-level factor-exposure diagnostic: correlation of the BRAIN_WEIGHTED book return
    (same as ``sim_by_horizon``) with the ``leave_one_out_benchmark()`` of the SAME forward
    H-bar return, rebuilt per horizon, collapsed by row mean (identical to the equal-weight
    cross-sectional mean).

    A correlation, not a beta: invariant to ``DEFAULT_SIM_GROSS_EXPOSURE`` and on the [-1, 1]
    scale of other ``*_ic`` fields. VISIBILITY only: no gate in
    ``rivus.application.research.alpha.criteria`` reads it (gate wiring needs human sign-off).
    """

    weight_df, _, _ = build_target_weights(
        signal_df,
        sim_mode=SimMode.BRAIN_WEIGHTED,
        gross_exposure=DEFAULT_SIM_GROSS_EXPOSURE,
        n_long=None,
        n_short=None,
    )

    out: dict[int, float | None] = {}
    for h in horizon_bars_list:
        book_return = book_return_series_for_horizon(weight_df, close_df, h, bar_grid)
        forward_returns = (close_df.shift(-h) / close_df - 1.0).replace([np.inf, -np.inf], np.nan)
        market_series = leave_one_out_benchmark(bar_grid.members_only(forward_returns)).mean(axis=1)
        frame = (
            pd.DataFrame({"book": book_return, "bench": market_series})
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        if len(frame) < _BOOK_FACTOR_EXPOSURE_MIN_OBSERVATIONS:
            out[h] = None
            continue
        ic = spearman_correlation(
            frame["book"].to_numpy(dtype=np.float64),
            frame["bench"].to_numpy(dtype=np.float64),
        )
        out[h] = ic if np.isfinite(ic) else None
    return out


def _book_factor_exposure_ic_by_horizon_chunked(
    panels: ChunkedPanels,
    horizon_bars_list: tuple[int, ...],
    bar_grid: BarGrid,
) -> dict[int, float | None]:
    """:func:`_book_factor_exposure_ic_by_horizon` over chunked panels, exact parity."""
    out: dict[int, float | None] = {}
    for h in horizon_bars_list:
        book_parts: list[pd.Series] = []
        bench_parts: list[pd.Series] = []
        for idx, (sig, close_rows) in enumerate(
            zip(panels.signal.chunks, panels.close.chunks, strict=True)
        ):
            if not len(close_rows):
                continue
            close_block = forward_block(panels.close, idx, h)
            fwd_full = (close_block.shift(-h) / close_block - 1.0).replace(
                [np.inf, -np.inf], np.nan
            )
            fwd_chunk = fwd_full.iloc[: len(close_rows)]
            market_chunk = leave_one_out_benchmark(bar_grid.members_only(fwd_chunk)).mean(axis=1)
            bench_parts.append(market_chunk)
            if not len(sig):
                continue
            w_chunk, _, _ = build_target_weights(
                sig,
                sim_mode=SimMode.BRAIN_WEIGHTED,
                gross_exposure=DEFAULT_SIM_GROSS_EXPOSURE,
                n_long=None,
                n_short=None,
            )
            sig_tail_idx = forward_block(panels.signal, idx, h).index
            mask = contiguous_forward_mask(sig_tail_idx, h, bar_grid)[: len(w_chunk)]
            fwd_for_w = fwd_chunk.reindex(index=w_chunk.index, columns=w_chunk.columns)
            held = w_chunk.ne(0.0)
            missing_held = (held & fwd_for_w.isna()).any(axis=1).to_numpy()
            incomplete = w_chunk.isna().any(axis=1).to_numpy()
            period_ret = (w_chunk * fwd_for_w).sum(axis=1, min_count=1)
            book_parts.append(period_ret.mask((~mask) | missing_held | incomplete, other=np.nan))

        book_series = pd.concat(book_parts) if book_parts else pd.Series(dtype=np.float64)
        bench_series = pd.concat(bench_parts) if bench_parts else pd.Series(dtype=np.float64)
        frame = (
            pd.DataFrame({"book": book_series, "bench": bench_series})
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        if len(frame) < _BOOK_FACTOR_EXPOSURE_MIN_OBSERVATIONS:
            out[h] = None
            continue
        ic = spearman_correlation(
            frame["book"].to_numpy(dtype=np.float64),
            frame["bench"].to_numpy(dtype=np.float64),
        )
        out[h] = ic if np.isfinite(ic) else None
    return out


class BuiltinAlphaIcMetric:
    """Rivus default IC/IR/residual metric, implemented through the user metric API."""

    @property
    def metric_name(self) -> str:
        return "rivus_builtin_ic"

    def compute(self, session: AlphaMetricSession) -> dict[str, object]:
        chunked_panels = (
            ChunkedPanels(session.signal_panel, session.close_panel)
            if session.signal_panel is not None and session.close_panel is not None
            else None
        )
        if chunked_panels is not None:
            (
                ic_by_horizon,
                ir_by_horizon,
                ic_std_by_horizon,
                n_obs_by_horizon,
                _,
            ) = chunked_ic_summary(
                chunked_panels, session.horizon_bars_list, session.bar_grid, None
            )
        else:
            (
                ic_by_horizon,
                ir_by_horizon,
                ic_std_by_horizon,
                n_obs_by_horizon,
                _,
            ) = _ic_summary(
                session.signal_df,
                session.close_df,
                session.horizon_bars_list,
                session.bar_grid,
            )
        residual_ic_by_horizon: dict[int, float | None]
        factor_names: tuple[str, ...]
        requested = session.requested_fields
        need_residual_ic = requested is None or bool(
            requested & {"residual_ic", "is_residual_ic", "oos_residual_ic"}
        )
        if need_residual_ic:
            if chunked_panels is not None:
                residual_ic_by_horizon, factor_names = _residual_ic_by_horizon_chunked(
                    chunked_panels,
                    session.volume_df,
                    session.horizon_bars_list,
                    session.bar_grid,
                )
            else:
                residual_ic_by_horizon, factor_names = _residual_ic_by_horizon(
                    session.signal_df,
                    session.close_df,
                    session.volume_df,
                    session.horizon_bars_list,
                    session.bar_grid,
                )
        else:
            residual_ic_by_horizon, factor_names = (
                {h: None for h in session.horizon_bars_list},
                (),
            )
        # portfolio-level factor exposure, reported beside residual_ic
        # and never gated. Runs when unconstrained, when residual_ic is in
        # measure, or when the diagnostic name is requested explicitly.
        residual_ic_requested = requested is None or bool(
            requested & {"residual_ic", "is_residual_ic", "oos_residual_ic"}
        )
        need_book_exposure = residual_ic_requested or (
            requested is not None and "book_factor_exposure_ic" in requested
        )
        if need_book_exposure:
            if chunked_panels is not None:
                book_factor_exposure_ic_by_horizon = _book_factor_exposure_ic_by_horizon_chunked(
                    chunked_panels,
                    session.horizon_bars_list,
                    session.bar_grid,
                )
            else:
                book_factor_exposure_ic_by_horizon = _book_factor_exposure_ic_by_horizon(
                    session.signal_df,
                    session.close_df,
                    session.horizon_bars_list,
                    session.bar_grid,
                )
        else:
            book_factor_exposure_ic_by_horizon = {h: None for h in session.horizon_bars_list}
        # The reported metric is the declared horizon's, never the
        # curve's best. An unmeasurable declared horizon reports absence rather
        # than borrowing a neighbouring horizon's number.
        gate_hz = session.gate_horizon_bars
        if ic_by_horizon.get(gate_hz) is None:
            return {
                "ic": None,
                "peak_ir": None,
                "ic_std": None,
                "ic_horizon": gate_hz,
                "metric_generation": MetricGeneration.WORLDVIEW_HORIZON.value,
                "ic_n_observations": None,
                "ic_by_horizon": ic_by_horizon,
                "ir_by_horizon": ir_by_horizon,
                "ic_std_by_horizon": ic_std_by_horizon,
                "ic_n_observations_by_horizon": n_obs_by_horizon,
                "residual_ic": None,
                "residual_ic_by_horizon": residual_ic_by_horizon,
                "residual_ic_factors": list(factor_names),
                "book_factor_exposure_ic": None,
                "book_factor_exposure_ic_by_horizon": book_factor_exposure_ic_by_horizon,
                "positive_ic_ratio": None,
            }
        return {
            "ic": ic_by_horizon[gate_hz],
            "peak_ir": ir_by_horizon[gate_hz],
            # Reported at the same horizon as ic, for the same reason
            # residual_ic is below: the significance floor pairs this dispersion
            # with that IC, so they must describe one horizon.
            "ic_std": ic_std_by_horizon[gate_hz],
            "ic_horizon": gate_hz,
            "metric_generation": MetricGeneration.WORLDVIEW_HORIZON.value,
            "ic_n_observations": n_obs_by_horizon[gate_hz],
            "ic_by_horizon": ic_by_horizon,
            "ir_by_horizon": ir_by_horizon,
            "ic_std_by_horizon": ic_std_by_horizon,
            "ic_n_observations_by_horizon": n_obs_by_horizon,
            # A REAL factor-neutral IC, not raw peak IC under the residual
            # name. Reported at the SAME horizon as ic — which is
            # the worldview's DECLARED horizon by definition — rather than at its own best
            # horizon: taking a max over horizons would reintroduce the selection
            # bias the declared-horizon rule removes, and the pair is only interpretable — "how much
            # of this IC survives neutralisation" — when both describe one horizon.
            "residual_ic": residual_ic_by_horizon.get(gate_hz),
            "residual_ic_by_horizon": residual_ic_by_horizon,
            "residual_ic_factors": list(factor_names),
            "book_factor_exposure_ic": book_factor_exposure_ic_by_horizon.get(gate_hz),
            "book_factor_exposure_ic_by_horizon": book_factor_exposure_ic_by_horizon,
            "positive_ic_ratio": positive_ic_ratio(ic_by_horizon),
        }


class BuiltinAlphaCoverageMetric:
    """Simple bounded score-panel coverage metrics for a metric session."""

    @property
    def metric_name(self) -> str:
        return "rivus_builtin_coverage"

    def compute(self, session: AlphaMetricSession) -> dict[str, object]:
        if session.signal_panel is not None:
            panel = session.signal_panel
            if panel.empty:
                return {"timestamp_count": 0, "mean_instrument_count": 0.0, "density": 0.0}
            n_rows = panel.n_rows
            n_cols = len(panel.columns())
            timestamp_count = 0
            total_valid = 0
            for chunk in panel.chunks:
                if not len(chunk):
                    continue
                valid = chunk.notna()
                timestamp_count += int(valid.any(axis=1).sum())
                total_valid += int(valid.to_numpy().sum())
            return {
                "timestamp_count": timestamp_count,
                "mean_instrument_count": float(total_valid / n_rows) if n_rows else 0.0,
                "density": float(total_valid / (n_rows * n_cols)) if (n_rows and n_cols) else 0.0,
            }
        if session.signal_df.empty:
            return {"timestamp_count": 0, "mean_instrument_count": 0.0, "density": 0.0}
        valid = session.signal_df.notna()
        timestamp_count = int(valid.any(axis=1).sum())
        mean_instrument_count = float(valid.sum(axis=1).mean())
        density = float(np.asarray(valid, dtype=float).mean())
        return {
            "timestamp_count": timestamp_count,
            "mean_instrument_count": mean_instrument_count,
            "density": density,
        }


class BuiltinAlphaSimMetric:
    """BRAIN-style book simulation, published per horizon via
    sim_by_horizon. One instance of this class
    (SimMode.BRAIN_WEIGHTED) is wired into DEFAULT_ALPHA_METRICS unconditionally; this
    class remains independently usable and testable via the same AlphaMetric
    interface every other metric uses."""

    def __init__(
        self,
        sim_mode: SimMode,
        *,
        gross_exposure: float,
        n_long: int | None = None,
        n_short: int | None = None,
    ) -> None:
        self._sim_mode = sim_mode
        self._gross_exposure = gross_exposure
        self._n_long = n_long
        self._n_short = n_short

    @property
    def metric_name(self) -> str:
        return f"rivus_builtin_sim_{self._sim_mode.value}"

    def compute(self, session: AlphaMetricSession) -> dict[str, object]:
        settings = SimSettings(
            sim_mode=self._sim_mode,
            gross_exposure=self._gross_exposure,
            n_long=self._n_long,
            n_short=self._n_short,
        )
        if session.signal_panel is not None and session.close_panel is not None:
            sim_by_horizon = compute_alpha_sim_metrics_by_horizon_chunked(
                ChunkedPanels(session.signal_panel, session.close_panel),
                session.horizon_bars_list,
                session.bar_grid,
                settings,
            )
        else:
            sim_by_horizon = compute_alpha_sim_metrics_by_horizon(
                session.signal_df,
                session.close_df,
                session.horizon_bars_list,
                session.bar_grid,
                settings,
            )
        residual_book = flatten_sim_block_to_residual_book(
            sim_block_for_horizon(sim_by_horizon, session.gate_horizon_bars)
        )
        return {"sim_by_horizon": sim_by_horizon, **residual_book}


# gross_exposure=1.0 is a global constant, not a
# per-worldview knob. Under brain_weighted every weight scales linearly with
# gross_exposure, so sim_sharpe/sim_hit_rate are exactly invariant to it and
# sim_return/sim_turnover are exactly linear in it -- configurability adds no
# information, only the risk of two worldviews' sim_return figures becoming
# silently incomparable.
DEFAULT_SIM_GROSS_EXPOSURE: Final[float] = 1.0

DEFAULT_ALPHA_METRICS: tuple[AlphaMetric, ...] = (
    BuiltinAlphaIcMetric(),
    BuiltinAlphaCoverageMetric(),
    # brain_weighted is the only default simulation mode --
    # it has no unforced n_long/n_short knob (unlike brain_long_short) and
    # publishes a single flat sim_by_horizon key. If a second sim_mode is
    # ever added to this tuple, it MUST publish under a mode-namespaced
    # top-level key (e.g. sim_by_horizon_brain_long_short), never share
    # sim_by_horizon -- two metrics returning the same flat key silently
    # clobber each other via compute_alpha_metric_session's out.update().
    BuiltinAlphaSimMetric(SimMode.BRAIN_WEIGHTED, gross_exposure=DEFAULT_SIM_GROSS_EXPOSURE),
)


@dataclass(frozen=True)
class MaterializedAlphaMetric:
    """A hash-verified user metric source written to disk by the trusted parent.

    ``relative_path`` is relative to the job scratch dir the sandbox child reads.
    The child loads metrics ONLY from these; it never touches the source store.
    """

    source_ref: str
    relative_path: str
    class_name: str
    code_hash: str

    def to_dict(self) -> dict[str, str]:
        return {
            "source_ref": self.source_ref,
            "relative_path": self.relative_path,
            "class_name": self.class_name,
            "code_hash": self.code_hash,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "MaterializedAlphaMetric":
        return cls(
            source_ref=str(raw["source_ref"]),
            relative_path=str(raw["relative_path"]),
            class_name=str(raw["class_name"]),
            code_hash=str(raw["code_hash"]),
        )


def _load_metric_class_from_materialized(
    spec: MaterializedAlphaMetric, scratch_dir: Path
) -> AlphaMetric:
    module_name = f"_rivus_alpha_metric_{spec.code_hash[:16]}"
    require_user_code_process("alpha_metric_session")
    module_path = (scratch_dir / spec.relative_path).resolve()
    if not module_path.is_relative_to(scratch_dir.resolve()):
        raise ValueError(f"alpha metric path escapes the scratch dir: {spec.relative_path!r}")
    module_spec = importlib.util.spec_from_file_location(module_name, module_path)
    if module_spec is None or module_spec.loader is None:
        raise ValueError(f"cannot import alpha metric source_ref {spec.source_ref!r}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    module_spec.loader.exec_module(module)

    cls = vars(module).get(spec.class_name)
    if cls is None:
        raise ValueError(f"alpha metric class {spec.class_name!r} not found in {spec.source_ref!r}")
    metric = cls()
    not_a_metric = f"alpha metric {spec.class_name!r} does not implement AlphaMetric"
    if not isinstance(metric, AlphaMetric):
        raise TypeError(not_a_metric)
    name = metric.metric_name
    if not isinstance(name, str) or not name.strip() or not callable(metric.compute):
        raise TypeError(not_a_metric)
    if name.startswith("rivus_builtin_"):
        raise ValueError(f"alpha metric metric_name {name!r} uses reserved prefix 'rivus_builtin_'")
    return metric


def load_alpha_metrics_from_materialized(
    specs: list[MaterializedAlphaMetric] | tuple[MaterializedAlphaMetric, ...],
    scratch_dir: Path,
) -> tuple[AlphaMetric, ...]:
    """SANDBOX CHILD: built-in metrics plus user metric classes from scratch files."""
    metrics: list[AlphaMetric] = list(DEFAULT_ALPHA_METRICS)
    for spec in specs:
        metrics.append(_load_metric_class_from_materialized(spec, scratch_dir))
    return tuple(metrics)


def alpha_metric_session_from_runner_result(
    *,
    window: MetricSessionWindow,
    runner_result: Mapping[str, object],
    horizon_bars_list: tuple[int, ...],
    gate_horizon_bars: int,
    bar_grid: BarGrid,
) -> AlphaMetricSession | None:
    """Build a metric session when the runner returned signal and close panels."""

    raw_signal_panel = runner_result.get("signal_panel")
    raw_close_panel = runner_result.get("close_panel")
    volume_df = cast("pd.DataFrame | None", runner_result.get("volume_df"))
    if raw_signal_panel is not None and raw_close_panel is not None:
        if type(raw_signal_panel) is not ChunkedPanel or type(raw_close_panel) is not ChunkedPanel:
            raise TypeError("alpha metric sessions require ChunkedPanel signal_panel/close_panel")
        return AlphaMetricSession(
            period=window.period,
            start=window.start,
            end=window.end,
            signal_df=pd.DataFrame(),
            close_df=pd.DataFrame(),
            horizon_bars_list=horizon_bars_list,
            gate_horizon_bars=gate_horizon_bars,
            signal_transform=optional_stored_text(runner_result.get("signal_transform")),
            bar_grid=bar_grid,
            volume_df=volume_df,
            signal_panel=cast(ChunkedPanel, raw_signal_panel),
            close_panel=cast(ChunkedPanel, raw_close_panel),
        )

    signal_df = runner_result.get("signal_df")
    close_df = runner_result.get("close_df")
    if signal_df is None or close_df is None:
        return None
    if not isinstance(signal_df, pd.DataFrame) or not isinstance(close_df, pd.DataFrame):
        raise TypeError("alpha metric sessions require pandas signal_df and close_df")
    return AlphaMetricSession(
        period=window.period,
        start=window.start,
        end=window.end,
        signal_df=signal_df,
        close_df=close_df,
        horizon_bars_list=horizon_bars_list,
        gate_horizon_bars=gate_horizon_bars,
        signal_transform=optional_stored_text(runner_result.get("signal_transform")),
        bar_grid=bar_grid,
        volume_df=volume_df,
    )


def _builtin_metric_requested(metric: AlphaMetric, requested_fields: frozenset[str] | None) -> bool:
    """Phase 4: skip the mechanical-book sim when measure does not ask for it."""
    if requested_fields is None:
        return True
    name = metric.metric_name
    if isinstance(name, str) and name.startswith("rivus_builtin_sim_"):
        return bool(requested_fields & RESIDUAL_BOOK_FIELDS)
    return True


def compute_alpha_metric_session(
    session: AlphaMetricSession | None,
    metrics: tuple[AlphaMetric, ...] = DEFAULT_ALPHA_METRICS,
    *,
    requested_fields: frozenset[str] | None = None,
) -> dict[str, object]:
    """Compute configured metrics for ``session``."""

    if session is None:
        return {}
    active_session = (
        session
        if requested_fields is None or session.requested_fields == requested_fields
        else AlphaMetricSession(
            period=session.period,
            start=session.start,
            end=session.end,
            signal_df=session.signal_df,
            close_df=session.close_df,
            horizon_bars_list=session.horizon_bars_list,
            gate_horizon_bars=session.gate_horizon_bars,
            signal_transform=session.signal_transform,
            bar_grid=session.bar_grid,
            volume_df=session.volume_df,
            requested_fields=requested_fields,
            signal_panel=session.signal_panel,
            close_panel=session.close_panel,
        )
    )
    out: dict[str, Any] = {
        "period": active_session.period,
        "start": active_session.start.isoformat(),
        "end": active_session.end.isoformat(),
        "signal_transform": active_session.signal_transform,
    }
    user_metrics: dict[str, Any] = {}
    for metric in metrics:
        if not _builtin_metric_requested(metric, requested_fields):
            continue
        values = metric.compute(active_session)
        safe_values = _json_safe_mapping(values)
        out.update(safe_values)
        user_metrics[metric.metric_name] = safe_values
    out["user_metrics"] = user_metrics
    return out

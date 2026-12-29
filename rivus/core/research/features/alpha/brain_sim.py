"""BRAIN-style book simulation for AlphaMetricSession.

Distribution stats use the full overlapping H-bar sample; path stats (drawdown) only
the staggered-tranche 1-bar equity path. Only ``build_target_weights`` depends on
``sim_mode``; gaps use ``contiguous_forward_mask`` only.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from rivus.core.research.analysis.worldquant_metrics import _periods_per_year
from rivus.core.research.features.alpha.freshness import contiguous_forward_mask
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.research.features.field.chunked_panel import (
    ChunkedPanels,
    backward_block,
    forward_block,
)

_DEGENERATE_STD_EPS = 1e-9  # numerical tolerance, not a domain threshold (matches the
# 1e-10 epsilon _compute_ic_summary already uses this way)


class SimMode(str, Enum):
    """Selects only a target-weight panel."""

    BRAIN_LONG_SHORT = "brain_long_short"
    BRAIN_WEIGHTED = "brain_weighted"


@dataclass(frozen=True)
class SimSettings:
    """The mechanical-book settings one alpha sim block is built under."""

    sim_mode: SimMode
    gross_exposure: float
    n_long: int | None = None
    n_short: int | None = None


def _brain_long_short_weights(
    score_df: pd.DataFrame, n_long: int, n_short: int, gross_exposure: float
) -> pd.DataFrame:
    """Row-wise top-n_long / bottom-n_short, equal-weight legs, each leg summing
    to +-gross_exposure/2. Equal scores are ordered by instrument id, as in
    ``select_legs``. A row with fewer than n_long+n_short valid scores, or with
    one score for every name, is flat (all zero) -- Rule 2's "flat rows = 0"."""

    valid_counts = score_df.notna().sum(axis=1)
    has_signal = (valid_counts >= n_long + n_short) & (score_df.max(axis=1) > score_df.min(axis=1))

    by_id = score_df[sorted(score_df.columns)]
    long_rank = by_id.rank(axis=1, method="first", ascending=False)[score_df.columns]
    short_rank = long_rank.rsub(valid_counts + 1, axis=0)

    long_weight = float(gross_exposure) / 2.0 / n_long
    short_weight = float(gross_exposure) / 2.0 / n_short

    weights = pd.DataFrame(0.0, index=score_df.index, columns=score_df.columns)
    weights = weights.mask(long_rank <= n_long, long_weight)
    weights = weights.mask(short_rank <= n_short, -short_weight)
    weights.loc[~has_signal] = 0.0
    return weights


def _brain_weighted_weights(score_df: pd.DataFrame, gross_exposure: float) -> pd.DataFrame:
    """Full-universe rank-centered weighting: rank(axis=1) minus its own row
    mean gives a signed seed; positive part normalized to +gross_exposure/2,
    negative part (abs) normalized to gross_exposure/2. A row where the long
    or short side sums to exactly zero (e.g. all tied ranks) is flat."""

    ranks = score_df.rank(axis=1, method="average")
    seed = ranks.sub(ranks.mean(axis=1), axis=0)
    positive_part = seed.clip(lower=0.0)
    negative_part = (-seed).clip(lower=0.0)

    half_gross = float(gross_exposure) / 2.0
    positive_sum = positive_part.sum(axis=1).replace(0.0, np.nan)
    negative_sum = negative_part.sum(axis=1).replace(0.0, np.nan)

    long_weights = positive_part.div(positive_sum, axis=0).mul(half_gross).fillna(0.0)
    short_weights = negative_part.div(negative_sum, axis=0).mul(half_gross).fillna(0.0)
    return long_weights - short_weights


def build_target_weights(
    score_df: pd.DataFrame,
    *,
    sim_mode: SimMode,
    gross_exposure: float,
    n_long: int | None,
    n_short: int | None,
) -> tuple[pd.DataFrame, int | None, int | None]:
    """THE ONLY sim_mode-conditional function in this module (Rule 4). Returns
    (weight_df, n_long_out, n_short_out) -- n_long_out/n_short_out are
    (n_long, n_short) for brain_long_short, (None, None) for brain_weighted."""

    if gross_exposure <= 0.0:
        raise ValueError("gross_exposure must be positive")

    if sim_mode is SimMode.BRAIN_LONG_SHORT:
        if n_long is None or n_short is None:
            raise ValueError("brain_long_short sim_mode requires n_long and n_short")
        if n_long <= 0 or n_short <= 0:
            raise ValueError("brain_long_short sim_mode requires positive n_long and n_short")
        weight_df = _brain_long_short_weights(score_df, n_long, n_short, gross_exposure)
        return weight_df, n_long, n_short
    if sim_mode is SimMode.BRAIN_WEIGHTED:
        weight_df = _brain_weighted_weights(score_df, gross_exposure)
        return weight_df, None, None
    raise ValueError(f"unknown sim_mode: {sim_mode!r}")


def _masked_weighted_forward_return(
    weight_df: pd.DataFrame,
    close_df: pd.DataFrame,
    horizon_bars: int,
    grid: BarGrid,
) -> pd.Series:
    """sum_i w[t,i] * (close[t+h]/close[t] - 1), NaN where the forward window is not
    contiguous, the weight row has NaN, or a held instrument has no forward return.
    """

    close = close_df.reindex(columns=weight_df.columns)
    # Align forward returns to weight_df's ROWS, not just its columns.
    # weight_df comes from a family's signal panel, which is warmup-truncated
    # by that family's declared lookback, so its index is a strict subset of
    # close_df's. Reindexing columns alone left ``forward_return`` on the
    # untruncated index while ``mask``/``incomplete_weight_row`` below were on
    # the truncated one, and the boolean combination broadcast-crashed.
    # Rows outside weight_df.index hold no weights and were never part of the
    # book, so restricting to it drops nothing that could have contributed.
    # Ordering note: shift-then-reindex and reindex-then-shift are equivalent
    # here -- ``mask`` is built from weight_df.index, so the trailing H rows
    # are nulled either way, and interior rows shift identically. This order
    # is not load-bearing; do not add a test claiming it is.
    forward_return = (
        (close.shift(-horizon_bars) / close - 1.0)
        .replace([np.inf, -np.inf], np.nan)
        .reindex(index=weight_df.index)
    )

    mask = contiguous_forward_mask(weight_df.index, horizon_bars, grid)

    held = weight_df.ne(0.0)
    missing_held_return = (held & forward_return.isna()).any(axis=1).to_numpy()
    incomplete_weight_row = weight_df.isna().any(axis=1).to_numpy()

    weighted = weight_df * forward_return
    period_return = weighted.sum(axis=1, min_count=1)

    invalid = (~mask) | missing_held_return | incomplete_weight_row
    return period_return.mask(invalid, other=np.nan)


def _tranche_weights(weight_df: pd.DataFrame, horizon_bars: int, grid: BarGrid) -> pd.DataFrame:
    """Tranche weights ``W_t = mean(w[t-H+1..t])``, NaN unless those H rows are contiguous
    bars; equals ``weight_df`` at H=1.
    """

    if horizon_bars < 1:
        raise ValueError("horizon_bars must be >= 1")
    if horizon_bars == 1:
        return weight_df.copy()

    tranche = weight_df.rolling(window=horizon_bars, min_periods=horizon_bars).mean()

    n = len(weight_df.index)
    window_start_mask = contiguous_forward_mask(weight_df.index, horizon_bars - 1, grid)
    window_end_mask = np.zeros(n, dtype=bool)
    # Clamp at 0: a horizon deeper than the panel makes ``n - (horizon_bars - 1)``
    # negative, and a negative STOP index does not mean "empty" — ``arr[:-1]`` is
    # all-but-the-last. That non-empty, wrong-length slice then fails to broadcast
    # into the (correctly empty) destination, raising instead of degenerating to
    # an all-NaN tranche like every other degenerate-input path here.
    n_windows = max(0, n - (horizon_bars - 1))
    window_end_mask[horizon_bars - 1 :] = window_start_mask[:n_windows]

    tranche.loc[~window_end_mask, :] = np.nan
    return tranche


def _segment_equity_and_drawdown(
    path_return: pd.Series,
) -> tuple[int, int | None, float | None]:
    """Split path_return into maximal contiguous non-NaN runs (Rule 3: a
    broken link starts a new equity segment, its own running peak). Returns
    (sim_equity_bars, sim_equity_segments, sim_max_drawdown) where the last
    two are None (never 0.0/0) iff there is no valid bar at all (Rule 5)."""

    valid = path_return.notna().to_numpy()
    sim_equity_bars = int(valid.sum())
    if sim_equity_bars == 0:
        return 0, None, None

    segment_starts = valid & np.concatenate(([True], ~valid[:-1]))
    segment_ids = np.cumsum(segment_starts)

    valid_returns = path_return.to_numpy(dtype=float)[valid]
    valid_segment_ids = segment_ids[valid]

    equity = pd.Series(1.0 + valid_returns).groupby(valid_segment_ids).cumprod()
    running_peak = equity.groupby(valid_segment_ids).cummax()
    drawdown = equity / running_peak - 1.0

    sim_equity_segments = int(np.unique(valid_segment_ids).size)
    sim_max_drawdown = float(drawdown.min())
    return sim_equity_bars, sim_equity_segments, sim_max_drawdown


def _turnover(weight_df: pd.DataFrame, horizon_bars: int) -> float | None:
    """mean over t of sum_i |w_{t,i} - w_{t-H,i}| (Rule 5) -- phase-free,
    H-bar period basis, NOT a naive sum|w_t - w_{t-1}|. None (never 0.0) when
    fewer than horizon_bars+1 usable rows exist."""

    lagged_diff = (weight_df - weight_df.shift(horizon_bars)).abs().sum(axis=1, min_count=1)
    lagged_diff = lagged_diff.dropna()
    if lagged_diff.empty:
        return None
    return float(lagged_diff.mean())


def _distribution_stats(period_return: pd.Series, annualization_periods: float) -> dict[str, Any]:
    """Rule 1: sim_mean_period_return, sim_period_return_std, sim_sharpe,
    sim_hit_rate, sim_observations, sim_return
    (= sim_mean_period_return * annualization_periods, arithmetic not
    geometric -- Rule 5). sim_sharpe is None (never 0.0) when
    sim_period_return_std is None or below _DEGENERATE_STD_EPS (Rule 5)."""

    valid = period_return.dropna()
    sim_observations = int(len(valid))
    if sim_observations == 0:
        return {
            "sim_mean_period_return": None,
            "sim_period_return_std": None,
            "sim_return": None,
            "sim_sharpe": None,
            "sim_hit_rate": None,
            "sim_observations": 0,
        }

    mean_period_return = float(valid.mean())
    sim_period_return_std = float(valid.std(ddof=1)) if sim_observations > 1 else None
    sim_hit_rate = float((valid > 0.0).mean())
    sim_return = mean_period_return * annualization_periods

    if sim_period_return_std is None or sim_period_return_std < _DEGENERATE_STD_EPS:
        sim_sharpe = None
    else:
        sim_sharpe = (
            mean_period_return / sim_period_return_std * float(np.sqrt(annualization_periods))
        )

    return {
        "sim_mean_period_return": mean_period_return,
        "sim_period_return_std": sim_period_return_std,
        "sim_return": sim_return,
        "sim_sharpe": sim_sharpe,
        "sim_hit_rate": sim_hit_rate,
        "sim_observations": sim_observations,
    }


def compute_alpha_sim_metrics_for_horizon(
    signal_df: pd.DataFrame,
    close_df: pd.DataFrame,
    horizon_bars: int,
    grid: BarGrid,
    settings: SimSettings,
) -> dict[str, object]:
    """One alpha sim block for a horizon: weights, distribution stats, tranche path with
    segmented drawdown, turnover. Raises on non-positive ``gross_exposure``, or
    non-positive ``n_long``/``n_short`` for brain_long_short.
    """

    if horizon_bars < 1:
        raise ValueError("horizon_bars must be >= 1")

    periods_per_year = _periods_per_year(grid.bar_frequency)
    annualization_periods = periods_per_year / horizon_bars

    weight_df, n_long_out, n_short_out = build_target_weights(
        signal_df,
        sim_mode=settings.sim_mode,
        gross_exposure=settings.gross_exposure,
        n_long=settings.n_long,
        n_short=settings.n_short,
    )

    overlapping_return = _masked_weighted_forward_return(weight_df, close_df, horizon_bars, grid)
    distribution = _distribution_stats(overlapping_return, annualization_periods)

    tranche_weight_df = _tranche_weights(weight_df, horizon_bars, grid)
    path_return = _masked_weighted_forward_return(tranche_weight_df, close_df, 1, grid)
    sim_equity_bars, sim_equity_segments, sim_max_drawdown = _segment_equity_and_drawdown(
        path_return
    )

    sim_turnover = _turnover(weight_df, horizon_bars)

    result: dict[str, object] = {
        "sim_mode": settings.sim_mode.value,
        "sim_gross_exposure": float(settings.gross_exposure),
        "sim_n_long": n_long_out,
        "sim_n_short": n_short_out,
        "sim_annualization_periods": annualization_periods,
        "sim_turnover": sim_turnover,
        "sim_equity_bars": sim_equity_bars,
        "sim_equity_segments": sim_equity_segments,
        "sim_max_drawdown": sim_max_drawdown,
    }
    result.update(distribution)
    return result


def book_return_series_for_horizon(
    weight_df: pd.DataFrame,
    close_df: pd.DataFrame,
    horizon_bars: int,
    grid: BarGrid,
) -> pd.Series:
    """Public wrapper around ``_masked_weighted_forward_return``."""

    return _masked_weighted_forward_return(weight_df, close_df, horizon_bars, grid)


def compute_alpha_sim_metrics_by_horizon(
    signal_df: pd.DataFrame,
    close_df: pd.DataFrame,
    horizon_bars_list: tuple[int, ...],
    grid: BarGrid,
    settings: SimSettings,
) -> dict[int, dict[str, object]]:
    """Rule 6: one full sim block per declared horizon, keyed by horizon --
    never a silent first-element pick. Callers select using this signal row's
    own ic_horizon (from BuiltinAlphaIcMetric), same pattern as
    ic_by_horizon/ir_by_horizon."""

    return {
        horizon_bars: compute_alpha_sim_metrics_for_horizon(
            signal_df,
            close_df,
            horizon_bars,
            grid,
            settings,
        )
        for horizon_bars in horizon_bars_list
    }


def _chunk_masked_weighted_forward_return(
    weight_chunk: pd.DataFrame,
    sig_tail_index: pd.Index,
    close_tail: tuple[pd.DataFrame, int],
    horizon_bars: int,
    grid: BarGrid,
) -> pd.Series:
    close_block, n_close_chunk_rows = close_tail
    close_aligned = close_block.reindex(columns=weight_chunk.columns)
    fwd_full = (close_aligned.shift(-horizon_bars) / close_aligned - 1.0).replace(
        [np.inf, -np.inf], np.nan
    )
    forward_return = fwd_full.iloc[:n_close_chunk_rows].reindex(index=weight_chunk.index)
    mask = contiguous_forward_mask(sig_tail_index, horizon_bars, grid)[: len(weight_chunk)]
    held = weight_chunk.ne(0.0)
    missing_held_return = (held & forward_return.isna()).any(axis=1).to_numpy()
    incomplete_weight_row = weight_chunk.isna().any(axis=1).to_numpy()
    period_return = (weight_chunk * forward_return).sum(axis=1, min_count=1)
    invalid = (~mask) | missing_held_return | incomplete_weight_row
    return period_return.mask(invalid, other=np.nan)


def _order_columns_canonically(frame: pd.DataFrame, col_order: dict[object, int]) -> pd.DataFrame:
    """Reorder existing columns to global panel order without materialising absent columns."""
    cols = list(frame.columns)
    ordered = sorted(cols, key=col_order.__getitem__)
    return frame if cols == ordered else frame.loc[:, ordered]


def compute_alpha_sim_metrics_for_horizon_chunked(
    panels: ChunkedPanels,
    horizon_bars: int,
    grid: BarGrid,
    settings: SimSettings,
) -> dict[str, object]:
    """:func:`compute_alpha_sim_metrics_for_horizon` over chunked panels, exact parity."""
    if horizon_bars < 1:
        raise ValueError("horizon_bars must be >= 1")

    periods_per_year = _periods_per_year(grid.bar_frequency)
    annualization_periods = periods_per_year / horizon_bars

    n_long_out: int | None = (
        settings.n_long if settings.sim_mode is SimMode.BRAIN_LONG_SHORT else None
    )
    n_short_out: int | None = (
        settings.n_short if settings.sim_mode is SimMode.BRAIN_LONG_SHORT else None
    )
    if settings.gross_exposure <= 0.0:
        raise ValueError("gross_exposure must be positive")
    if settings.sim_mode is SimMode.BRAIN_LONG_SHORT:
        if settings.n_long is None or settings.n_short is None:
            raise ValueError("brain_long_short sim_mode requires n_long and n_short")
        if settings.n_long <= 0 or settings.n_short <= 0:
            raise ValueError("brain_long_short sim_mode requires positive n_long and n_short")

    # Global signal column order, so per-row sums add up in the dense frame's order.
    col_order: dict[object, int] = {col: pos for pos, col in enumerate(panels.signal.columns())}
    overlap_parts: list[pd.Series] = []
    path_parts: list[pd.Series] = []
    turnover_parts: list[pd.Series] = []

    for i, (sig, close_rows) in enumerate(
        zip(panels.signal.chunks, panels.close.chunks, strict=True)
    ):
        if not len(sig):
            continue
        sig_ordered = _order_columns_canonically(sig, col_order)
        w_chunk, n_long_out, n_short_out = build_target_weights(
            sig_ordered,
            sim_mode=settings.sim_mode,
            gross_exposure=settings.gross_exposure,
            n_long=settings.n_long,
            n_short=settings.n_short,
        )
        close_h = (
            forward_block(panels.close, i, horizon_bars)
            if len(close_rows)
            else pd.DataFrame(index=pd.DatetimeIndex([]))
        )
        sig_h_idx = forward_block(panels.signal, i, horizon_bars).index
        overlap_parts.append(
            _chunk_masked_weighted_forward_return(
                w_chunk, sig_h_idx, (close_h, len(close_rows)), horizon_bars, grid
            )
        )

        # Tranche weights need horizon_bars - 1 preceding signal rows; turnover needs horizon_bars.
        sig_back, prefix_len = backward_block(panels.signal, i, horizon_bars)
        sig_back_ordered = _order_columns_canonically(sig_back, col_order)
        w_back, _, _ = build_target_weights(
            sig_back_ordered,
            sim_mode=settings.sim_mode,
            gross_exposure=settings.gross_exposure,
            n_long=settings.n_long,
            n_short=settings.n_short,
        )
        tranche_back = _tranche_weights(w_back, horizon_bars, grid)
        tranche_chunk = tranche_back.iloc[prefix_len:]
        close_1 = (
            forward_block(panels.close, i, 1)
            if len(close_rows)
            else pd.DataFrame(index=pd.DatetimeIndex([]))
        )
        sig_1_idx = forward_block(panels.signal, i, 1).index
        path_parts.append(
            _chunk_masked_weighted_forward_return(
                tranche_chunk, sig_1_idx, (close_1, len(close_rows)), 1, grid
            )
        )

        lagged_diff = (
            (w_back - w_back.shift(horizon_bars))
            .abs()
            .sum(axis=1, min_count=1)
            .iloc[prefix_len:]
            .dropna()
        )
        if not lagged_diff.empty:
            turnover_parts.append(lagged_diff)

    overlapping_return = pd.concat(overlap_parts) if overlap_parts else pd.Series(dtype=np.float64)
    distribution = _distribution_stats(overlapping_return, annualization_periods)

    path_return = pd.concat(path_parts) if path_parts else pd.Series(dtype=np.float64)
    sim_equity_bars, sim_equity_segments, sim_max_drawdown = _segment_equity_and_drawdown(
        path_return
    )

    sim_turnover: float | None = float(pd.concat(turnover_parts).mean()) if turnover_parts else None

    result: dict[str, object] = {
        "sim_mode": settings.sim_mode.value,
        "sim_gross_exposure": float(settings.gross_exposure),
        "sim_n_long": n_long_out,
        "sim_n_short": n_short_out,
        "sim_annualization_periods": annualization_periods,
        "sim_turnover": sim_turnover,
        "sim_equity_bars": sim_equity_bars,
        "sim_equity_segments": sim_equity_segments,
        "sim_max_drawdown": sim_max_drawdown,
    }
    result.update(distribution)
    return result


def compute_alpha_sim_metrics_by_horizon_chunked(
    panels: ChunkedPanels,
    horizon_bars_list: tuple[int, ...],
    grid: BarGrid,
    settings: SimSettings,
) -> dict[int, dict[str, object]]:
    """Chunked counterpart of :func:`compute_alpha_sim_metrics_by_horizon`."""
    return {
        horizon_bars: compute_alpha_sim_metrics_for_horizon_chunked(
            panels,
            horizon_bars,
            grid,
            settings,
        )
        for horizon_bars in horizon_bars_list
    }

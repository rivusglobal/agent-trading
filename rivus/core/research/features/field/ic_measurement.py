"""Signal and close panels of one ``FieldIcEvaluator.run``, chunked with their IC curves.

A dense frame of a short-lived-contract world is mostly NaN and took gigabytes; every
statistic is row-local, so each chunk holds only its live instruments plus the next
``horizon`` rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from rivus.core.research.features.alpha.eval_progress import EvalStageMemoryError
from rivus.core.research.features.alpha.ic_runner import (
    _compute_ic_summary,
    _cross_sectional_ic,
    _forward_returns,
    summarize_ic_array,
)
from rivus.core.research.features.alpha.lookback import SINGLE_INSTRUMENT_UNIVERSE
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.research.features.field.chunked_panel import (
    ChunkedPanel,
    ChunkedPanels,
    forward_block,
)
from rivus.core.research.features.price_level import (
    ABS_PRICE_LEVEL_CORR_FIELD,
    PRICE_LEVEL_CORR_FIELD,
    cross_sectional_spearman,
)
from rivus.core.research.features.score_usability import (
    ScoreUsability,
    _usable_rows,
    measure_score_usability,
)

IC_STAGE = "ic_measure"
PRICE_LEVEL_STAGE = "price_level"
IcSummary = tuple[
    dict[int, Optional[float]],
    dict[int, Optional[float]],
    dict[int, Optional[float]],
    dict[int, Optional[int]],
    bool,
]


def _forward_block(close: ChunkedPanel, i: int, horizon: int) -> pd.DataFrame:
    return forward_block(close, i, horizon)


def chunked_ic_summary(
    panels: ChunkedPanels,
    horizon_bars_list: Sequence[int],
    grid: BarGrid,
    target_by_horizon: Optional[Mapping[int, pd.DataFrame]],
    *,
    negate: bool = False,
) -> IcSummary:
    """:func:`_compute_ic_summary` over chunked panels, equal to it up to float summation order."""
    signal, close = panels.signal, panels.close
    scored = signal.columns()
    ranked = scored.intersection(close.columns())
    if target_by_horizon is not None or len(scored) == SINGLE_INSTRUMENT_UNIVERSE:
        dense = signal.to_frame()
        return _compute_ic_summary(
            -dense if negate else dense,
            close.to_frame(),
            horizon_bars_list,
            grid,
            target_by_horizon,
        )
    ic_by_horizon: dict[int, Optional[float]] = {}
    ir_by_horizon: dict[int, Optional[float]] = {}
    ic_std_by_horizon: dict[int, Optional[float]] = {}
    n_obs_by_horizon: dict[int, Optional[int]] = {}
    gap_dropped = False
    n_chunks = len(signal.chunks)
    done = 0
    try:
        for hz in horizon_bars_list:
            arrays: list[np.ndarray] = []
            for done, (sig, rows) in enumerate(zip(signal.chunks, close.chunks, strict=True)):
                if not len(rows):
                    continue
                block = forward_block(close, done, hz)
                fwd, dropped = _forward_returns(block, hz, grid, horizon_bars_list, None)
                gap_dropped = gap_dropped or dropped
                if not len(sig):
                    continue
                # Any column in ``ranked`` absent from BOTH ``sig`` and ``block`` is all-NaN in
                # this chunk and contributes nothing to row-wise ranks or correlations.
                chunk_cols = ranked.intersection(sig.columns.union(block.columns))
                if not len(chunk_cols):
                    continue
                fwd = fwd.iloc[: len(rows)].reindex(columns=chunk_cols)
                aligned = sig.reindex(columns=chunk_cols)
                ic_arr, _ = _cross_sectional_ic(-aligned if negate else aligned, fwd)
                if ic_arr is not None:
                    arrays.append(ic_arr)
            ic_all = np.concatenate(arrays) if arrays else None
            (
                ic_by_horizon[hz],
                ir_by_horizon[hz],
                ic_std_by_horizon[hz],
                n_obs_by_horizon[hz],
            ) = summarize_ic_array(ic_all, 0 if ic_all is None else ic_all.size)
    except MemoryError as exc:
        raise EvalStageMemoryError(IC_STAGE, done + 1, n_chunks, unit="chunks") from exc
    return ic_by_horizon, ir_by_horizon, ic_std_by_horizon, n_obs_by_horizon, gap_dropped


@dataclass(frozen=True)
class ChunkedUsabilitySpec:
    """Parameters for :func:`chunked_score_usability`."""

    gate_horizon_bars: int
    horizon_bars_list: Sequence[int]
    grid: BarGrid
    n_score_instruments: int
    min_scores_per_row: int
    target_by_horizon: Optional[Mapping[int, pd.DataFrame]] = None


def chunked_score_usability(
    panels: ChunkedPanels,
    spec: ChunkedUsabilitySpec,
) -> ScoreUsability:
    """:func:`measure_score_usability` over chunked panels without dense materialisation."""
    signal, close = panels.signal, panels.close
    gate_horizon_bars = spec.gate_horizon_bars
    horizon_bars_list = spec.horizon_bars_list
    grid = spec.grid
    n_score_instruments = spec.n_score_instruments
    min_scores_per_row = spec.min_scores_per_row
    target_by_horizon = spec.target_by_horizon
    if target_by_horizon is not None or min_scores_per_row == SINGLE_INSTRUMENT_UNIVERSE:
        signal_df = signal.to_frame()
        close_df = close.to_frame()
        fwd_gate, _ = _forward_returns(
            close_df, gate_horizon_bars, grid, horizon_bars_list, target_by_horizon
        )
        return measure_score_usability(
            signal_df,
            fwd_gate,
            n_score_instruments=n_score_instruments,
            min_scores_per_row=min_scores_per_row,
            gate_horizon_bars=gate_horizon_bars,
        )

    instruments_with_scores: set[str] = set()
    n_score_rows = 0
    n_usable_rows = 0
    n_constant_rows = 0
    n_sparse_rows = 0
    n_gate_horizon_rows = 0
    n_forward_return_rows = 0

    for idx, (sig, rows) in enumerate(zip(signal.chunks, close.chunks, strict=True)):
        if not len(sig):
            continue
        raw = sig.to_numpy(dtype=np.float64)
        scores = np.where(np.isfinite(raw), raw, np.nan)
        usable, constant = _usable_rows(scores, min_scores_per_row)
        has_score = (~np.isnan(scores)).any(axis=0)
        for col in sig.columns[has_score]:
            instruments_with_scores.add(str(col))
        n_present = (~np.isnan(scores)).sum(axis=1)
        n_score_rows += int(scores.shape[0])
        n_usable_rows += int(usable.sum())
        n_constant_rows += int(constant.sum())
        n_sparse_rows += int((n_present < min_scores_per_row).sum())

        if not len(rows):
            continue
        block = forward_block(close, idx, gate_horizon_bars)
        fwd_block, _ = _forward_returns(block, gate_horizon_bars, grid, horizon_bars_list, None)
        fwd_chunk = fwd_block.iloc[: len(rows)]
        fwd_aligned = fwd_chunk.reindex(index=sig.index, columns=sig.columns).to_numpy(
            dtype=np.float64
        )
        paired = np.where(~np.isnan(fwd_aligned), scores, np.nan)
        gate_usable, _ = _usable_rows(paired, min_scores_per_row)
        n_gate_horizon_rows += int(gate_usable.sum())

        universe_fwd = fwd_chunk.reindex(index=sig.index).to_numpy(dtype=np.float64)
        fwd_usable, _ = _usable_rows(
            np.where(np.isfinite(universe_fwd), universe_fwd, np.nan), min_scores_per_row
        )
        n_forward_return_rows += int(fwd_usable.sum())

    return ScoreUsability(
        n_score_instruments=n_score_instruments,
        n_instruments_with_scores=len(instruments_with_scores),
        n_score_rows=n_score_rows,
        n_usable_rows=n_usable_rows,
        n_constant_rows=n_constant_rows,
        n_sparse_rows=n_sparse_rows,
        min_scores_per_row=min_scores_per_row,
        gate_horizon_bars=gate_horizon_bars,
        n_gate_horizon_rows=n_gate_horizon_rows,
        n_forward_return_rows=n_forward_return_rows,
    )


def chunked_price_level_fields(
    panels: ChunkedPanels, *, negate: bool = False
) -> dict[str, Optional[float]]:
    """``price_level_fields`` over chunked panels: the timestamp-weighted mean of each chunk's."""
    signal, close = panels.signal, panels.close
    total = 0.0
    count = 0
    done = 0
    try:
        for n, (sig, rows) in enumerate(zip(signal.chunks, close.chunks, strict=True)):
            done = n
            if not len(sig) or not len(rows):
                continue
            closes = rows.astype(float)
            value, n = cross_sectional_spearman(
                -sig if negate else sig, np.log(closes.where(closes > 0))
            )
            if value is not None:
                total += value * n
                count += n
    except MemoryError as exc:
        raise EvalStageMemoryError(
            PRICE_LEVEL_STAGE, done + 1, len(signal.chunks), unit="chunks"
        ) from exc
    value = total / count if count else None
    return {
        PRICE_LEVEL_CORR_FIELD: value,
        ABS_PRICE_LEVEL_CORR_FIELD: None if value is None else abs(value),
    }


@dataclass(frozen=True)
class FieldIcMeasurement:
    """Raw and negated IC curves (per horizon, in bars) over one signal/close panel pair."""

    panels: ChunkedPanels
    raw_ic_by_horizon: dict[int, float | None]
    raw_ir_by_horizon: dict[int, float | None]
    raw_ic_std_by_horizon: dict[int, float | None]
    n_obs_by_horizon: dict[int, int | None]
    flipped_ic_by_horizon: dict[int, float | None]
    flipped_ir_by_horizon: dict[int, float | None]

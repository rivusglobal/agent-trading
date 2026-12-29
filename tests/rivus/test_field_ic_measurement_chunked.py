from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.alpha.eval_progress import EvalStageMemoryError
from rivus.core.research.features.alpha.ic_runner import _compute_ic_summary, summarize_ic_array
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.research.features.field import ic_measurement as field_ic_measurement
from rivus.core.research.features.field.ic_measurement import (
    ChunkedPanel,
    ChunkedPanels,
    IcSummary,
    chunked_ic_summary,
    chunked_price_level_fields,
)
from rivus.core.research.features.price_level import price_level_fields

# pandas via the module under test: a new test file importing it trips the lint runner's stubs.
pd = field_ic_measurement.pd
GRID = BarGrid(Frequency("1h"), MarketCalendar.CONTINUOUS)
START = datetime(2026, 1, 1, tzinfo=timezone.utc)
HORIZONS = [2, 30]  # 30 bars reaches past one 24-row day chunk


def _dense_panels() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    index = pd.date_range(START, periods=24 * 5 + 1, freq="1h")
    insts = [f"pm:c{i}" for i in range(14)]
    signal = pd.DataFrame(np.nan, index=index, columns=insts)
    close = pd.DataFrame(np.nan, index=index, columns=insts)
    for col in insts:
        first = int(rng.integers(0, 90))
        span = slice(first, first + int(rng.integers(25, 70)))
        n = len(index[span])
        signal.iloc[span, signal.columns.get_loc(col)] = rng.normal(size=n)
        close.iloc[span, close.columns.get_loc(col)] = 1.0 + rng.normal(size=n).cumsum() * 0.01 + 5
    signal.iloc[rng.random(signal.shape) < 0.1] = np.nan  # holes inside a row
    close["pm:never_scored"] = 1.0 + rng.normal(size=len(index)).cumsum() * 0.02 + 5
    signal = signal.drop(index[[3, 40, 77]])  # abstaining rows
    close = close.drop(index[[10, 55]])  # a gap that breaks the contiguous forward mask
    return signal, close


def _split(frame: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    days = pd.date_range(START, periods=6, freq="1D")
    parts = []
    for day in days:
        part = frame[(frame.index >= day) & (frame.index < day + pd.Timedelta(days=1))]
        parts.append(part.dropna(axis=1, how="all"))
    return tuple(parts)


@pytest.mark.parametrize("negate", [False, True])
def test_chunked_ic_equals_the_dense_ic(negate: bool) -> None:
    signal, close = _dense_panels()
    dense = _compute_ic_summary(-signal if negate else signal, close, HORIZONS, GRID)
    chunked = chunked_ic_summary(
        ChunkedPanels(ChunkedPanel(_split(signal)), ChunkedPanel(_split(close))),
        HORIZONS,
        GRID,
        None,
        negate=negate,
    )
    for hz in HORIZONS:
        assert dense[0][hz] is not None
        assert chunked[0][hz] == pytest.approx(dense[0][hz], rel=1e-10)
        assert chunked[1][hz] == pytest.approx(dense[1][hz], rel=1e-10)
        assert chunked[2][hz] == pytest.approx(dense[2][hz], rel=1e-10)
        assert chunked[3][hz] == dense[3][hz]
    assert chunked[4] == dense[4] is True


def test_chunked_price_level_equals_the_dense_one() -> None:
    signal, close = _dense_panels()
    dense = price_level_fields(signal, close)
    chunked = chunked_price_level_fields(
        ChunkedPanels(ChunkedPanel(_split(signal)), ChunkedPanel(_split(close)))
    )
    assert dense["price_level_corr"] is not None
    assert chunked["price_level_corr"] == pytest.approx(dense["price_level_corr"], rel=1e-10)
    assert chunked["abs_price_level_corr"] == pytest.approx(
        dense["abs_price_level_corr"], rel=1e-10
    )


def test_the_dense_frame_is_recovered_from_the_chunks() -> None:
    signal, _ = _dense_panels()
    restored = ChunkedPanel(_split(signal)).to_frame()
    assert restored.reindex(columns=signal.columns).equals(
        signal.dropna(axis=1, how="all").reindex(columns=signal.columns)
    )


def test_a_memory_error_in_the_ic_stage_names_the_stage_and_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def hungry(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(field_ic_measurement, "_cross_sectional_ic", hungry)
    signal, close = _dense_panels()
    with pytest.raises(EvalStageMemoryError, match=r"ic_measure stage after 1/6 chunks"):
        chunked_ic_summary(
            ChunkedPanels(ChunkedPanel(_split(signal)), ChunkedPanel(_split(close))),
            HORIZONS,
            GRID,
            None,
        )


def _late_close_panels() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(3)
    index = pd.date_range(START, periods=72, freq="1h")
    insts = [f"pm:c{i}" for i in range(5)]
    signal = pd.DataFrame(rng.normal(size=(72, 5)), index=index, columns=insts)
    close = pd.DataFrame(
        5.0 + rng.normal(size=(72, 5)).cumsum(axis=0) * 0.05, index=index, columns=insts
    )
    close.loc[index[:48], "pm:c4"] = np.nan  # scored throughout, priced only on day 3
    return signal, close


def _chunk_pair(signal: pd.DataFrame, close: pd.DataFrame) -> ChunkedPanels:
    days = pd.date_range(START, periods=3, freq="1D")

    def split(frame: pd.DataFrame) -> ChunkedPanel:
        return ChunkedPanel(
            tuple(
                frame[(frame.index >= d) & (frame.index < d + pd.Timedelta(days=1))].dropna(
                    axis=1, how="all"
                )
                for d in days
            )
        )

    return ChunkedPanels(split(signal), split(close))


def test_an_instrument_priced_only_in_a_later_chunk_still_takes_a_rank() -> None:
    signal, close = _late_close_panels()
    horizons = [2]
    dense = _compute_ic_summary(signal, close, horizons, GRID)
    chunked = chunked_ic_summary(_chunk_pair(signal, close), horizons, GRID, None)
    ic, ir, std, n_obs, gap = chunked
    d_ic, d_ir, d_std, d_n_obs, d_gap = dense
    assert ic[2] == pytest.approx(d_ic[2], rel=1e-10)
    assert ir[2] == pytest.approx(d_ir[2], rel=1e-10)
    assert std[2] == pytest.approx(d_std[2], rel=1e-10)
    assert n_obs[2] == d_n_obs[2]
    assert gap == d_gap


def test_chunked_price_level_equals_the_dense_one_when_negated() -> None:
    signal, close = _dense_panels()
    dense = price_level_fields(-signal, close)
    chunked = chunked_price_level_fields(
        ChunkedPanels(ChunkedPanel(_split(signal)), ChunkedPanel(_split(close))), negate=True
    )
    assert dense["price_level_corr"] is not None
    assert chunked["price_level_corr"] == pytest.approx(dense["price_level_corr"], rel=1e-10)


def _chunked(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    target: dict[int, pd.DataFrame] | None = None,
    negate: bool = False,
) -> IcSummary:
    return chunked_ic_summary(
        ChunkedPanels(ChunkedPanel(_split(signal)), ChunkedPanel(_split(close))),
        HORIZONS,
        GRID,
        target,
        negate=negate,
    )


def test_a_scored_instrument_that_is_never_priced_does_not_change_the_ic() -> None:
    signal, close = _dense_panels()
    signal["pm:never_priced"] = np.random.default_rng(3).normal(size=len(signal))
    dense = _compute_ic_summary(signal, close, HORIZONS, GRID)
    chunked = _chunked(signal, close)
    for hz in HORIZONS:
        assert chunked[0][hz] == pytest.approx(dense[0][hz], rel=1e-10)
        assert chunked[3][hz] == dense[3][hz]


@pytest.mark.parametrize("negate", [False, True])
def test_a_one_instrument_universe_takes_the_dense_time_series_ic(negate: bool) -> None:
    signal, close = _dense_panels()
    one = signal[["pm:c0"]]
    dense = _compute_ic_summary(-one if negate else one, close, HORIZONS, GRID)
    chunked = _chunked(one, close, negate=negate)
    raw = _chunked(one, close)
    for hz in HORIZONS:
        assert dense[0][hz] is not None
        assert chunked[0][hz] == pytest.approx(dense[0][hz], rel=1e-10)
        assert chunked[3][hz] == dense[3][hz]
    assert chunked[0][HORIZONS[0]] == pytest.approx(
        (-1 if negate else 1) * raw[0][HORIZONS[0]], rel=1e-10
    )


@pytest.mark.parametrize("negate", [False, True])
def test_external_targets_replace_the_close_forward_return(negate: bool) -> None:
    signal, close = _dense_panels()
    rng = np.random.default_rng(11)
    targets = {
        hz: pd.DataFrame(rng.normal(size=close.shape), index=close.index, columns=close.columns)
        for hz in HORIZONS
    }
    dense = _compute_ic_summary(-signal if negate else signal, close, HORIZONS, GRID, targets)
    chunked = _chunked(signal, close, targets, negate)
    close_based = _chunked(signal, close, None, negate)
    for hz in HORIZONS:
        assert dense[0][hz] is not None
        assert chunked[0][hz] == pytest.approx(dense[0][hz], rel=1e-10)
        assert chunked[0][hz] != pytest.approx(close_based[0][hz], rel=1e-3)


def test_a_memory_error_in_the_price_level_stage_names_the_stage_and_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def hungry(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(field_ic_measurement, "cross_sectional_spearman", hungry)
    signal, close = _dense_panels()
    with pytest.raises(EvalStageMemoryError, match=r"price_level stage after 1/6 chunks"):
        chunked_price_level_fields(
            ChunkedPanels(ChunkedPanel(_split(signal)), ChunkedPanel(_split(close)))
        )


def test_the_default_memory_error_counts_timestamps() -> None:
    assert "3/9 timestamps" in str(EvalStageMemoryError("x", 3, 9))


def test_price_level_is_none_when_no_chunk_has_a_rank() -> None:
    signal, close = _dense_panels()
    signal[:] = np.nan
    chunked = chunked_price_level_fields(
        ChunkedPanels(ChunkedPanel(_split(signal)), ChunkedPanel(_split(close)))
    )
    assert chunked == {"price_level_corr": None, "abs_price_level_corr": None}


def test_summarize_ic_array_without_an_array_is_all_none() -> None:
    assert summarize_ic_array(None, 5) == (None, None, None, None)


def test_summarize_ic_array_reports_mean_ir_std_and_count() -> None:
    mean, ir, std, n = summarize_ic_array(np.array([0.1, 0.3]), 2)
    assert mean == pytest.approx(0.2)
    assert std == pytest.approx(np.sqrt(0.02))
    assert ir == pytest.approx(0.2 / np.sqrt(0.02))
    assert n == 2


@pytest.mark.parametrize("ic", [[0.2], [0.2, 0.2, 0.2]])
def test_summarize_ic_array_has_no_std_for_one_observation_or_a_constant_series(
    ic: list[float],
) -> None:
    assert summarize_ic_array(np.array(ic), len(ic)) == (pytest.approx(0.2), 0.0, None, len(ic))

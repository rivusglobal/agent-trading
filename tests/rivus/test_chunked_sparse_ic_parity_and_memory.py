"""Exact numeric parity and bounded peak-memory regressions for chunked sparse-universe IC."""

from __future__ import annotations

import tracemalloc
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.infra.storage.alpha_identity import OwnerSegment
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.catalog.index_membership import MembershipSchedule
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.analysis.signal_artifact_identity import SignalArtifactIdentity
from rivus.core.research.analysis.signal_row_key import SignalRowKey
from rivus.core.research.analysis.signal_store import (
    EvaluatedSpan,
    SignalDefinition,
    SignalWrite,
    load_signal_scores,
    merge_new_signal_bars,
    merge_signal_artifacts,
    save_signal_panel,
    save_signal_scores,
    score_pairs_from_frame,
)
from rivus.core.research.analysis.signal_warmup import summarize_warmup, summarize_warmup_panel
from rivus.core.research.analysis.warmup.thresholds import WarmupThresholds
from rivus.core.research.analysis.warmup.types import WarmupDeclaration
from rivus.core.research.features.alpha.brain_sim import (
    SimMode,
    SimSettings,
    compute_alpha_sim_metrics_by_horizon,
    compute_alpha_sim_metrics_by_horizon_chunked,
)
from rivus.core.research.features.alpha.ic_runner import _forward_returns
from rivus.core.research.features.alpha.metric_session import (
    AlphaMetricSession,
    BuiltinAlphaCoverageMetric,
    BuiltinAlphaIcMetric,
    BuiltinAlphaSimMetric,
    alpha_metric_session_from_runner_result,
)
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.research.features.field.chunked_panel import ChunkedPanel, ChunkedPanels
from rivus.core.research.features.field.ic_measurement import (
    ChunkedUsabilitySpec,
    chunked_score_usability,
)
from rivus.core.research.features.score_usability import measure_score_usability
from rivus.core.research.features.types import MetricSessionWindow

T0 = datetime(2025, 10, 22, tzinfo=timezone.utc)
HOURLY_GRID = BarGrid(Frequency.H_1, MarketCalendar.CONTINUOUS)


def _sparse_hourly_panels(
    *, n_days: int = 12, n_games: int = 36, seed: int = 17
) -> tuple[pd.DataFrame, pd.DataFrame, ChunkedPanels]:
    """Sparse multi-game panel with staggered lifespans, ended games, holes and a gap."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(T0, periods=n_days * 24, freq="1h", tz="UTC")
    insts = [f"polymarket_nba:g{i:03d}" for i in range(n_games)]
    sig_dense = pd.DataFrame(np.nan, index=index, columns=insts)
    cls_dense = pd.DataFrame(np.nan, index=index, columns=insts)
    for i, _col in enumerate(insts):
        # Overlapping 180-hour lifespans so >= 12 games overlap for residual_ic SVD,
        # while early games end well before later chunks (testing ffill zero-return parity).
        first = (i % 6) * 24
        length = min(len(index) - first, 180)
        if i < 6:
            length = 60  # ends early so later chunks see ended games in ffill
        span = slice(first, first + length)
        n = len(index[span])
        sig_dense.iloc[span, i] = rng.normal(size=n)
        cls_dense.iloc[span, i] = np.clip(0.5 + rng.normal(0.0, 0.01, size=n).cumsum(), 0.05, 0.95)
    # Interior holes and an abstaining timestamp + missing close timestamp.
    sig_dense.iloc[rng.random(sig_dense.shape) < 0.03] = np.nan
    sig_dense = sig_dense.drop(index[[5, 50, 140]])
    cls_dense = cls_dense.drop(index[[80]])

    sig_chunks: list[pd.DataFrame] = []
    cls_chunks: list[pd.DataFrame] = []
    for day in range(n_days):
        lo = T0 + timedelta(days=day)
        hi = lo + timedelta(days=1)
        sig_c = sig_dense[(sig_dense.index >= lo) & (sig_dense.index < hi)].dropna(
            axis=1, how="all"
        )
        cls_c = cls_dense[(cls_dense.index >= lo) & (cls_dense.index < hi)].dropna(
            axis=1, how="all"
        )
        sig_chunks.append(sig_c)
        cls_chunks.append(cls_c)
    return (
        sig_dense.dropna(axis=1, how="all"),
        cls_dense.dropna(axis=1, how="all"),
        ChunkedPanels(ChunkedPanel(tuple(sig_chunks)), ChunkedPanel(tuple(cls_chunks))),
    )


def test_chunked_metric_session_matches_dense_reference_exactly() -> None:
    sig_dense, cls_dense, panels = _sparse_hourly_panels()
    horizons = (1, 4, 12)
    dense_session = AlphaMetricSession(
        period="is",
        start=T0,
        end=T0 + timedelta(days=12),
        signal_df=sig_dense,
        close_df=cls_dense,
        horizon_bars_list=horizons,
        gate_horizon_bars=4,
        signal_transform="identity",
        bar_grid=HOURLY_GRID,
    )
    chunked_session = alpha_metric_session_from_runner_result(
        window=MetricSessionWindow(period="is", start=T0, end=T0 + timedelta(days=12)),
        runner_result={
            "signal_panel": panels.signal,
            "close_panel": panels.close,
            "signal_transform": "identity",
        },
        horizon_bars_list=horizons,
        gate_horizon_bars=4,
        bar_grid=HOURLY_GRID,
    )
    assert chunked_session is not None
    assert chunked_session.signal_df.empty and chunked_session.close_df.empty

    ic_dense: dict[str, Any] = BuiltinAlphaIcMetric().compute(dense_session)
    ic_chunked: dict[str, Any] = BuiltinAlphaIcMetric().compute(chunked_session)
    assert ic_dense["ic"] is not None
    assert ic_dense["residual_ic"] is not None
    assert ic_dense["book_factor_exposure_ic"] is not None
    for key in ("ic", "peak_ir", "ic_std", "residual_ic", "book_factor_exposure_ic"):
        assert ic_chunked[key] == pytest.approx(ic_dense[key], rel=1e-10, abs=1e-12), key
    for h in horizons:
        assert ic_chunked["ic_by_horizon"][h] == pytest.approx(
            ic_dense["ic_by_horizon"][h], rel=1e-10, abs=1e-12
        )
        assert ic_chunked["residual_ic_by_horizon"][h] == pytest.approx(
            ic_dense["residual_ic_by_horizon"][h], rel=1e-10, abs=1e-12
        )
        want_bfe = ic_dense["book_factor_exposure_ic_by_horizon"][h]
        got_bfe = ic_chunked["book_factor_exposure_ic_by_horizon"][h]
        if want_bfe is None:
            assert got_bfe is None
        else:
            assert got_bfe == pytest.approx(want_bfe, rel=1e-10, abs=1e-12)
        assert (
            ic_chunked["ic_n_observations_by_horizon"][h]
            == (ic_dense["ic_n_observations_by_horizon"][h])
        )

    cov_dense = BuiltinAlphaCoverageMetric().compute(dense_session)
    cov_chunked = BuiltinAlphaCoverageMetric().compute(chunked_session)
    assert cov_chunked["timestamp_count"] == cov_dense["timestamp_count"]
    assert cov_chunked["mean_instrument_count"] == pytest.approx(
        cov_dense["mean_instrument_count"], rel=1e-12
    )
    assert cov_chunked["density"] == pytest.approx(cov_dense["density"], rel=1e-12)

    sim_metric = BuiltinAlphaSimMetric(SimMode.BRAIN_WEIGHTED, gross_exposure=1.0)
    sim_dense: dict[str, Any] = sim_metric.compute(dense_session)
    sim_chunked: dict[str, Any] = sim_metric.compute(chunked_session)
    for h in horizons:
        dense_sim_h = cast(dict[int, dict[str, Any]], sim_dense["sim_by_horizon"])[h]
        chunked_sim_h = cast(dict[int, dict[str, Any]], sim_chunked["sim_by_horizon"])[h]
        for field_name, want in dense_sim_h.items():
            got = chunked_sim_h[field_name]
            if isinstance(want, float):
                assert got == pytest.approx(want, rel=1e-10, abs=1e-12), (h, field_name)
            else:
                assert got == want, (h, field_name)

    ls_settings = SimSettings(
        sim_mode=SimMode.BRAIN_LONG_SHORT, gross_exposure=1.0, n_long=3, n_short=3
    )
    ls_dense = compute_alpha_sim_metrics_by_horizon(
        sig_dense, cls_dense, horizons, HOURLY_GRID, ls_settings
    )
    ls_chunked = compute_alpha_sim_metrics_by_horizon_chunked(
        panels, horizons, HOURLY_GRID, ls_settings
    )
    for h in horizons:
        for field_name, want in ls_dense[h].items():
            got = ls_chunked[h][field_name]
            if isinstance(want, float):
                assert got == pytest.approx(want, rel=1e-10, abs=1e-12), (h, field_name)
            else:
                assert got == want, (h, field_name)


def test_chunked_residual_ic_matches_dense_with_membership_schedule() -> None:
    sig_dense, cls_dense, panels = _sparse_hourly_panels(n_days=12, n_games=36, seed=29)
    # Drop early games from membership mid-run so membership filtering on ended games is exercised.
    # MembershipSchedule matches canonical_symbol (venue prefix stripped, lowercase for polymarket).
    spans = {
        inst.split(":", 1)[-1]: ((T0.date(), (T0 + timedelta(days=4 if i < 6 else 12)).date()),)
        for i, inst in enumerate(sig_dense.columns)
    }
    membership = MembershipSchedule(spans)
    grid = BarGrid(Frequency.H_1, MarketCalendar.CONTINUOUS, membership)
    dense_session = AlphaMetricSession(
        period="is",
        start=T0,
        end=T0 + timedelta(days=10),
        signal_df=sig_dense,
        close_df=cls_dense,
        horizon_bars_list=(2,),
        gate_horizon_bars=2,
        signal_transform="identity",
        bar_grid=grid,
    )
    chunked_session = AlphaMetricSession(
        period="is",
        start=T0,
        end=T0 + timedelta(days=10),
        signal_df=pd.DataFrame(),
        close_df=pd.DataFrame(),
        horizon_bars_list=(2,),
        gate_horizon_bars=2,
        signal_transform="identity",
        bar_grid=grid,
        signal_panel=panels.signal,
        close_panel=panels.close,
    )
    dense_res = BuiltinAlphaIcMetric().compute(dense_session)
    chunked_res = BuiltinAlphaIcMetric().compute(chunked_session)
    assert dense_res["residual_ic"] is not None
    assert chunked_res["residual_ic"] == pytest.approx(
        dense_res["residual_ic"], rel=1e-10, abs=1e-12
    )


def test_chunked_brain_long_short_tied_signals_match_dense_across_permuted_chunks() -> None:
    """Tied scores in BRAIN_LONG_SHORT must break ties by global column order across chunks."""
    rng = np.random.default_rng(77)
    n_days = 4
    index = pd.date_range(T0, periods=n_days * 24, freq="1h", tz="UTC")
    insts = [f"polymarket_nba:g{i:02d}" for i in range(12)]
    sig_dense = pd.DataFrame(0.0, index=index, columns=insts)
    cls_dense = pd.DataFrame(np.nan, index=index, columns=insts)
    for i in range(len(insts)):
        # Heavy ties ({-1.0, 0.0, 1.0}) + distinct drifts so tie order changes PnL.
        sig_dense.iloc[:, i] = rng.choice([-1.0, 0.0, 1.0], size=len(index))
        drift = 0.004 * (i - 5.5)
        cls_dense.iloc[:, i] = np.clip(
            0.5 + (drift + rng.normal(0.0, 0.015, size=len(index))).cumsum(), 0.05, 0.95
        )

    sig_chunks: list[pd.DataFrame] = []
    cls_chunks: list[pd.DataFrame] = []
    for day in range(n_days):
        lo = T0 + timedelta(days=day)
        hi = lo + timedelta(days=1)
        sig_c = sig_dense[(sig_dense.index >= lo) & (sig_dense.index < hi)]
        cls_c = cls_dense[(cls_dense.index >= lo) & (cls_dense.index < hi)]
        # Permute later chunks' columns to expose any local-column tie-breaking drift.
        if day > 0:
            perm = list(reversed(insts)) if day % 2 == 1 else insts[4:] + insts[:4]
            sig_c = sig_c.loc[:, perm]
            cls_c = cls_c.loc[:, perm]
        sig_chunks.append(sig_c)
        cls_chunks.append(cls_c)

    panels = ChunkedPanels(ChunkedPanel(tuple(sig_chunks)), ChunkedPanel(tuple(cls_chunks)))
    assert list(panels.signal.to_frame().columns) == insts
    settings = SimSettings(
        sim_mode=SimMode.BRAIN_LONG_SHORT, gross_exposure=1.0, n_long=3, n_short=3
    )
    horizons = (1, 4)
    dense = compute_alpha_sim_metrics_by_horizon(
        sig_dense, cls_dense, horizons, HOURLY_GRID, settings
    )
    chunked = compute_alpha_sim_metrics_by_horizon_chunked(panels, horizons, HOURLY_GRID, settings)
    for h in horizons:
        assert dense[h]["sim_mean_period_return"] is not None
        for field_name, want in dense[h].items():
            got = chunked[h][field_name]
            if isinstance(want, float):
                assert got == pytest.approx(want, rel=1e-12, abs=1e-12), (h, field_name)
            else:
                assert got == want, (h, field_name)


def test_chunked_residual_ic_ended_games_divisor_matches_dense() -> None:
    """Ended off-window games still contribute to ffill LOO divisor when active count shifts."""
    rng = np.random.default_rng(101)
    n_days = 16
    n_rows = n_days * 24
    index = pd.date_range(T0, periods=n_rows, freq="1h", tz="UTC")
    early = [f"polymarket_nba:e{i:02d}" for i in range(20)]
    core = [f"polymarket_nba:c{i:02d}" for i in range(12)]
    late = [f"polymarket_nba:l{i:02d}" for i in range(24)]
    insts = early + core + late

    sig_dense = pd.DataFrame(np.nan, index=index, columns=insts)
    cls_dense = pd.DataFrame(np.nan, index=index, columns=insts)
    common_shock = rng.normal(0.0, 0.012, size=n_rows)

    for i, _col in enumerate(early):
        # End on day 0 so later chunks (>121h warmup past day 0) hold them only as ended_cols.
        rets = rng.normal(0.0, 0.008, size=20)
        cls_dense.iloc[:20, i] = np.clip(0.5 * np.exp(rets.cumsum()), 0.05, 0.95)
        sig_dense.iloc[:20, i] = rng.normal(size=20)

    for j, _col in enumerate(core):
        # Active from day 1 through end with regime-shifting market loading across day 10 join.
        start = 24
        n = n_rows - start
        beta_loading = np.where(np.arange(start, n_rows) < 240, 0.2 + 0.12 * j, 1.6 - 0.12 * j)
        rets = beta_loading * common_shock[start:] + rng.normal(0.0, 0.006, size=n)
        cls_dense.iloc[start:, len(early) + j] = np.clip(0.5 * np.exp(rets.cumsum()), 0.05, 0.95)
        sig_dense.iloc[start:, len(early) + j] = beta_loading + rng.normal(0.0, 0.2, size=n)

    for k, _col in enumerate(late):
        # Join mid-run on day 10 so active cross-section jumps inside the 120-bar beta window.
        start = 240
        n = n_rows - start
        rets = (0.8 + 0.02 * k) * common_shock[start:] + rng.normal(0.0, 0.006, size=n)
        cls_dense.iloc[start:, len(early) + len(core) + k] = np.clip(
            0.5 * np.exp(rets.cumsum()), 0.05, 0.95
        )
        sig_dense.iloc[start:, len(early) + len(core) + k] = rng.normal(size=n)

    sig_chunks = []
    cls_chunks = []
    for day in range(n_days):
        lo = T0 + timedelta(days=day)
        hi = lo + timedelta(days=1)
        sig_chunks.append(
            sig_dense[(sig_dense.index >= lo) & (sig_dense.index < hi)].dropna(axis=1, how="all")
        )
        cls_chunks.append(
            cls_dense[(cls_dense.index >= lo) & (cls_dense.index < hi)].dropna(axis=1, how="all")
        )

    panels = ChunkedPanels(ChunkedPanel(tuple(sig_chunks)), ChunkedPanel(tuple(cls_chunks)))
    dense_session = AlphaMetricSession(
        period="is",
        start=T0,
        end=T0 + timedelta(days=n_days),
        signal_df=sig_dense,
        close_df=cls_dense,
        horizon_bars_list=(2,),
        gate_horizon_bars=2,
        signal_transform="identity",
        bar_grid=HOURLY_GRID,
    )
    chunked_session = AlphaMetricSession(
        period="is",
        start=T0,
        end=T0 + timedelta(days=n_days),
        signal_df=pd.DataFrame(),
        close_df=pd.DataFrame(),
        horizon_bars_list=(2,),
        gate_horizon_bars=2,
        signal_transform="identity",
        bar_grid=HOURLY_GRID,
        signal_panel=panels.signal,
        close_panel=panels.close,
    )
    dense_res = BuiltinAlphaIcMetric().compute(dense_session)
    chunked_res = BuiltinAlphaIcMetric().compute(chunked_session)
    assert dense_res["residual_ic"] is not None
    assert chunked_res["residual_ic"] == pytest.approx(
        dense_res["residual_ic"], rel=1e-10, abs=1e-12
    )


def test_chunked_score_usability_and_warmup_match_dense_exactly() -> None:
    sig_dense, cls_dense, panels = _sparse_hourly_panels(n_days=6, n_games=20, seed=41)
    fwd_gate, _ = _forward_returns(cls_dense, 4, HOURLY_GRID, [4], None)
    want_usability = measure_score_usability(
        sig_dense,
        fwd_gate,
        n_score_instruments=20,
        min_scores_per_row=5,
        gate_horizon_bars=4,
    )
    got_usability = chunked_score_usability(
        panels,
        ChunkedUsabilitySpec(
            gate_horizon_bars=4,
            horizon_bars_list=[4],
            grid=HOURLY_GRID,
            n_score_instruments=20,
            min_scores_per_row=5,
        ),
    )
    assert got_usability == want_usability

    bars_by_inst = {
        col: pd.DatetimeIndex(cls_dense[col].dropna().index) for col in cls_dense.columns
    }
    decl = WarmupDeclaration(
        lookback_bars=8,
        bar_frequency=Frequency.H_1,
        row_key=SignalRowKey.AS_OF,
        window_start=pd.Timestamp(T0),
        window_end=pd.Timestamp(T0 + timedelta(days=6)),
    )
    thresh = WarmupThresholds(
        max_interior_gap_bars=2,
        min_valid_instruments=5,
        large_gap=timedelta(days=1),
        large_gap_span_fraction=0.02,
    )
    want_warmup = summarize_warmup(
        sig_dense, bars_by_instrument=bars_by_inst, declaration=decl, thresholds=thresh
    )
    got_warmup = summarize_warmup_panel(
        panels.signal, bars_by_instrument=bars_by_inst, declaration=decl, thresholds=thresh
    )
    assert got_warmup == want_warmup


def test_save_signal_panel_and_merge_match_save_signal_scores_exactly(tmp_path: Path) -> None:
    sig_dense, _, panels = _sparse_hourly_panels(n_days=6, n_games=18, seed=55)
    owner = OwnerSegment.from_user_id("user-1")
    defn = SignalDefinition(
        name="alpha-1",
        formula_string='field("close")',
        description="test",
        family="field_formula",
        params=(),
    )
    span = EvaluatedSpan(start=pd.Timestamp(T0), end=pd.Timestamp(T0 + timedelta(days=6)))

    ref_backend = LocalStorageBackend(tmp_path / "ref")
    child_backend = LocalStorageBackend(tmp_path / "child")
    parent_backend = LocalStorageBackend(tmp_path / "parent")

    ref_stem = save_signal_scores(
        score_pairs_from_frame(sig_dense),
        defn,
        SignalWrite(
            code_version="v1",
            backend=ref_backend,
            owner=owner,
            worldview_id="wv",
            alpha_id="alpha-1",
            bar_frequency="1h",
            evaluated_span=span,
            requested_instruments=tuple(sig_dense.columns),
            provenance=None,
            row_key=SignalRowKey.AS_OF,
            declared_lookback_bars=8,
        ),
    )
    panel_stem = save_signal_panel(
        panels.signal,
        defn,
        SignalWrite(
            code_version="v1",
            backend=child_backend,
            owner=owner,
            worldview_id="wv",
            alpha_id="alpha-1",
            bar_frequency="1h",
            evaluated_span=span,
            requested_instruments=tuple(sig_dense.columns),
            provenance=None,
            row_key=SignalRowKey.AS_OF,
            declared_lookback_bars=8,
        ),
    )
    assert panel_stem == ref_stem
    merge_signal_artifacts(
        child_backend,
        parent_backend,
        SignalArtifactIdentity(owner=owner, worldview_id="wv", alpha_id="alpha-1"),
    )

    ref_loaded = load_signal_scores(ref_stem, backend=ref_backend)
    parent_loaded = load_signal_scores(panel_stem, backend=parent_backend)
    assert ref_loaded is not None and parent_loaded is not None
    ref_df, ref_def = ref_loaded
    got_df, got_def = parent_loaded
    assert got_def == ref_def
    cols = sorted(ref_df.columns)
    assert got_df.reindex(columns=cols).equals(ref_df.reindex(columns=cols))

    # Re-merging identical bars via merge_new_signal_bars is a no-op.
    assert (
        merge_new_signal_bars(
            child_backend,
            parent_backend,
            SignalArtifactIdentity(owner=owner, worldview_id="wv", alpha_id="alpha-1"),
        )
        == []
    )


def test_chunked_sparse_15s_pipeline_stays_bounded_in_memory(tmp_path: Path) -> None:
    """500 sparse NBA games across 70d at 15s (~245k x 500 dense = ~980 MB/frame) stays compact."""
    n_days = 70
    n_games = 500
    rows_per_day = 3_500
    games_per_day = 8
    rng = np.random.default_rng(7)
    sig_chunks: list[pd.DataFrame] = []
    cls_chunks: list[pd.DataFrame] = []
    for day in range(n_days):
        idx = pd.date_range(T0 + timedelta(days=day), periods=rows_per_day, freq="15s", tz="UTC")
        cols = [
            f"polymarket_nba:g{(day * games_per_day + k) % n_games:04d}"
            for k in range(games_per_day)
        ]
        sig_chunks.append(
            pd.DataFrame(rng.normal(size=(rows_per_day, games_per_day)), index=idx, columns=cols)
        )
        cls_chunks.append(
            pd.DataFrame(
                0.5 + rng.normal(0.0, 0.002, size=(rows_per_day, games_per_day)).cumsum(axis=0),
                index=idx,
                columns=cols,
            )
        )
    panels = ChunkedPanels(ChunkedPanel(tuple(sig_chunks)), ChunkedPanel(tuple(cls_chunks)))
    grid = BarGrid(Frequency.S_15, MarketCalendar.CONTINUOUS)

    tracemalloc.start()
    try:
        session = alpha_metric_session_from_runner_result(
            window=MetricSessionWindow(period="is", start=T0, end=T0 + timedelta(days=n_days)),
            runner_result={
                "signal_panel": panels.signal,
                "close_panel": panels.close,
                "signal_transform": "identity",
            },
            horizon_bars_list=(60,),
            gate_horizon_bars=60,
            bar_grid=grid,
        )
        assert session is not None
        ic_out = BuiltinAlphaIcMetric().compute(session)
        cov_out = BuiltinAlphaCoverageMetric().compute(session)
        backend = LocalStorageBackend(tmp_path / "signals")
        save_signal_panel(
            panels.signal,
            SignalDefinition(
                name="nba_15s_boll8_rev",
                formula_string='field("close")',
                description="sparse 15s test",
                family="field_formula",
                params=(),
            ),
            SignalWrite(
                code_version="test",
                backend=backend,
                owner=OwnerSegment.from_user_id("user-1"),
                worldview_id="nba-gm-15s-verify",
                alpha_id="nba_15s_boll8_rev",
                bar_frequency="15s",
                evaluated_span=None,
                requested_instruments=tuple(panels.signal.columns()),
                provenance=None,
                row_key=SignalRowKey.AS_OF,
                declared_lookback_bars=8,
            ),
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert ic_out["ic"] is not None
    assert cov_out["timestamp_count"] == n_days * rows_per_day
    # Dense signal_df + close_df alone would exceed 1.96 GiB (and > 4 GiB with intermediates);
    # chunked execution + streaming parquet stays well under 250 MiB traced peak.
    assert peak_bytes < 250 * 1024 * 1024


def test_save_signal_panel_coalesces_per_bar_chunks_into_one_row_group(tmp_path: Path) -> None:
    """One row group per bar made a 35 MiB footer that the ML readiness child could not hold."""
    index = pd.date_range("2024-01-01", periods=50, freq="1d", tz="UTC", name="timestamp")
    frame = pd.DataFrame(
        np.arange(150, dtype=float).reshape(50, 3), index=index, columns=["a", "b", "c"]
    )
    backend = LocalStorageBackend(tmp_path)

    stem = save_signal_panel(
        ChunkedPanel(tuple(frame.iloc[[i]] for i in range(len(frame)))),
        SignalDefinition(
            name="alpha-1",
            formula_string='field("close")',
            description="test",
            family="field_formula",
            params=(),
        ),
        SignalWrite(
            code_version="v1",
            backend=backend,
            owner=OwnerSegment.from_user_id("user-1"),
            worldview_id="wv",
            alpha_id="alpha-1",
            bar_frequency="1d",
            evaluated_span=None,
            requested_instruments=None,
            provenance=None,
            row_key=SignalRowKey.AS_OF,
        ),
    )

    stored = backend.read_bytes(f"signals/{stem}.parquet")
    assert pq.ParquetFile(pa.BufferReader(stored)).metadata.num_row_groups == 1
    pd.testing.assert_frame_equal(pd.read_parquet(pa.BufferReader(stored)), frame, check_freq=False)

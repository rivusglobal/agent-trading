"""A generic ``us_equity:`` request joins the score column its serving vendor stored it under."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.infra.storage.alpha_identity import OwnerSegment
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.research.analysis.instrument_key import (
    InstrumentColumnClaim,
    InstrumentSkipReason,
    resolve_instrument_columns,
)
from rivus.core.research.analysis.signal_store import (
    load_signal_score_coverage_view,
    signal_artifact_key,
)
from rivus.core.strategies.pipeline.stored_alpha_scores import StoredScores

PROD_COLUMNS = ("yfinance_equity:SPY", "tiingo_iex:IWM", "tiingo_iex:AAPL")
REQUESTED = ("us_equity:SPY", "us_equity:IWM", "us_equity:AAPL")


def test_generic_requests_join_vendor_prefixed_columns() -> None:
    claims = resolve_instrument_columns(REQUESTED, PROD_COLUMNS)

    assert [(c.instrument_id, c.column, c.reason) for c in claims] == [
        ("us_equity:SPY", "yfinance_equity:SPY", None),
        ("us_equity:IWM", "tiingo_iex:IWM", None),
        ("us_equity:AAPL", "tiingo_iex:AAPL", None),
    ]


def test_exact_match_takes_precedence_over_vendor_variants() -> None:
    (generic_claim,) = resolve_instrument_columns(
        ("us_equity:SPY",),
        ("yfinance_equity:SPY", "tiingo_iex:SPY", "us_equity:SPY"),
    )
    (bare_claim,) = resolve_instrument_columns(
        ("SPY",),
        ("yfinance_equity:SPY", "SPY"),
    )

    assert generic_claim == InstrumentColumnClaim("us_equity:SPY", "us_equity:SPY", None)
    assert bare_claim == InstrumentColumnClaim("SPY", "SPY", None)


def test_vendor_pinned_request_stays_exact() -> None:
    claims = resolve_instrument_columns(
        ("yfinance_equity:SPY", "tiingo_iex:IWM"),
        ("tiingo_iex:SPY", "us_equity:SPY", "SPY", "yfinance_equity:IWM", "us_equity:IWM"),
    )

    assert [(c.instrument_id, c.column, c.reason) for c in claims] == [
        ("yfinance_equity:SPY", None, InstrumentSkipReason.NO_FRAME),
        ("tiingo_iex:IWM", None, InstrumentSkipReason.NO_FRAME),
    ]


def test_two_requests_for_one_stored_column_join_neither() -> None:
    generic_pair = resolve_instrument_columns(("SPY", "us_equity:SPY"), ("tiingo_iex:SPY",))
    mixed_pair = resolve_instrument_columns(
        ("tiingo_iex:SPY", "us_equity:SPY"), ("tiingo_iex:SPY",)
    )

    assert [(c.column, c.reason) for c in generic_pair] == [
        (None, InstrumentSkipReason.AMBIGUOUS_BARE_COLUMN),
        (None, InstrumentSkipReason.AMBIGUOUS_BARE_COLUMN),
    ]
    assert [(c.column, c.reason) for c in mixed_pair] == [
        (None, InstrumentSkipReason.AMBIGUOUS_BARE_COLUMN),
        (None, InstrumentSkipReason.AMBIGUOUS_BARE_COLUMN),
    ]


def test_cross_market_bare_column_collision_joins_neither() -> None:
    collided = resolve_instrument_columns(("us_equity:XLE", "okx_perp:XLE"), ("XLE",))
    assert [(c.instrument_id, c.column, c.reason) for c in collided] == [
        ("us_equity:XLE", None, InstrumentSkipReason.AMBIGUOUS_BARE_COLUMN),
        ("okx_perp:XLE", None, InstrumentSkipReason.AMBIGUOUS_BARE_COLUMN),
    ]

    exact_frees_bare = resolve_instrument_columns(
        ("us_equity:XLE", "okx_perp:XLE"), ("XLE", "okx_perp:XLE")
    )
    assert [(c.instrument_id, c.column, c.reason) for c in exact_frees_bare] == [
        ("us_equity:XLE", "XLE", None),
        ("okx_perp:XLE", "okx_perp:XLE", None),
    ]

    exact_unaffected_by_other_collision = resolve_instrument_columns(
        ("us_equity:XLE", "okx_perp:XLE", "binance_spot:XLE"),
        ("XLE", "okx_perp:XLE"),
    )
    assert [(c.instrument_id, c.column, c.reason) for c in exact_unaffected_by_other_collision] == [
        ("us_equity:XLE", None, InstrumentSkipReason.AMBIGUOUS_BARE_COLUMN),
        ("okx_perp:XLE", "okx_perp:XLE", None),
        ("binance_spot:XLE", None, InstrumentSkipReason.AMBIGUOUS_BARE_COLUMN),
    ]


def test_multiple_vendor_columns_for_generic_request_fail_closed() -> None:
    (generic_claim,) = resolve_instrument_columns(
        ("us_equity:SPY",), ("yfinance_equity:SPY", "tiingo_iex:SPY")
    )
    (bare_claim,) = resolve_instrument_columns(("SPY",), ("yfinance_equity:SPY", "tiingo_iex:SPY"))
    (bare_and_vendor,) = resolve_instrument_columns(
        ("us_equity:SPY",), ("SPY", "yfinance_equity:SPY")
    )
    mixed = resolve_instrument_columns(
        ("us_equity:SPY", "tiingo_iex:SPY"),
        ("yfinance_equity:SPY", "tiingo_iex:SPY"),
    )

    assert generic_claim == InstrumentColumnClaim(
        "us_equity:SPY", None, InstrumentSkipReason.AMBIGUOUS_VENDOR_COLUMN
    )
    assert bare_claim == InstrumentColumnClaim(
        "SPY", None, InstrumentSkipReason.AMBIGUOUS_VENDOR_COLUMN
    )
    assert bare_and_vendor == InstrumentColumnClaim(
        "us_equity:SPY", None, InstrumentSkipReason.AMBIGUOUS_VENDOR_COLUMN
    )
    assert mixed == (
        InstrumentColumnClaim("us_equity:SPY", None, InstrumentSkipReason.AMBIGUOUS_VENDOR_COLUMN),
        InstrumentColumnClaim("tiingo_iex:SPY", "tiingo_iex:SPY", None),
    )


def test_vendor_columns_are_scored_in_the_window(tmp_path: Path) -> None:
    index = pd.date_range("2025-11-06", "2026-11-05", freq="D", tz="UTC", name="timestamp")
    frame = pd.DataFrame(1.0, index=index, columns=list(PROD_COLUMNS))
    (tmp_path / "signals").mkdir()
    frame.to_parquet(tmp_path / "signals" / "alpha.parquet")

    view = load_signal_score_coverage_view(
        "alpha",
        backend=LocalStorageBackend(tmp_path),
        instruments=REQUESTED,
        window=(pd.Timestamp("2025-11-06", tz="UTC"), pd.Timestamp("2026-06-15", tz="UTC")),
    )

    assert view is not None
    assert view.scored_in_window == frozenset(REQUESTED)

    ambiguous_frame = pd.DataFrame(
        1.0, index=index, columns=["yfinance_equity:SPY", "tiingo_iex:SPY", "tiingo_iex:IWM"]
    )
    ambiguous_frame.to_parquet(tmp_path / "signals" / "ambiguous.parquet")

    ambiguous_view = load_signal_score_coverage_view(
        "ambiguous",
        backend=LocalStorageBackend(tmp_path),
        instruments=("us_equity:SPY", "us_equity:IWM"),
        window=(pd.Timestamp("2025-11-06", tz="UTC"), pd.Timestamp("2026-06-15", tz="UTC")),
    )

    assert ambiguous_view is not None
    assert ambiguous_view.scored_in_window == frozenset({"us_equity:IWM"})


def test_stored_scores_and_first_score_ahead_agree_on_ambiguity_and_exact_match(
    tmp_path: Path,
) -> None:
    owner = OwnerSegment("owner-1")
    worldview_id = "wv-1"
    alpha_id = "alpha-1"
    index = pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC", name="timestamp")
    backend = LocalStorageBackend(tmp_path)
    key = signal_artifact_key(owner=owner, worldview_id=worldview_id, alpha_id=alpha_id)
    artifact_path = tmp_path / key
    artifact_path.parent.mkdir(parents=True, exist_ok=True)

    multi_vendor = pd.DataFrame(
        {
            "yfinance_equity:SPY": [np.nan, np.nan, 1.0],
            "tiingo_iex:SPY": [np.nan, 2.0, 2.0],
            "tiingo_iex:IWM": [np.nan, 3.0, 3.0],
        },
        index=index,
    )
    multi_vendor.to_parquet(artifact_path)

    ctx = cast(
        DataContext,
        SimpleNamespace(
            timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            universe=SimpleNamespace(active=lambda: ("us_equity:SPY", "us_equity:IWM")),
            bar_grid=SimpleNamespace(bar_frequency=Frequency.D_1),
        ),
    )
    scores = StoredScores(
        alpha_ids=(alpha_id,), owner=owner, worldview_id=worldview_id, backend=backend
    )
    bar_scores = scores.scores_at(ctx)
    assert (
        bar_scores.skipped["us_equity:SPY"].reason is InstrumentSkipReason.AMBIGUOUS_VENDOR_COLUMN
    )
    assert "us_equity:IWM" in bar_scores.values
    assert scores.first_score_ahead(alpha_id, "us_equity:SPY", ctx) is None
    assert scores.first_score_ahead(alpha_id, "us_equity:IWM", ctx) == pd.Timestamp(
        "2026-01-02", tz="UTC"
    )

    exact_nan_with_vendor = pd.DataFrame(
        {
            "us_equity:SPY": [np.nan, np.nan, np.nan],
            "yfinance_equity:SPY": [np.nan, 4.0, 4.0],
        },
        index=index,
    )
    exact_nan_with_vendor.to_parquet(artifact_path)

    exact_scores = StoredScores(
        alpha_ids=(alpha_id,), owner=owner, worldview_id=worldview_id, backend=backend
    )
    exact_bar = exact_scores.scores_at(ctx)
    assert "us_equity:SPY" in exact_bar.values
    assert np.isnan(exact_bar.values["us_equity:SPY"][0])
    assert exact_scores.first_score_ahead(alpha_id, "us_equity:SPY", ctx) is None


def test_wide_range_signal_coverage_view_coalesces_range_reads_and_preserves_verdicts(
    tmp_path: Path,
) -> None:
    import pytest

    from rivus.core.infra.storage.base import RangeReadBackend, RangeReadStat
    from rivus.core.infra.storage.range_reads.errors import RangeReadVersionChangedError
    from rivus.core.research.analysis.signal_store import (
        load_signal_score_footer_bytes,
        load_signal_score_row_count,
    )

    index = pd.date_range("2026-01-01", periods=30, freq="D", tz="UTC", name="timestamp")
    n_cols = 710
    cols = [f"ashare_equity:{600000 + i:06d}.SH" for i in range(n_cols)]
    data = np.full((len(index), n_cols), np.nan, dtype=np.float64)
    data[5:20, :500] = 1.25
    data[10, 500] = np.inf
    data[0, 501] = 2.0
    frame = pd.DataFrame(data, index=index, columns=cols)
    (tmp_path / "signals").mkdir()
    parquet_path = tmp_path / "signals" / "wide.parquet"
    frame.to_parquet(parquet_path)
    payload = parquet_path.read_bytes()

    class _CountingRangeBackend(LocalStorageBackend):
        def __init__(self, root: Path) -> None:
            super().__init__(root)
            self.exists_calls = 0
            self.stat_calls = 0
            self.range_calls = 0
            self.version = "etag-v1"
            self.bump_after_reads: int | None = None

        def range_reader(self) -> RangeReadBackend:
            return self

        def exists(self, key: str) -> bool:
            self.exists_calls += 1
            return super().exists(key)

        def stat(self, key: str) -> RangeReadStat:
            self.stat_calls += 1
            if not super().exists(key):
                raise FileNotFoundError(key)
            return RangeReadStat(size=len(payload), version=self.version)

        def read_range(self, key: str, offset: int, length: int, version: str) -> bytes:
            self.range_calls += 1
            if self.bump_after_reads is not None and self.range_calls >= self.bump_after_reads:
                raise RangeReadVersionChangedError(f"{key} changed")
            if version != self.version:
                raise RangeReadVersionChangedError(f"{key} changed")
            return payload[offset : offset + length]

        def read_bytes(self, key: str) -> bytes:
            raise AssertionError("RangeReadBackend must not download the whole parquet")

    backend = _CountingRangeBackend(tmp_path)
    window = (pd.Timestamp("2026-01-05", tz="UTC"), pd.Timestamp("2026-01-25", tz="UTC"))

    assert load_signal_score_footer_bytes("wide", backend=backend) > 0
    assert load_signal_score_row_count("wide", backend=backend) == len(index)
    assert (
        load_signal_score_coverage_view("missing", backend=backend, instruments=cols, window=window)
        is None
    )
    assert load_signal_score_row_count("missing", backend=backend) == 0
    assert load_signal_score_footer_bytes("missing", backend=backend) == 0

    backend.exists_calls = 0
    backend.range_calls = 0
    view = load_signal_score_coverage_view("wide", backend=backend, instruments=cols, window=window)
    assert view is not None
    assert backend.exists_calls == 0
    assert backend.range_calls <= 5
    expected_scored = frozenset(cols[:501])
    assert view.scored_in_window == expected_scored
    assert cols[501] not in view.scored_in_window
    assert cols[709] not in view.scored_in_window
    assert len(view.index) == len(index)

    backend.range_calls = 0
    backend.bump_after_reads = 2
    with pytest.raises(RangeReadVersionChangedError):
        load_signal_score_coverage_view("wide", backend=backend, instruments=cols, window=window)

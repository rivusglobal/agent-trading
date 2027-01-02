"""Untradable-span classification: halts and covered bar-free spans vs missing vendor bars."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from rivus.core.contracts.backtest_result_metadata import (
    BacktestResultMetadata,
    backtest_result_metadata_from_dict,
)
from rivus.core.contracts.untradable_span import UntradableReason, UntradableSpan
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.market_data.closure.universe_skip import (
    record_untradable_spans,
    universe_summary_fields,
)

_T0 = datetime(2024, 1, 2, tzinfo=timezone.utc)
_T1 = datetime(2024, 1, 5, tzinfo=timezone.utc)
_T2 = datetime(2024, 1, 10, tzinfo=timezone.utc)


def _config(instruments: list[str]) -> RivusConfig:
    return RivusConfig(
        mode="backtest",
        instruments=list(instruments),
        bar_frequencies=["1d"],
        primary_frequency="1d",
        backtest_result_metadata=BacktestResultMetadata(
            job_id="job-1",
            strategy_runtime_id="job-1",
            strategy_id="strat-1",
            strategy_name="strat-1",
            user_id="user-1",
            worldview_id="wv-1",
            backtest_start="2024-01-01",
            backtest_end="2024-01-31",
            backtest_results_subdir="user-1/wv-1/job-1",
        ),
    )


@pytest.mark.parametrize("reason", list(UntradableReason))
def test_untradable_span_round_trips_every_reason(reason: UntradableReason) -> None:
    span = UntradableSpan("sym:A", "1d", _T0, _T1, reason)
    assert UntradableSpan.from_row(span.to_row()) == span


@pytest.mark.parametrize(
    ("reason", "expected_label"),
    [
        (
            UntradableReason.NO_TRADING_OR_DATA,
            "1 of 3 instruments had bar-free sessions (no trading or no data)",
        ),
        (
            UntradableReason.SUSPENDED,
            "1 of 3 instruments suspended",
        ),
    ],
)
def test_halt_and_covered_bar_free_spans_are_informative_without_partial_universe(
    reason: UntradableReason, expected_label: str
) -> None:
    cfg = _config(["sym:A", "sym:B", "sym:C"])
    record_untradable_spans(cfg, 3, [UntradableSpan("sym:A", "1d", _T0, _T1, reason)])
    metadata = cfg.backtest_result_metadata
    assert metadata is not None
    assert metadata.partial_universe is None
    assert backtest_result_metadata_from_dict(metadata.to_dict()) == metadata

    summary = universe_summary_fields(metadata)
    assert "partial_universe" not in summary
    assert "partial_universe_label" not in summary
    assert summary["untradable_spans_label"] == expected_label
    assert "not edge evidence" not in summary["untradable_spans_label"]
    assert summary["untradable_spans"] == [
        {
            "instrument_id": "sym:A",
            "frequency": "1d",
            "start": _T0.isoformat(),
            "end": _T1.isoformat(),
            "reason": reason.value,
        }
    ]
    assert summary["tradable_coverage"] == [
        {"from": datetime(2024, 1, 1, tzinfo=timezone.utc).isoformat(), "tradable": 3},
        {"from": _T0.isoformat(), "tradable": 2},
        {"from": _T1.isoformat(), "tradable": 3},
    ]


def test_proven_no_vendor_bars_still_marks_partial_and_excludes_halted_from_gapped_count() -> None:
    cfg = _config(["sym:A", "sym:B", "sym:C", "sym:D"])
    record_untradable_spans(
        cfg,
        4,
        [
            UntradableSpan("sym:A", "1d", _T0, _T1, UntradableReason.NO_VENDOR_BARS),
            UntradableSpan("sym:B", "1d", _T0, _T1, UntradableReason.NO_TRADING_OR_DATA),
            UntradableSpan("sym:C", "1d", _T1, _T2, UntradableReason.SUSPENDED),
        ],
    )
    metadata = cfg.backtest_result_metadata
    assert metadata is not None
    assert metadata.partial_universe is True

    summary = universe_summary_fields(metadata)
    assert summary["partial_universe"] is True
    assert summary["partial_universe_label"] == (
        "partial universe: 3 of 4 instruments; not edge evidence"
    )
    assert summary["untradable_spans_label"] == (
        "1 of 4 instruments suspended; "
        "1 of 4 instruments had bar-free sessions (no trading or no data)"
    )


def test_listing_and_delisting_spans_alone_emit_no_partial_or_halt_label() -> None:
    cfg = _config(["sym:A", "sym:B"])
    record_untradable_spans(
        cfg,
        2,
        [
            UntradableSpan("sym:A", "1d", _T0, _T1, UntradableReason.NOT_YET_LISTED),
            UntradableSpan("sym:B", "1d", _T1, None, UntradableReason.DELISTED),
        ],
    )
    metadata = cfg.backtest_result_metadata
    assert metadata is not None
    summary = universe_summary_fields(metadata)
    assert "partial_universe" not in summary
    assert "partial_universe_label" not in summary
    assert "untradable_spans_label" not in summary

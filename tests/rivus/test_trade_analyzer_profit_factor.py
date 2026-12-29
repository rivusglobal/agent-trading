"""Post-fee profit factor invariants for TradeAnalyzer."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from rivus.core.contracts.portfolio import Trade
from rivus.core.research.analysis.trade.analyzer import TradeAnalyzer

_T0 = datetime(2026, 1, 5, tzinfo=timezone.utc)


def _round_trip(
    index: int,
    entry: str,
    exit_price: str,
    qty: str,
    fee_each_leg: str,
) -> list[Trade]:
    return [
        Trade(
            trade_id=f"{index}-0",
            instrument_id=f"X{index}",
            quantity=Decimal(qty),
            price=Decimal(entry),
            timestamp=_T0 + timedelta(days=index),
            fees=Decimal(fee_each_leg),
        ),
        Trade(
            trade_id=f"{index}-1",
            instrument_id=f"X{index}",
            quantity=-Decimal(qty),
            price=Decimal(exit_price),
            timestamp=_T0 + timedelta(days=index, hours=1),
            fees=Decimal(fee_each_leg),
        ),
    ]


def test_profit_factor_uses_post_fee_net_pnl_for_both_sums() -> None:
    """5 wins (+10 gross, +6 net) and 5 losses (-8 gross, -12 net): net PF is 0.50, not 1.25."""
    trips = [
        *_round_trip(0, "100", "110", "1", "2"),
        *_round_trip(1, "100", "110", "1", "2"),
        *_round_trip(2, "100", "110", "1", "2"),
        *_round_trip(3, "100", "110", "1", "2"),
        *_round_trip(4, "100", "110", "1", "2"),
        *_round_trip(5, "100", "92", "1", "2"),
        *_round_trip(6, "100", "92", "1", "2"),
        *_round_trip(7, "100", "92", "1", "2"),
        *_round_trip(8, "100", "92", "1", "2"),
        *_round_trip(9, "100", "92", "1", "2"),
    ]

    summary = TradeAnalyzer().analyze(trips, Decimal("10000")).summary

    assert summary.total_pnl == Decimal("-30")
    assert (summary.winning_trades, summary.losing_trades) == (5, 5)
    assert summary.profit_factor == pytest.approx(0.5)


def test_profit_factor_does_not_cancel_gross_losses_with_fee_induced_loser() -> None:
    """A trade that gained +10 gross but lost -10 after fees must add to losses, not cancel -10."""
    trips = [
        *_round_trip(0, "100", "200", "1", "0.5"),  # gross +100, net +99
        *_round_trip(1, "100", "90", "1", "0.5"),  # gross -10, net -11
        *_round_trip(2, "100", "110", "1", "10"),  # gross +10, net -10
    ]

    summary = TradeAnalyzer().analyze(trips, Decimal("10000")).summary

    assert (summary.winning_trades, summary.losing_trades) == (1, 2)
    assert summary.profit_factor == pytest.approx(99.0 / 21.0)


def test_profit_factor_all_winners_is_inf_and_all_breakeven_is_zero() -> None:
    winners = [*_round_trip(0, "100", "110", "1", "1"), *_round_trip(1, "100", "105", "1", "1")]
    zero_fee_breakeven = _round_trip(0, "100", "100", "1", "0")
    fee_breakeven = _round_trip(0, "100", "102", "1", "1")
    analyzer = TradeAnalyzer()

    assert analyzer.analyze(winners, Decimal("10000")).summary.profit_factor == float("inf")
    assert analyzer.analyze(zero_fee_breakeven, Decimal("10000")).summary.profit_factor == 0.0
    assert analyzer.analyze(fee_breakeven, Decimal("10000")).summary.profit_factor == 0.0

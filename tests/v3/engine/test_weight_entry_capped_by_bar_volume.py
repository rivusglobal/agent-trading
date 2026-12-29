"""A 10%-of-equity binary entry buys no more than its bar traded.

Each case is a recorded entry that risked less than 1,000: ``traded`` is the venue's volume for that
15 s bar as the engine saw it (Polymarket public trades), and equals the recorded fill.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from rivus.core.contracts.signal import Signal, SignalType
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.orders.types import MarketFillRequest
from rivus.core.trading.engine.signal_processor import SignalProcessor

_AT = datetime(2026, 12, 13, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "case",
    [
        # game, weight, price, equity (10,000 + P&L closed so far), traded, risked
        ("den-uta", "-0.1", 0.14, "10068.18", "928.988572", 799),
        ("atl-por", "-0.1", 0.12, "10068.18", "661.36", 582),
        ("tor-okc", "0.1", 0.72, "10199.27", "382.142858", 275),
        ("det-ind", "0.1", 0.70, "10175.71", "688.111112", 482),
        ("nop-sac", "-0.1", 0.11, "9917.07", "574.91", 512),
    ],
)
def test_a_thin_bar_cuts_the_entry_to_its_volume(
    case: tuple[str, str, float, str, str, int],
) -> None:
    game, weight, price, equity, traded, risked = case
    instrument = f"polymarket_nba:{game}"
    signal = Signal(
        signal_id=game,
        strategy_id="v2s",
        instrument_id=instrument,
        timestamp=_AT,
        confidence=1.0,
        signal_type=SignalType.TARGET_WEIGHT,
        value=Decimal(weight),
    )
    wanted = SignalProcessor().target_quantity(signal, Decimal(equity), Decimal(str(price)))
    assert wanted is not None
    unit_cost = price if wanted > 0 else 1 - price
    assert float(abs(wanted)) * unit_cost == pytest.approx(0.1 * float(equity))

    bar = Bar(
        instrument_id=instrument,
        timestamp=_AT,
        frequency=Frequency.S_15,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=float(traded),
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=5.0)
    )
    result = adapter.try_fill_market_order(
        MarketFillRequest(instrument, game, wanted, reduce_only=False), bar, _AT
    )

    assert result.trade is not None and result.partial
    assert abs(result.trade.quantity) == Decimal(traded)
    assert result.trade.ordered_quantity == wanted
    paid = float(result.trade.price)
    assert round(float(traded) * (paid if wanted > 0 else 1 - paid)) == risked

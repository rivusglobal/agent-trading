"""Saved-backtest checkpoint round-trip tests for Bar and Frequency."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from rivus.core.backtesting.bar_snapshot import BarSnapshot
from rivus.core.backtesting.checkpoint_codec import (
    decode_checkpoint_value,
    encode_checkpoint_value,
)
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.market_data.bars.bar_builder import Bar, Frequency

_TS = datetime(2026, 7, 1, 12, 0, 0, tzinfo=timezone.utc)


def test_bar_checkpoint_codec_uses_module_agnostic_class_name_and_roundtrips() -> None:
    """Bar encodes under class name 'Bar' (not module path) and round-trips through JSON."""
    bar = Bar(
        instrument_id="okx_perp:BTC-USDT-SWAP",
        timestamp=_TS,
        frequency=Frequency.H_1,
        open=Decimal("64000.5"),
        high=Decimal("64500.25"),
        low=Decimal("63800.0"),
        close=Decimal("64250.75"),
        volume=Decimal("125.5"),
        trade_count=412,
        vwap=Decimal("64190.125"),
        is_sealed=True,
        quote_volume=float("nan"),
        base_volume=125.5,
        buy_volume=70.25,
        sell_volume=55.25,
    )
    snapshot = BarSnapshot(
        timestamp=_TS,
        bar_index=0,
        bar=bar,
        signals_generated=[],
        signals_suppressed=[],
        suppression_reasons=[],
        trades_filled=[],
        pending_orders=[],
        orders_expired=[],
        portfolio=Portfolio(timestamp=_TS, cash=Decimal("10000"), positions={}),
        equity=Decimal("10000"),
    )

    encoded = encode_checkpoint_value(snapshot)
    wire = json.dumps(encoded)
    assert "enriched_bars" not in wire
    assert "bar_builder" not in wire

    assert isinstance(encoded, dict)
    encoded_bar = encoded["fields"]["bar"]
    assert encoded_bar["$type"] == "Bar"
    assert encoded_bar["fields"]["frequency"] == {"$enum": "Frequency", "value": "1h"}

    restored = decode_checkpoint_value(json.loads(wire))
    assert isinstance(restored, BarSnapshot)
    restored_bar = restored.bar
    assert isinstance(restored_bar, Bar)
    assert restored_bar == bar
    assert restored_bar.frequency is Frequency.H_1
    assert math.isnan(restored_bar.quote_volume)
    assert restored_bar.base_volume == pytest.approx(125.5)
    assert restored_bar.buy_volume == pytest.approx(70.25)
    assert restored_bar.sell_volume == pytest.approx(55.25)


def test_legacy_saved_backtest_bar_payload_without_buy_sell_volume_decodes() -> None:
    """A pre-move saved-backtest JSON payload decodes into bars.bar_builder.Bar."""
    legacy_payload = {
        "$type": "Bar",
        "fields": {
            "instrument_id": "coinbase_spot:ETH-USD",
            "timestamp": {"$datetime": "2025-11-15T00:00:00+00:00"},
            "frequency": {"$enum": "Frequency", "value": "1m"},
            "open": 3100.0,
            "high": 3110.5,
            "low": 3095.25,
            "close": 3105.0,
            "volume": 42.0,
            "trade_count": 19,
            "vwap": 3102.75,
            "is_sealed": True,
            "quote_volume": {"$float": "nan"},
            "base_volume": {"$float": "nan"},
            "split_factor": {"$float": "nan"},
        },
    }

    restored = decode_checkpoint_value(legacy_payload)
    assert isinstance(restored, Bar)
    assert type(restored).__module__ == "rivus.core.market_data.bars.bar_builder"
    assert restored.instrument_id == "coinbase_spot:ETH-USD"
    assert restored.frequency is Frequency.M_1
    assert restored.close == pytest.approx(3105.0)
    assert math.isnan(restored.buy_volume)
    assert math.isnan(restored.sell_volume)

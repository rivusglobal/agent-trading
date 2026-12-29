"""Per-prefix fee, slippage, and participation-rate overrides across engine & config."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rivus.core.contracts.portfolio import Portfolio
from rivus.core.infra.config.errors import ConfigValidationError
from rivus.core.infra.config.fields import KNOWN_CONFIG_FIELDS
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.strategies.param_schema import UNLIFTED_ENGINE_CONFIG_PARAM_NAMES
from rivus.core.strategies.pipeline.order_type import OrderType
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.fee.model import FeeModelConfig, FeeModelKind
from rivus.core.trading.engine.fill.allowance import validate_participation_rate
from rivus.core.trading.engine.orders.limit_request import LimitFillRequest
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.orders.types import MarketFillRequest
from rivus.core.trading.engine.risk.pre_trade_limits import pre_trade_limits_for_leverage
from rivus.core.trading.engine.simulation_exchange import SimulationExchange
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.realtime.runtime_components import create_runtime_components

D = Decimal
_T0 = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)


def _bar(
    instrument_id: str,
    step: int = 0,
    *,
    price: float = 100.0,
    spread: float = 5.0,
    volume: float = 100.0,
) -> Bar:
    return Bar(
        instrument_id=instrument_id,
        frequency=Frequency.H_1,
        timestamp=_T0 + timedelta(hours=step),
        open=price,
        high=price + spread,
        low=price - spread,
        close=price,
        volume=volume,
        trade_count=10,
        vwap=price,
        is_sealed=True,
    )


def _base_rivus_config(**overrides: object) -> RivusConfig:
    defaults: dict[str, Any] = {
        "mode": "backtest",
        "exchange": "okx",
        "instruments": ["okx_perp:OPENAI-USDT-SWAP"],
        "strategy_name": "test_strategy",
        "strategy_params": {},
        "bar_frequencies": ["1h"],
        "primary_frequency": "1h",
        "backtest_start": _T0.isoformat(),
        "backtest_end": (_T0 + timedelta(days=1)).isoformat(),
        "max_historical_bars": 200,
        "limit_order_ttl_bars": 2,
    }
    defaults.update(overrides)
    return RivusConfig(**defaults)


def test_adapter_applies_per_prefix_overrides_across_order_types_and_falls_back() -> None:
    okx_model = FeeModelConfig(kind=FeeModelKind.FLAT_BPS, taker_rate=5.0, maker_rebate_rate=1.0)
    hl_model = FeeModelConfig(kind=FeeModelKind.FLAT_BPS, taker_rate=12.0, maker_rate=3.0)
    global_model = FeeModelConfig(kind=FeeModelKind.FLAT_BPS, taker_rate=4.0, maker_rate=2.0)

    fee_overrides = {"okx_perp": okx_model, "hyperliquid_perp": hl_model}
    slip_overrides = {"okx_perp": 2.0, "hyperliquid_perp": 20.0}
    part_overrides: dict[str, Decimal | float] = {"okx_perp": 0.5, "hyperliquid_perp": D("0.1")}

    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=2.0,
            fees_taker_bps=4.0,
            slippage_bps=7.0,
            fee_model=global_model,
            max_participation_rate=D("0.25"),
            fee_model_by_prefix=fee_overrides,
            slippage_bps_by_prefix=slip_overrides,
            max_participation_rate_by_prefix=part_overrides,
        )
    )

    # Mutating caller dicts after construction cannot alter adapter behavior.
    fee_overrides["okx_perp"] = hl_model
    slip_overrides["hyperliquid_perp"] = 99.0
    part_overrides["hyperliquid_perp"] = 1.0

    # Market fill on hyperliquid_perp: 10% of 100 = 10 qty, +20 bps slip, 12 bps taker fee.
    hl_res = adapter.try_fill_market_order(
        MarketFillRequest("hyperliquid_perp:vntl:OPENAI", "ord-1", D("50"), False),
        _bar("hyperliquid_perp:vntl:OPENAI", price=200.0, volume=100.0),
        _T0,
    )
    assert hl_res.filled and hl_res.partial and hl_res.trade is not None
    assert hl_res.trade.quantity == D("10")
    assert hl_res.remaining_quantity == D("40")
    assert hl_res.trade.price == D("200") * (D("1") + D("20") / D("10000"))
    assert hl_res.trade.slippage_bps == D("20.0")
    assert hl_res.trade.fees == D("10") * hl_res.trade.price * D("12") / D("10000")

    # Limit fill on okx_perp: 50% of 100 = 50 qty, 0 slippage, -1 bps maker rebate credit.
    okx_res = adapter.try_fill_limit_order(
        LimitFillRequest("okx_perp:OPENAI-USDT-SWAP", "ord-2", D("60"), D("100"), False),
        _bar("okx_perp:OPENAI-USDT-SWAP", price=100.0, spread=2.0, volume=100.0),
        _T0,
    )
    assert okx_res.filled and okx_res.partial and okx_res.trade is not None
    assert okx_res.trade.quantity == D("50")
    assert okx_res.remaining_quantity == D("10")
    assert okx_res.trade.price == D("100")
    assert okx_res.trade.slippage_bps == D("0")
    assert okx_res.trade.fees == -(D("50") * D("100") * D("1") / D("10000"))

    # Market-on-close fill on okx_perp: 2 bps slip, 5 bps taker fee, 50% cap.
    moc_res = adapter.try_fill_market_order_on_close(
        "okx_perp:OPENAI-USDT-SWAP",
        "ord-3",
        D("-80"),
        _bar("okx_perp:OPENAI-USDT-SWAP", price=100.0, volume=100.0),
        _T0,
    )
    assert moc_res.filled and moc_res.partial and moc_res.trade is not None
    assert moc_res.trade.quantity == D("-50")
    assert moc_res.trade.price == D("100") * (D("1") - D("2") / D("10000"))
    assert moc_res.trade.slippage_bps == D("2.0")
    assert moc_res.trade.fees == D("50") * moc_res.trade.price * D("5") / D("10000")

    # Pure stop sell on hyperliquid_perp: 20 bps adverse slip, 12 bps taker fee, 10% cap.
    stop_res = adapter.try_fill_stop_order(
        StopFillRequest("hyperliquid_perp:vntl:OPENAI", "ord-4", D("-30"), D("100"), None),
        _bar("hyperliquid_perp:vntl:OPENAI", price=100.0, spread=5.0, volume=100.0),
        _T0,
    )
    assert stop_res.filled and stop_res.partial and stop_res.trade is not None
    assert stop_res.trade.quantity == D("-10")
    assert stop_res.trade.price == D("100") * (D("1") - D("20") / D("10000"))
    assert stop_res.trade.slippage_bps == D("20.0")
    assert stop_res.trade.fees == D("10") * stop_res.trade.price * D("12") / D("10000")

    # Unmapped prefix and unprefixed instrument both fall back to global settings.
    for fallback_id in ("binance_perp:BTC-USDT-SWAP", "BARE_SYMBOL"):
        fb_res = adapter.try_fill_market_order(
            MarketFillRequest(fallback_id, "ord-fb", D("40"), False),
            _bar(fallback_id, price=100.0, volume=100.0),
            _T0,
        )
        assert fb_res.filled and fb_res.partial and fb_res.trade is not None
        assert fb_res.trade.quantity == D("25")
        assert fb_res.trade.price == D("100") * (D("1") + D("7") / D("10000"))
        assert fb_res.trade.slippage_bps == D("7.0")
        assert fb_res.trade.fees == D("25") * fb_res.trade.price * D("4") / D("10000")


def test_zero_slippage_override_does_not_fall_back_to_global() -> None:
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=2.0,
            fees_taker_bps=4.0,
            slippage_bps=7.0,
            slippage_bps_by_prefix={"okx_perp": 0.0},
        )
    )
    requested_price = D("100")

    okx_res = adapter.try_fill_market_order(
        MarketFillRequest("okx_perp:OPENAI-USDT-SWAP", "ord-zero", D("10"), False),
        _bar("okx_perp:OPENAI-USDT-SWAP", price=float(requested_price), volume=100.0),
        _T0,
    )
    assert okx_res.filled and okx_res.trade is not None
    assert okx_res.trade.slippage_bps == D("0.0")
    assert okx_res.trade.price == requested_price

    fallback_res = adapter.try_fill_market_order(
        MarketFillRequest("binance_perp:BTC-USDT-SWAP", "ord-fb", D("10"), False),
        _bar("binance_perp:BTC-USDT-SWAP", price=float(requested_price), volume=100.0),
        _T0,
    )
    assert fallback_res.filled and fallback_res.trade is not None
    assert fallback_res.trade.slippage_bps == D("7.0")
    assert fallback_res.trade.price == requested_price * (D("1") + D("7") / D("10000"))


def test_paper_create_runtime_components_forwards_per_prefix_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RIVUS_ENGINE_ID", raising=False)
    fee_map = {
        "hyperliquid_perp": FeeModelConfig(
            kind=FeeModelKind.FLAT_BPS, taker_rate=12.0, maker_rate=2.0
        ),
    }
    slip_map = {"hyperliquid_perp": 25.0}
    part_map = {"hyperliquid_perp": D("0.1")}
    paper_cfg = _base_rivus_config(
        mode="paper",
        fees_bps=4.0,
        fees_maker_bps=2.0,
        slippage_bps=7.0,
        max_participation_rate=D("0.25"),
        fee_model_by_prefix=fee_map,
        slippage_bps_by_prefix=slip_map,
        max_participation_rate_by_prefix=part_map,
    )

    components = create_runtime_components(config=paper_cfg, runner=cast(Any, None))
    assert isinstance(components.execution_adapter, SimulatedAdapter)

    hl_res = components.execution_adapter.try_fill_market_order(
        MarketFillRequest("hyperliquid_perp:vntl:OPENAI", "ord-hl", D("50"), False),
        _bar("hyperliquid_perp:vntl:OPENAI", price=200.0, volume=100.0),
        _T0,
    )
    assert hl_res.filled and hl_res.partial and hl_res.trade is not None
    assert hl_res.trade.quantity == D("10")
    assert hl_res.trade.price == D("200") * (D("1") + D("25") / D("10000"))
    assert hl_res.trade.slippage_bps == D("25.0")
    assert hl_res.trade.fees == D("10") * hl_res.trade.price * D("12") / D("10000")

    fb_res = components.execution_adapter.try_fill_market_order(
        MarketFillRequest("binance_perp:BTC-USDT-SWAP", "ord-bn", D("50"), False),
        _bar("binance_perp:BTC-USDT-SWAP", price=100.0, volume=100.0),
        _T0,
    )
    assert fb_res.filled and fb_res.partial and fb_res.trade is not None
    assert fb_res.trade.quantity == D("25")
    assert fb_res.trade.price == D("100") * (D("1") + D("7") / D("10000"))
    assert fb_res.trade.slippage_bps == D("7.0")
    assert fb_res.trade.fees == D("25") * fb_res.trade.price * D("4") / D("10000")


def test_venue_schedule_in_fee_model_by_prefix_requires_fee_rates() -> None:
    schedule_model = FeeModelConfig(kind=FeeModelKind.VENUE_SCHEDULE, taker_rate=0.0)
    with pytest.raises(ValueError, match="fee_rates must be supplied"):
        SimulatedAdapter(SimulatedFillSettings(fee_model_by_prefix={"polymarket": schedule_model}))


@pytest.mark.parametrize(
    "bad_key", ["", "   ", " okx_perp", "okx_perp ", "okx_perp:BTC", 123, None]
)
def test_invalid_prefix_keys_rejected_in_engine_config_and_adapter(bad_key: object) -> None:
    model = FeeModelConfig(kind=FeeModelKind.FLAT_BPS, taker_rate=5.0)
    with pytest.raises(ValueError, match="fee_model_by_prefix"):
        EngineConfig(fee_model_by_prefix=cast(Any, {bad_key: model}))
    with pytest.raises(ValueError, match="slippage_bps_by_prefix"):
        EngineConfig(slippage_bps_by_prefix=cast(Any, {bad_key: 5.0}))
    with pytest.raises(ValueError, match="max_participation_rate_by_prefix"):
        EngineConfig(max_participation_rate_by_prefix=cast(Any, {bad_key: 0.5}))
    with pytest.raises(ValueError, match="fee_model_by_prefix"):
        SimulatedAdapter(SimulatedFillSettings(fee_model_by_prefix=cast(Any, {bad_key: model})))


@pytest.mark.parametrize(
    "bad_slip",
    [-0.01, -5.0, 10000.0, 15000.0, float("nan"), float("inf"), float("-inf"), True, "5"],
)
def test_invalid_slippage_bps_by_prefix_rejected(bad_slip: object) -> None:
    with pytest.raises(ValueError, match="slippage_bps_by_prefix"):
        EngineConfig(slippage_bps_by_prefix=cast(Any, {"okx_perp": bad_slip}))
    with pytest.raises(ValueError, match="slippage_bps_by_prefix"):
        SimulatedAdapter(
            SimulatedFillSettings(slippage_bps_by_prefix=cast(Any, {"okx_perp": bad_slip}))
        )


@pytest.mark.parametrize(
    "bad_rate",
    [
        0.0,
        -0.1,
        1.01,
        float("nan"),
        float("inf"),
        float("-inf"),
        D("0"),
        D("-0.5"),
        D("1.1"),
        D("NaN"),
        D("Infinity"),
        True,
        "0.5",
    ],
)
def test_invalid_max_participation_rate_by_prefix_rejected(bad_rate: object) -> None:
    with pytest.raises(ValueError):
        EngineConfig(max_participation_rate_by_prefix=cast(Any, {"okx_perp": bad_rate}))
    with pytest.raises(ValueError):
        SimulatedAdapter(
            SimulatedFillSettings(
                max_participation_rate_by_prefix=cast(Any, {"okx_perp": bad_rate})
            )
        )


def test_non_finite_decimal_rejected_by_validate_participation_rate() -> None:
    with pytest.raises(ValueError, match="max_participation_rate"):
        validate_participation_rate(D("NaN"))
    with pytest.raises(ValueError, match="max_participation_rate"):
        validate_participation_rate(D("Infinity"))


def test_invalid_fee_model_entry_and_non_mapping_rejected() -> None:
    raw_model = {"kind": "flat_bps", "taker_rate": 5.0}
    with pytest.raises(ValueError, match="FeeModelConfig"):
        EngineConfig(fee_model_by_prefix=cast(Any, {"okx_perp": raw_model}))
    with pytest.raises(ValueError, match="mapping"):
        EngineConfig(fee_model_by_prefix=cast(Any, ["okx_perp"]))
    with pytest.raises(ValueError, match="mapping"):
        EngineConfig(slippage_bps_by_prefix=cast(Any, [5.0]))
    with pytest.raises(ValueError, match="mapping"):
        EngineConfig(max_participation_rate_by_prefix=cast(Any, [0.5]))


def test_rivus_config_round_trip_validation_and_backward_compatibility() -> None:
    for key in (
        "fee_model_by_prefix",
        "slippage_bps_by_prefix",
        "max_participation_rate_by_prefix",
    ):
        assert key in KNOWN_CONFIG_FIELDS
        assert key in UNLIFTED_ENGINE_CONFIG_PARAM_NAMES

    default_cfg = _base_rivus_config()
    default_dict = default_cfg.to_dict()
    assert "fee_model_by_prefix" not in default_dict
    assert "slippage_bps_by_prefix" not in default_dict
    assert "max_participation_rate_by_prefix" not in default_dict

    payload = default_dict | {
        "fee_model_by_prefix": {
            "okx_perp": {"kind": "flat_bps", "taker_rate": 5.0, "maker_rebate_rate": 1.0},
            "hyperliquid_perp": {"kind": "flat_bps", "taker_rate": 10.0, "maker_rate": 2.0},
        },
        "slippage_bps_by_prefix": {"okx_perp": 3.0, "hyperliquid_perp": "15.5"},
        "max_participation_rate_by_prefix": {"okx_perp": "0.5", "hyperliquid_perp": 0.1},
    }
    loaded = RivusConfig.from_dict(payload)
    loaded.validate()

    assert loaded.fee_model_by_prefix == {
        "okx_perp": FeeModelConfig(
            kind=FeeModelKind.FLAT_BPS, taker_rate=5.0, maker_rebate_rate=1.0
        ),
        "hyperliquid_perp": FeeModelConfig(
            kind=FeeModelKind.FLAT_BPS, taker_rate=10.0, maker_rate=2.0
        ),
    }
    assert loaded.slippage_bps_by_prefix == {"okx_perp": 3.0, "hyperliquid_perp": 15.5}
    assert loaded.max_participation_rate_by_prefix == {
        "okx_perp": D("0.5"),
        "hyperliquid_perp": D("0.1"),
    }

    round_tripped = RivusConfig.from_dict(loaded.to_dict())
    assert round_tripped.fee_model_by_prefix == loaded.fee_model_by_prefix
    assert round_tripped.slippage_bps_by_prefix == loaded.slippage_bps_by_prefix
    assert round_tripped.max_participation_rate_by_prefix == loaded.max_participation_rate_by_prefix

    live_cfg = _base_rivus_config(
        mode="live",
        max_participation_rate_by_prefix={"okx_perp": D("0.2")},
    )
    with pytest.raises(ConfigValidationError, match="max_participation_rate_by_prefix"):
        live_cfg.validate()

    paper_cfg = _base_rivus_config(
        mode="paper",
        max_participation_rate_by_prefix={"okx_perp": D("0.2")},
    )
    paper_cfg.validate()

    bad_fee_dict = {"": {"kind": "flat_bps", "taker_rate": 5.0}}
    with pytest.raises(ConfigValidationError, match="fee_model_by_prefix"):
        RivusConfig.from_dict(default_dict | {"fee_model_by_prefix": bad_fee_dict})
    with pytest.raises(ConfigValidationError, match="slippage_bps_by_prefix"):
        RivusConfig.from_dict(default_dict | {"slippage_bps_by_prefix": {"okx_perp": -1.0}})
    with pytest.raises(ConfigValidationError, match="max_participation_rate_by_prefix"):
        RivusConfig.from_dict(default_dict | {"max_participation_rate_by_prefix": {"okx_perp": 0}})


class _MultiVenueThreeLegStrategy:
    """Emits simultaneous LIMIT on OKX, MARKET on Hyperliquid, and MARKET on unmapped Binance."""

    def __init__(self) -> None:
        self._submitted = False

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        del ctx, portfolio
        if self._submitted:
            return []
        self._submitted = True
        return [
            TradingIntent(
                instrument_id="okx_perp:OPENAI-USDT-SWAP",
                side=Side.LONG,
                target_weight=D("0.1"),
                reason="okx_maker_leg",
                order_type=OrderType.LIMIT,
                limit_price=D("50"),
                target_quantity=D("60"),
            ),
            TradingIntent(
                instrument_id="hyperliquid_perp:vntl:OPENAI",
                side=Side.SHORT,
                target_weight=D("-0.1"),
                reason="hl_taker_leg",
                order_type=OrderType.MARKET,
                target_quantity=D("-40"),
            ),
            TradingIntent(
                instrument_id="binance_perp:BTC-USDT-SWAP",
                side=Side.LONG,
                target_weight=D("0.1"),
                reason="binance_fallback_leg",
                order_type=OrderType.MARKET,
                target_quantity=D("30"),
            ),
        ]


def test_multi_venue_engine_backtest_distinct_fees_slippage_and_participation_caps() -> None:
    fee_by_prefix = {
        "okx_perp": FeeModelConfig(
            kind=FeeModelKind.FLAT_BPS, taker_rate=5.0, maker_rebate_rate=1.5
        ),
        "hyperliquid_perp": FeeModelConfig(
            kind=FeeModelKind.FLAT_BPS, taker_rate=10.0, maker_rate=2.0
        ),
    }
    slip_by_prefix = {"okx_perp": 2.0, "hyperliquid_perp": 25.0}
    part_by_prefix: dict[str, Decimal | float] = {"okx_perp": D("0.5"), "hyperliquid_perp": 0.1}

    config = EngineConfig(
        initial_capital=D("100000"),
        primary_frequency="1h",
        frequencies=["1h"],
        fees_bps=4.0,
        fees_maker_bps=2.0,
        slippage_bps=7.0,
        max_participation_rate=D("0.25"),
        fee_model_by_prefix=fee_by_prefix,
        slippage_bps_by_prefix=slip_by_prefix,
        max_participation_rate_by_prefix=part_by_prefix,
        limits=pre_trade_limits_for_leverage(D("2"), allow_short=True),
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_maker_bps=config.resolved_maker_fees_bps,
            fees_taker_bps=config.fees_bps,
            slippage_bps=config.slippage_bps,
            fee_model=config.fee_model,
            max_participation_rate=config.max_participation_rate,
            fee_model_by_prefix=config.fee_model_by_prefix,
            slippage_bps_by_prefix=config.slippage_bps_by_prefix,
            max_participation_rate_by_prefix=config.max_participation_rate_by_prefix,
        )
    )
    engine = TradingEngine(
        strategy=_MultiVenueThreeLegStrategy(),
        execution_adapter=adapter,
        config=config,
        exchange=SimulationExchange.for_config(config),
    )

    for step in (0, 1):
        engine.process_step(
            [
                _bar("okx_perp:OPENAI-USDT-SWAP", step=step, price=50.0, spread=2.0, volume=100.0),
                _bar(
                    "hyperliquid_perp:vntl:OPENAI",
                    step=step,
                    price=500.0,
                    spread=5.0,
                    volume=100.0,
                ),
                _bar(
                    "binance_perp:BTC-USDT-SWAP",
                    step=step,
                    price=100.0,
                    spread=2.0,
                    volume=100.0,
                ),
            ]
        )

    trades_by_id = {trade.instrument_id: trade for trade in engine.trades}
    assert set(trades_by_id) == {
        "okx_perp:OPENAI-USDT-SWAP",
        "hyperliquid_perp:vntl:OPENAI",
        "binance_perp:BTC-USDT-SWAP",
    }

    # OKX LIMIT buy: 60 req -> capped to 50% of 100 = 50, price 50 (0 slip), -1.5 bps rebate.
    okx_trade = trades_by_id["okx_perp:OPENAI-USDT-SWAP"]
    assert okx_trade.quantity == D("50")
    assert okx_trade.price == D("50")
    assert okx_trade.slippage_bps == D("0")
    assert okx_trade.fees == -(D("50") * D("50") * D("1.5") / D("10000"))

    # HL MARKET sell: -40 req -> capped to 10% of 100 = -10, -25 bps slip, 10 bps taker fee.
    hl_trade = trades_by_id["hyperliquid_perp:vntl:OPENAI"]
    expected_hl_price = D("500") * (D("1") - D("25") / D("10000"))
    assert hl_trade.quantity == D("-10")
    assert hl_trade.price == expected_hl_price
    assert hl_trade.slippage_bps == D("25.0")
    assert hl_trade.fees == D("10") * expected_hl_price * D("10") / D("10000")

    # Unmapped Binance MARKET buy: 30 req -> global 25% cap = 25, +7 bps slip, 4 bps taker fee.
    bn_trade = trades_by_id["binance_perp:BTC-USDT-SWAP"]
    expected_bn_price = D("100") * (D("1") + D("7") / D("10000"))
    assert bn_trade.quantity == D("25")
    assert bn_trade.price == expected_bn_price
    assert bn_trade.slippage_bps == D("7.0")
    assert bn_trade.fees == D("25") * expected_bn_price * D("4") / D("10000")

    # Admission cost rate resolves per-prefix taker fee + slippage as well.
    assert engine._admission_cost_rate("hyperliquid_perp:vntl:OPENAI", D("500")) == (
        D("10") / D("10000") + D("25") / D("10000")
    )
    assert engine._admission_cost_rate("binance_perp:BTC-USDT-SWAP", D("100")) == (
        D("4") / D("10000") + D("7") / D("10000")
    )


_BPS = st.floats(min_value=0.0, max_value=500.0, allow_nan=False, allow_infinity=False)
_CAP = st.decimals(min_value=D("0.01"), max_value=D("1.00"), places=2)


@settings(max_examples=40, deadline=None)
@given(
    prefix_params=st.tuples(_BPS, _BPS, _CAP),
    global_params=st.tuples(_BPS, _BPS, _CAP),
)
def test_property_per_prefix_override_isolation_and_volume_cap_invariant(
    prefix_params: tuple[float, float, Decimal],
    global_params: tuple[float, float, Decimal],
) -> None:
    prefix_taker_bps, prefix_slip_bps, prefix_cap = prefix_params
    global_taker_bps, global_slip_bps, global_cap = global_params
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_taker_bps=global_taker_bps,
            fees_maker_bps=global_taker_bps,
            slippage_bps=global_slip_bps,
            max_participation_rate=global_cap,
            fee_model_by_prefix={
                "hyperliquid_perp": FeeModelConfig(
                    kind=FeeModelKind.FLAT_BPS, taker_rate=prefix_taker_bps
                )
            },
            slippage_bps_by_prefix={"hyperliquid_perp": prefix_slip_bps},
            max_participation_rate_by_prefix={"hyperliquid_perp": prefix_cap},
        )
    )
    bar_vol = D("100")

    mapped = adapter.try_fill_market_order(
        MarketFillRequest("hyperliquid_perp:vntl:OPENAI", "m1", D("1000"), False),
        _bar("hyperliquid_perp:vntl:OPENAI", price=100.0, volume=100.0),
        _T0,
    )
    assert mapped.filled and mapped.trade is not None
    assert mapped.trade.quantity == bar_vol * prefix_cap
    assert mapped.trade.quantity <= bar_vol
    assert mapped.trade.slippage_bps == D(str(prefix_slip_bps))
    expected_mapped_fee = (
        mapped.trade.quantity * mapped.trade.price * D(str(prefix_taker_bps)) / D("10000")
    )
    assert mapped.trade.fees == expected_mapped_fee

    unmapped = adapter.try_fill_market_order(
        MarketFillRequest("okx_perp:OPENAI-USDT-SWAP", "m2", D("1000"), False),
        _bar("okx_perp:OPENAI-USDT-SWAP", price=100.0, volume=100.0),
        _T0,
    )
    assert unmapped.filled and unmapped.trade is not None
    assert unmapped.trade.quantity == bar_vol * global_cap
    assert unmapped.trade.quantity <= bar_vol
    assert unmapped.trade.slippage_bps == D(str(global_slip_bps))
    expected_unmapped_fee = (
        unmapped.trade.quantity * unmapped.trade.price * D(str(global_taker_bps)) / D("10000")
    )
    assert unmapped.trade.fees == expected_unmapped_fee

"""Regression & property tests for conservative unpriced-order valuation, untradable sweep
wiring, and signal suppression diagnostics (blocking ``other_id`` + ``already_at_target``)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.instrument_convention import VenueFamily
from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import PositionBasis
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.types import PredictionContractSubtype
from rivus.core.trading.engine.attachments import EngineAttachments
from rivus.core.trading.engine.collateral_mode import CollateralMode
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.constant import (
    ALREADY_AT_TARGET_REASON,
    IN_FLIGHT_ORDER_UNPRICED_REASON,
    QUANTITY_TOO_SMALL_REASON,
)
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter
from rivus.core.trading.engine.orders.types import SubmitOrder
from rivus.core.trading.engine.orders.untradable_order_sweep import UntradableSweepPolicy
from rivus.core.trading.engine.risk.pre_trade_admission import (
    BinaryPriceOutOfRangeError,
    exposure_unit,
)
from rivus.core.trading.engine.risk.pre_trade_limits import PreTradeLimits
from rivus.core.trading.engine.run_spec import RunSpec
from rivus.core.trading.engine.signal_processor import SignalProcessor
from rivus.core.trading.engine.signal_sizing import (
    _single_instrument_exposure,
    format_in_flight_order_unpriced_reason,
)
from rivus.core.trading.engine.trading_engine import TradingEngine

D = Decimal
_START = datetime(2026, 12, 12, 12, 43, tzinfo=timezone.utc)
_EXPIRED_PM = "polymarket:ETH-DIR-15min-20261212T1245Z"
_NEXT_PM = "polymarket:ETH-DIR-15min-20261214T0330Z"
_REF_ETH = "okx_perp:ETH-USDT-SWAP"
_NON_BINARY_A = "okx_perp:BTC-USDT-SWAP"
_NON_BINARY_B = "okx_perp:SOL-USDT-SWAP"


class _SilentStrategy(StrategyBase):
    def generate_signals(self, context: object) -> list[Signal]:
        return []


def _bar(instrument_id: str, ts: datetime, price: float) -> Bar:
    return Bar(
        instrument_id=instrument_id,
        timestamp=ts,
        frequency=Frequency.M_1,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=100.0,
    )


def _signal(
    instrument_id: str,
    value: Decimal,
    *,
    signal_type: SignalType = SignalType.TARGET_WEIGHT,
    order_type: SignalOrderType = SignalOrderType.MARKET,
    limit_price: Decimal | None = None,
) -> Signal:
    return Signal(
        signal_id="sig-1",
        strategy_id="test_strat",
        instrument_id=instrument_id,
        timestamp=_START,
        signal_type=signal_type,
        value=value,
        confidence=1.0,
        order_type=order_type,
        limit_price=limit_price,
    )


def _pending(
    order_id: str,
    instrument_id: str,
    quantity: Decimal,
    *,
    order_type: SignalOrderType = SignalOrderType.MARKET,
    limit_price: Decimal | None = None,
) -> PendingOrder:
    sig = _signal(
        instrument_id,
        quantity,
        signal_type=SignalType.TARGET_QUANTITY,
        order_type=order_type,
        limit_price=limit_price,
    )
    return PendingOrder(
        order_id=order_id,
        signal=sig,
        instrument_id=instrument_id,
        quantity=quantity,
        order_type=order_type,
        trigger_price=None,
        limit_price=limit_price,
        created_bar_timestamp=_START,
        ttl_bars=None,
        reduce_only=False,
    )


_DEFAULT_LIMITS = PreTradeLimits(
    max_gross_leverage=D("1"),
    instrument_cost_cap_pct=None,
    cash_floor=D("0"),
    collateral=CollateralMode.FULLY_COLLATERALIZED,
)


def _submit(engine: TradingEngine, order: PendingOrder) -> None:
    engine._exchange.submit(
        SubmitOrder(
            order_id=order.order_id,
            signal=order.signal,
            instrument_id=order.instrument_id,
            quantity=order.quantity,
            order_type=order.order_type,
            stop_price=order.trigger_price,
            limit_price=order.limit_price,
            created_bar_end=order.created_bar_timestamp,
            ttl_bars=order.ttl_bars,
            reduce_only=order.reduce_only,
        )
    )


def _direction_spec(instrument_id: str, expiry: datetime) -> PredictionContractSpec:
    return PredictionContractSpec(
        instrument_id=instrument_id,
        venue="polymarket",
        condition_id=f"cond-{instrument_id}",
        yes_token_id=f"yes-{instrument_id}",
        no_token_id=f"no-{instrument_id}",
        underlying="ETH",
        strike_usd=None,
        contract_subtype=PredictionContractSubtype.DIRECTION,
        expiry=expiry,
        duration_minutes=15,
        market_start=expiry - timedelta(hours=24),
    )


def test_prod_scenario_expired_pm_market_order_swept_by_policy() -> None:
    """Reproduces prod rolling_eth_ric-fa920c196c90b469: unfilled MARKET order on expired 15m
    contract (1 of 1 open orders = 100%) is swept immediately when untradable_sweep is enabled."""
    sweep = {VenueFamily("polymarket"): UntradableSweepPolicy(max_orders=20, max_fraction=D("1"))}

    expiry = datetime(2026, 12, 12, 12, 45, tzinfo=timezone.utc)
    cfg = EngineConfig(
        initial_capital=D("10000"),
        primary_frequency="1m",
        frequencies=["1m"],
        fees_bps=0.0,
        slippage_bps=0.0,
        limits=_DEFAULT_LIMITS,
        untradable_sweep=sweep,
    )
    engine = TradingEngine(
        strategy=_SilentStrategy(),
        config=cfg,
        execution_adapter=SimulatedAdapter(),
        attachments=EngineAttachments(
            run_spec=RunSpec(
                contract_specs={
                    _EXPIRED_PM: _direction_spec(_EXPIRED_PM, expiry),
                    _NEXT_PM: _direction_spec(_NEXT_PM, expiry + timedelta(minutes=15)),
                },
                reference_instrument_ids=frozenset({_REF_ETH}),
            ),
        ),
    )
    engine.process_step([_bar(_EXPIRED_PM, _START, 0.02), _bar(_REF_ETH, _START, 1460.0)])
    _submit(engine, _pending("f84c1ae8", _EXPIRED_PM, D("-204"), order_type=SignalOrderType.MARKET))
    assert [o.order_id for o in engine._exchange.open_orders()] == ["f84c1ae8"]

    # Step past expiry (12:45Z): expired contract leaves active_instruments and its sole open order
    # (1 of 1 = 100%) is cancelled without halting.
    engine.process_step([_bar(_REF_ETH, expiry + timedelta(minutes=1), 1462.0)])
    assert engine._exchange.open_orders() == ()


def test_unpriced_binary_market_order_valued_conservatively_at_one_dollar() -> None:
    """Even if an expired/evicted binary contract still has a resting MARKET sell order with no
    bars or book, exposure is bounded conservatively at $1/share instead of bricking entries."""
    cfg = EngineConfig(
        initial_capital=D("10000"),
        primary_frequency="1m",
        frequencies=["1m"],
        fees_bps=0.0,
        slippage_bps=0.0,
        limits=_DEFAULT_LIMITS,
    )
    engine = TradingEngine(
        strategy=_SilentStrategy(),
        config=cfg,
        execution_adapter=SimulatedAdapter(),
    )
    engine._store_bar_at_frequency(_bar(_NEXT_PM, _START, 0.09), "1m")
    _submit(
        engine, _pending("zombie-sell", _EXPIRED_PM, D("-204"), order_type=SignalOrderType.MARKET)
    )

    other = engine._other_book_exposure(_NEXT_PM, engine._tracker.portfolio)
    assert other == (D("204"), D("0"))
    assert engine._other_book_exposure_full_scan(_NEXT_PM, engine._tracker.portfolio) == other

    # Entry on active contract succeeds rather than suppressing with in_flight_order_unpriced.
    sig = _signal(_NEXT_PM, D("-0.02"), order_type=SignalOrderType.MARKET)
    reason = engine._process_signal_at(sig, _START, _bar(_NEXT_PM, _START, 0.09))
    assert reason is None


def test_unpriced_binary_market_order_still_enforces_pre_trade_limits() -> None:
    """$1/share conservative valuation must still clip/block when the unpriced binary order
    exhausts gross leverage."""
    cfg = EngineConfig(
        initial_capital=D("100"),
        primary_frequency="1m",
        frequencies=["1m"],
        fees_bps=0.0,
        slippage_bps=0.0,
        limits=_DEFAULT_LIMITS,
    )
    engine = TradingEngine(
        strategy=_SilentStrategy(),
        config=cfg,
        execution_adapter=SimulatedAdapter(),
    )
    engine._store_bar_at_frequency(_bar(_NEXT_PM, _START, 0.50), "1m")
    _submit(engine, _pending("big-sell", _EXPIRED_PM, D("-100"), order_type=SignalOrderType.MARKET))

    sig = _signal(_NEXT_PM, D("0.5"), order_type=SignalOrderType.MARKET)
    reason = engine._process_signal_at(sig, _START, _bar(_NEXT_PM, _START, 0.50))
    assert reason == "limit_clipped_to_zero"


def _no_price(_inst: str) -> Decimal | None:
    return None


def test_unpriced_limit_valuation_binary_and_non_binary() -> None:
    portfolio = Portfolio(cash=D("10000"), positions={}, timestamp=_START)
    no_price = _no_price

    # Binary LIMIT BUY @ 0.40 -> gross = 40, buys = 40
    res = _single_instrument_exposure(
        _EXPIRED_PM,
        portfolio,
        [
            _pending(
                "b-buy",
                _EXPIRED_PM,
                D("100"),
                order_type=SignalOrderType.LIMIT,
                limit_price=D("0.40"),
            )
        ],
        no_price,
    )
    assert res == (True, (D("40.00"), D("40.00")))

    # Binary LIMIT SELL @ 0.90 -> unit 1 - 0.90 = 0.10 -> gross = 10, buys = 10 (collateral)
    res = _single_instrument_exposure(
        _EXPIRED_PM,
        portfolio,
        [
            _pending(
                "b-sell",
                _EXPIRED_PM,
                D("-100"),
                order_type=SignalOrderType.LIMIT,
                limit_price=D("0.90"),
            )
        ],
        no_price,
    )
    assert res == (True, (D("10.00"), D("10.00")))

    # Out-of-range binary LIMIT price still raises BinaryPriceOutOfRangeError
    with pytest.raises(BinaryPriceOutOfRangeError):
        _single_instrument_exposure(
            _EXPIRED_PM,
            portfolio,
            [
                _pending(
                    "b-bad",
                    _EXPIRED_PM,
                    D("10"),
                    order_type=SignalOrderType.LIMIT,
                    limit_price=D("1.50"),
                )
            ],
            no_price,
        )

    # Non-binary LIMIT BUY @ 50 -> exact upper bound gross = 500, buys = 500
    res = _single_instrument_exposure(
        _NON_BINARY_A,
        portfolio,
        [
            _pending(
                "nb-buy",
                _NON_BINARY_A,
                D("10"),
                order_type=SignalOrderType.LIMIT,
                limit_price=D("50"),
            )
        ],
        no_price,
    )
    assert res == (True, (D("500"), D("500")))

    # Non-binary LIMIT SELL without mark -> fails closed (unbounded above limit_price)
    res = _single_instrument_exposure(
        _NON_BINARY_A,
        portfolio,
        [
            _pending(
                "nb-sell",
                _NON_BINARY_A,
                D("-10"),
                order_type=SignalOrderType.LIMIT,
                limit_price=D("50"),
            )
        ],
        no_price,
    )
    assert res == (False, None)

    # Non-binary MARKET without mark -> fails closed
    res = _single_instrument_exposure(
        _NON_BINARY_A,
        portfolio,
        [_pending("nb-mkt", _NON_BINARY_A, D("10"), order_type=SignalOrderType.MARKET)],
        no_price,
    )
    assert res == (False, None)


def test_non_binary_unpriced_market_surfaces_blocking_other_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = EngineConfig(
        initial_capital=D("10000"),
        primary_frequency="1m",
        frequencies=["1m"],
        fees_bps=0.0,
        slippage_bps=0.0,
        limits=_DEFAULT_LIMITS,
    )
    engine = TradingEngine(
        strategy=_SilentStrategy(),
        config=cfg,
        execution_adapter=SimulatedAdapter(),
    )
    engine._store_bar_at_frequency(_bar(_NON_BINARY_B, _START, 100.0), "1m")
    _submit(
        engine, _pending("unpriced-btc", _NON_BINARY_A, D("1"), order_type=SignalOrderType.MARKET)
    )

    sig = _signal(_NON_BINARY_B, D("0.1"), order_type=SignalOrderType.MARKET)
    with caplog.at_level(logging.WARNING):
        reason = engine._process_signal_at(sig, _START, _bar(_NON_BINARY_B, _START, 100.0))

    assert reason == f"{IN_FLIGHT_ORDER_UNPRICED_REASON}:{_NON_BINARY_A}"
    warn = [r for r in caplog.records if r.getMessage() == "in_flight_order_unpriced"]
    assert len(warn) == 1
    assert vars(warn[0])["instrument_id"] == _NON_BINARY_A
    assert vars(warn[0])["blocked_instrument_id"] == _NON_BINARY_B


def test_format_in_flight_order_unpriced_reason_strips_close_paren() -> None:
    formatted = format_in_flight_order_unpriced_reason("venue:bad)id\nline2")
    assert ")" not in formatted
    assert "\n" not in formatted
    assert formatted.startswith(f"{IN_FLIGHT_ORDER_UNPRICED_REASON}:")


def test_signal_processor_distinguishes_already_at_target_from_quantity_too_small() -> None:
    processor = SignalProcessor(min_trade_notional=D("50"), rebalance_band_pct=D("0.05"))
    flat_basis = PositionBasis(
        instrument_id=_NEXT_PM,
        settled_quantity=D("0"),
        in_flight_quantity=D("0"),
        committed_quantity=D("0"),
        equity=D("10000"),
        as_of=_START,
    )
    # Flat target when already flat -> already_at_target
    flat_sig = _signal(_NEXT_PM, D("0"))
    flat_res = processor.size_order(flat_sig, flat_basis, D("0.50"))
    assert flat_res.quantity is None
    assert flat_res.reject_reason == ALREADY_AT_TARGET_REASON
    assert processor.compute_order_quantity(flat_sig, flat_basis, D("0.50")) is None

    # Non-zero rebalance below min_trade_notional -> quantity_too_small
    held_basis = PositionBasis(
        instrument_id=_NEXT_PM,
        settled_quantity=D("1000"),
        in_flight_quantity=D("0"),
        committed_quantity=D("1000"),
        equity=D("10000"),
        as_of=_START,
    )
    tiny_sig = _signal(_NEXT_PM, D("1005"), signal_type=SignalType.TARGET_QUANTITY)
    tiny_res = processor.size_order(tiny_sig, held_basis, D("0.50"))
    assert tiny_res.quantity is None
    assert tiny_res.reject_reason == QUANTITY_TOO_SMALL_REASON


def test_engine_reports_already_at_target_on_flat_signal_while_flat() -> None:
    cfg = EngineConfig(
        initial_capital=D("10000"),
        primary_frequency="1m",
        frequencies=["1m"],
        fees_bps=0.0,
        slippage_bps=0.0,
        limits=_DEFAULT_LIMITS,
    )
    engine = TradingEngine(
        strategy=_SilentStrategy(),
        config=cfg,
        execution_adapter=SimulatedAdapter(),
    )
    engine._store_bar_at_frequency(_bar(_NEXT_PM, _START, 0.50), "1m")

    sig = _signal(_NEXT_PM, D("0"), order_type=SignalOrderType.MARKET)
    reason = engine._process_signal_at(sig, _START, _bar(_NEXT_PM, _START, 0.50))
    assert reason == ALREADY_AT_TARGET_REASON


@given(
    qty=st.decimals(min_value=D("-500"), max_value=D("500"), places=2).filter(lambda x: x != 0),
    true_price=st.decimals(min_value=D("0.01"), max_value=D("0.99"), places=2),
)
def test_unpriced_binary_market_exposure_never_underestimates_priced_exposure(
    qty: Decimal, true_price: Decimal
) -> None:
    portfolio = Portfolio(cash=D("10000"), positions={}, timestamp=_START)
    order = _pending("p", _EXPIRED_PM, qty, order_type=SignalOrderType.MARKET)

    unpriced = _single_instrument_exposure(_EXPIRED_PM, portfolio, [order], lambda _i: None)
    priced = _single_instrument_exposure(_EXPIRED_PM, portfolio, [order], lambda _i: true_price)

    assert unpriced is not None and unpriced[0] and unpriced[1] is not None
    assert priced is not None and priced[0] and priced[1] is not None
    unpriced_gross, unpriced_buys = unpriced[1]
    priced_gross, priced_buys = priced[1]
    assert unpriced_gross >= priced_gross
    assert unpriced_buys >= priced_buys
    expected_unit = exposure_unit(D("-1") if qty < 0 else D("1"), true_price, True)
    assert priced_gross == abs(qty) * expected_unit

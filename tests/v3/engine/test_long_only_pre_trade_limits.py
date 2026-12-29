"""Long-only venue truth, PreTradeLimits.allow_short admission, and paper-mode defaults."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rivus.adapters.alpaca.descriptor import ALPACA_LIVE_DESCRIPTOR, ALPACA_PAPER_DESCRIPTOR
from rivus.adapters.binance.descriptor import BINANCE_DESCRIPTOR
from rivus.adapters.bybit.descriptor import BYBIT_DESCRIPTOR
from rivus.adapters.coinbase.descriptor import COINBASE_DESCRIPTOR
from rivus.adapters.espn.descriptor import ESPN_DESCRIPTOR
from rivus.adapters.kalshi.descriptor import KALSHI_DESCRIPTOR
from rivus.adapters.okx.descriptor import OKX_DESCRIPTOR
from rivus.adapters.polymarket.descriptor import POLYMARKET_DESCRIPTOR
from rivus.adapters.polymarket_us.descriptor import POLYMARKET_US_DESCRIPTOR
from rivus.adapters.robinhood.descriptor import ROBINHOOD_DESCRIPTOR
from rivus.core.contracts.execution_mode import ExecutionMode
from rivus.core.contracts.portfolio import Portfolio, Position
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.infra.errors import WrongTypeValueError
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.strategies.pipeline.order_type import OrderType
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.collateral_mode import CollateralMode
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.market.exchange_event import ExchangeEventKind
from rivus.core.trading.engine.orders.types import PartialRemainderPolicy, SubmitOrder
from rivus.core.trading.engine.risk.pre_trade_admission import (
    AdmissionBook,
    AdmissionOrder,
    admit_order,
)
from rivus.core.trading.engine.risk.pre_trade_limits import (
    PreTradeLimits,
    default_pre_trade_limits,
    pre_trade_limits_for_leverage,
    pre_trade_limits_from_dict,
)
from rivus.core.trading.engine.simulation_exchange import SimulationExchange
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.execution.market_rule_policy_resolution import (
    default_allow_short_for_instruments,
)
from rivus.core.trading.realtime.runtime_components import realtime_pre_trade_limits

D = Decimal
_T0 = datetime(2026, 12, 1, 14, 30, tzinfo=timezone.utc)


def _book(*, settled: str = "0", entry: str | None = None, in_flight: str = "0") -> AdmissionBook:
    return AdmissionBook(
        equity=D("100000"),
        cash=D("100000"),
        settled_quantity=D(settled),
        entry_price=None if entry is None else D(entry),
        in_flight_quantity=D(in_flight),
        other_gross=D("0"),
        other_in_flight_buy_notional=D("0"),
        cost_rate=D("0"),
    )


def test_every_concrete_venue_descriptor_declares_expected_short_support() -> None:
    expected = {
        ROBINHOOD_DESCRIPTOR: False,
        ALPACA_PAPER_DESCRIPTOR: False,
        ALPACA_LIVE_DESCRIPTOR: False,
        POLYMARKET_US_DESCRIPTOR: False,
        COINBASE_DESCRIPTOR: False,
        ESPN_DESCRIPTOR: False,
        OKX_DESCRIPTOR: True,
        BINANCE_DESCRIPTOR: True,
        BYBIT_DESCRIPTOR: True,
        POLYMARKET_DESCRIPTOR: True,
        KALSHI_DESCRIPTOR: True,
    }
    for descriptor, supports_short in expected.items():
        assert descriptor.supports_short is supports_short, descriptor.venue_id

    registry = require_venue_descriptors()
    assert registry.us_equity_supports_short() is False
    assert registry.supports_short("robinhood") is False
    assert registry.supports_short("okx") is True


def test_pre_trade_limits_allow_short_serialization_and_validation() -> None:
    default_limits = default_pre_trade_limits()
    assert default_limits.allow_short is True
    assert "allow_short" not in default_limits.to_dict()
    assert pre_trade_limits_from_dict(default_limits.to_dict()) == default_limits

    long_only = pre_trade_limits_for_leverage(D("1"), allow_short=False)
    assert long_only.allow_short is False
    serialized = long_only.to_dict()
    assert serialized["allow_short"] is False
    assert pre_trade_limits_from_dict(serialized) == long_only

    explicit_true = {**default_limits.to_dict(), "allow_short": True}
    assert pre_trade_limits_from_dict(explicit_true) == default_limits

    with pytest.raises(ValueError, match="allow_short must be a bool"):
        pre_trade_limits_from_dict({**default_limits.to_dict(), "allow_short": "false"})

    with pytest.raises(WrongTypeValueError, match="allow_short must be a bool"):
        pre_trade_limits_for_leverage(D("1"), allow_short=cast(Any, "false"))


def test_admit_order_blocks_short_opening_and_preserves_exits_and_flips() -> None:
    long_only = PreTradeLimits(
        max_gross_leverage=D("1"),
        instrument_cost_cap_pct=None,
        cash_floor=D("0"),
        collateral=CollateralMode.FULLY_COLLATERALIZED,
        allow_short=False,
    )

    # Fresh short from flat -> suppressed to 0 with distinct allow_short constraint.
    fresh = admit_order(long_only, AdmissionOrder("us_equity:MU", D("-10"), D("100")), _book())
    assert fresh.quantity == D("0")
    assert fresh.adjustment is not None
    assert fresh.adjustment.constraint == "pre_trade_limits.allow_short"
    assert fresh.adjustment.requested == "1000"
    assert fresh.adjustment.applied == "0"

    # Long-to-short flip (+10 held, selling -15) -> clipped to pure close (-10).
    flip = admit_order(
        long_only,
        AdmissionOrder("us_equity:MU", D("-15"), D("100")),
        _book(settled="10", entry="95"),
    )
    assert flip.quantity == D("-10")
    assert flip.adjustment is not None
    assert flip.adjustment.constraint == "pre_trade_limits.allow_short"
    assert flip.adjustment.requested == "500"
    assert flip.adjustment.applied == "0"

    # Pure long exit (+10 held, selling -10 or -4) -> admitted unclipped.
    exit_full = admit_order(
        long_only,
        AdmissionOrder("us_equity:MU", D("-10"), D("100")),
        _book(settled="10", entry="95"),
    )
    assert exit_full.quantity == D("-10")
    assert exit_full.adjustment is None

    # Normal long entry -> admitted unclipped.
    long_buy = admit_order(long_only, AdmissionOrder("us_equity:MU", D("10"), D("100")), _book())
    assert long_buy.quantity == D("10")
    assert long_buy.adjustment is None

    # Covering an existing short (-5 held, buying +5) -> admitted unclipped.
    cover = admit_order(
        long_only,
        AdmissionOrder("us_equity:MU", D("5"), D("100")),
        _book(settled="-5", entry="100"),
    )
    assert cover.quantity == D("5")
    assert cover.adjustment is None

    # Adding to an existing short (-5 held, selling -3) -> clipped to 0.
    add_short = admit_order(
        long_only,
        AdmissionOrder("us_equity:MU", D("-3"), D("100")),
        _book(settled="-5", entry="100"),
    )
    assert add_short.quantity == D("0")
    assert add_short.adjustment is not None
    assert add_short.adjustment.constraint == "pre_trade_limits.allow_short"

    # With allow_short=True, fresh short is admitted normally.
    short_ok = admit_order(
        default_pre_trade_limits(),
        AdmissionOrder("okx_perp:BTC-USDT-SWAP", D("-1"), D("100")),
        _book(),
    )
    assert short_ok.quantity == D("-1")
    assert short_ok.adjustment is None


@pytest.mark.parametrize(
    ("instruments", "expected"),
    [
        (["us_equity:MU"], False),
        (["alpaca_equity:MU", "tiingo_iex:AAPL"], False),
        (["polygon_equity:MSFT"], False),
        (["ashare_equity:600519.SH"], False),
        (["600519.SH", "000001.SZ"], False),
        (["okx_perp:BTC-USDT-SWAP", "okx_perp:ETH-USDT-SWAP"], True),
        (["binance_um:BTCUSDT"], True),
        (["polymarket:0xabc"], True),
        ([], True),
    ],
)
def test_default_allow_short_for_instruments(instruments: list[str], expected: bool) -> None:
    assert default_allow_short_for_instruments(instruments) is expected


def test_realtime_pre_trade_limits_preserves_config_limits_without_silent_paper_rewrite() -> None:
    rh_paper_default = RivusConfig.from_dict(
        {
            "mode": "paper",
            "exchange": "robinhood",
            "instruments": ["us_equity:MU"],
            "bar_frequencies": ["1d"],
            "primary_frequency": "1d",
        }
    )
    assert realtime_pre_trade_limits(rh_paper_default).allow_short is True
    assert "allow_short" not in rh_paper_default.to_dict()["limits"]

    rh_paper_long_only = RivusConfig.from_dict(
        {
            "mode": "paper",
            "exchange": "robinhood",
            "instruments": ["us_equity:MU"],
            "bar_frequencies": ["1d"],
            "primary_frequency": "1d",
            "limits": pre_trade_limits_for_leverage(D("1"), allow_short=False).to_dict(),
        }
    )
    assert realtime_pre_trade_limits(rh_paper_long_only).allow_short is False
    rh_lo_child_payload = json.loads(json.dumps(rh_paper_long_only.to_dict()))
    assert rh_lo_child_payload["limits"]["allow_short"] is False
    rh_lo_child = RivusConfig.from_dict(rh_lo_child_payload)
    assert rh_lo_child.limits == rh_paper_long_only.limits
    assert realtime_pre_trade_limits(rh_lo_child).allow_short is False

    rh_paper_explicit_true = RivusConfig.from_dict(
        {
            "mode": "paper",
            "exchange": "robinhood",
            "instruments": ["us_equity:MU"],
            "bar_frequencies": ["1d"],
            "primary_frequency": "1d",
            "limits": {
                **default_pre_trade_limits().to_dict(),
                "allow_short": True,
            },
        }
    )
    assert rh_paper_explicit_true.limits.allow_short is True
    assert realtime_pre_trade_limits(rh_paper_explicit_true).allow_short is True

    # Parent -> sandboxed child JSON round-trip preserves allow_short=True canonically
    # without emitting a redundant allow_short key in the serialized limits dict.
    child_payload = json.loads(json.dumps(rh_paper_explicit_true.to_dict()))
    assert "allow_short" not in child_payload["limits"]
    rh_child = RivusConfig.from_dict(child_payload)
    assert rh_child.limits == rh_paper_explicit_true.limits
    assert rh_child.limits.allow_short is True
    assert realtime_pre_trade_limits(rh_child).allow_short is True

    okx_paper = RivusConfig.from_dict(
        {
            "mode": "paper",
            "exchange": "okx",
            "instruments": ["okx_perp:BTC-USDT-SWAP"],
            "bar_frequencies": ["1h"],
            "primary_frequency": "1h",
        }
    )
    assert realtime_pre_trade_limits(okx_paper).allow_short is True

    rh_live = RivusConfig.from_dict(
        {
            "mode": "live",
            "exchange": "robinhood",
            "instruments": ["us_equity:MU"],
            "bar_frequencies": ["1d"],
            "primary_frequency": "1d",
        }
    )
    assert realtime_pre_trade_limits(rh_live).allow_short is True

    rh_backtest = RivusConfig.from_dict(
        {
            "mode": "backtest",
            "exchange": "prefix_routed",
            "instruments": ["us_equity:MU"],
            "bar_frequencies": ["1d"],
            "primary_frequency": "1d",
            "backtest_start": "2026-01-01",
            "backtest_end": "2026-01-10",
        }
    )
    with pytest.raises(ValueError, match="requires mode='paper' or 'live'"):
        realtime_pre_trade_limits(rh_backtest)


def test_admit_order_allow_short_false_never_credits_unfilled_in_flight_buys() -> None:
    long_only = pre_trade_limits_for_leverage(D("1"), allow_short=False)

    # Flat with an unfilled in-flight MARKET buy (+10): selling -10 must be blocked.
    blocked = admit_order(
        long_only,
        AdmissionOrder("us_equity:MU", D("-10"), D("100")),
        _book(settled="0", in_flight="10"),
    )
    assert blocked.quantity == D("0")
    assert blocked.adjustment is not None
    assert blocked.adjustment.constraint == "pre_trade_limits.allow_short"

    # Settled +10 with an unfilled in-flight buy (+5): selling -12 clips to settled -10.
    clipped_to_settled = admit_order(
        long_only,
        AdmissionOrder("us_equity:MU", D("-12"), D("100")),
        _book(settled="10", entry="95", in_flight="5"),
    )
    assert clipped_to_settled.quantity == D("-10")
    assert clipped_to_settled.adjustment is not None
    assert clipped_to_settled.adjustment.constraint == "pre_trade_limits.allow_short"

    # Settled +10 with an in-flight sell (-4): only 6 remain sellable.
    clipped_after_inflight_sell = admit_order(
        long_only,
        AdmissionOrder("us_equity:MU", D("-8"), D("100")),
        _book(settled="10", entry="95", in_flight="-4"),
    )
    assert clipped_after_inflight_sell.quantity == D("-6")
    assert clipped_after_inflight_sell.adjustment is not None
    assert clipped_after_inflight_sell.adjustment.constraint == "pre_trade_limits.allow_short"


class _SameBarMarketBuyAndLimitSell:
    """Reproduces the constructed bypass: flat start, same-bar expiring MARKET buy + LIMIT sell."""

    def __init__(self, instrument_id: str) -> None:
        self._instrument_id = instrument_id
        self._fired = False

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        if self._fired:
            return []
        self._fired = True
        return [
            TradingIntent(
                self._instrument_id,
                Side.LONG,
                D("0.5"),
                "entry",
                order_type=OrderType.MARKET,
                valid_for=timedelta(seconds=1),
            ),
            TradingIntent(
                self._instrument_id,
                Side.FLAT,
                D("0"),
                "tp",
                order_type=OrderType.LIMIT,
                limit_price=D("1"),
            ),
        ]


def _mu_bar(minute: int, price: float = 100.0) -> Bar:
    return Bar(
        instrument_id="us_equity:MU",
        frequency=Frequency.M_1,
        timestamp=_T0 + timedelta(minutes=minute),
        open=price,
        high=price,
        low=price,
        close=price,
        volume=1_000_000.0,
        trade_count=10,
        vwap=price,
        is_sealed=True,
    )


def test_same_bar_market_buy_plus_limit_sell_cannot_open_short() -> None:
    engine = TradingEngine(
        strategy=_SameBarMarketBuyAndLimitSell("us_equity:MU"),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=D("100000"),
            primary_frequency="1m",
            fees_bps=0.0,
            slippage_bps=0.0,
            max_historical_bars=50,
            limits=pre_trade_limits_for_leverage(D("1"), allow_short=False),
        ),
    )

    engine.process_bar(_mu_bar(0))
    # Not even queued: the buy in flight is not yet shares the sell may close.
    assert [o.quantity > 0 for o in engine._exchange.open_orders()] == [True]
    for minute in range(1, 3):
        engine.process_bar(_mu_bar(minute))

    pos = engine.portfolio.get_position("us_equity:MU")
    assert pos is None or pos.quantity >= 0
    assert engine.trades == []


def test_simulation_exchange_fill_time_guard_blocks_and_caps_shorts() -> None:
    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_maker_bps=10.0, fees_taker_bps=10.0, slippage_bps=0.0)
    )
    sell_signal = Signal(
        signal_id="sig-1",
        strategy_id="strat-1",
        instrument_id="us_equity:MU",
        timestamp=_T0,
        signal_type=SignalType.TARGET_QUANTITY,
        value=D("-10"),
        confidence=1.0,
        order_type=SignalOrderType.LIMIT,
        limit_price=D("100"),
    )

    # Flat portfolio: a queued LIMIT sell -10 is refused at fill time (never creates a short).
    flat_portfolio = Portfolio(timestamp=_T0, cash=D("100000"), positions={})
    ex_flat = SimulationExchange(
        default_limit_ttl=4,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.REST,
        allow_short=False,
    )
    ex_flat.bind(lambda: adapter, lambda: flat_portfolio)
    ex_flat.submit(
        SubmitOrder(
            order_id="ord-flat",
            instrument_id="us_equity:MU",
            order_type=SignalOrderType.LIMIT,
            quantity=D("-10"),
            limit_price=D("100"),
            stop_price=None,
            signal=sell_signal,
            created_bar_end=_T0,
            ttl_bars=4,
        )
    )
    events_flat = ex_flat.on_bar(_mu_bar(1), _T0 + timedelta(minutes=1))
    assert [e.kind for e in events_flat] == [ExchangeEventKind.REJECTED]
    assert ex_flat.open_orders() == ()

    # Partial long held (+4 settled): a queued LIMIT sell -10 is capped to close -4 to flat,
    # fees apportioned (4/10), and the refused -6 short-opening remainder does not rest.
    long_portfolio = Portfolio(
        timestamp=_T0,
        cash=D("99600"),
        positions={"us_equity:MU": Position("us_equity:MU", D("4"), D("100"), D("100"))},
    )
    ex_long = SimulationExchange(
        default_limit_ttl=4,
        reject_overdrawing_fills=True,
        partial_remainder=PartialRemainderPolicy.REST,
        allow_short=False,
    )
    ex_long.bind(lambda: adapter, lambda: long_portfolio)
    ex_long.submit(
        SubmitOrder(
            order_id="ord-long",
            instrument_id="us_equity:MU",
            order_type=SignalOrderType.LIMIT,
            quantity=D("-10"),
            limit_price=D("100"),
            stop_price=None,
            signal=sell_signal,
            created_bar_end=_T0,
            ttl_bars=4,
        )
    )
    events_long = ex_long.on_bar(_mu_bar(1), _T0 + timedelta(minutes=1))
    assert len(events_long) == 1
    assert events_long[0].kind is ExchangeEventKind.PARTIAL_FILL
    assert events_long[0].remaining_quantity == D("-6")
    assert events_long[0].trade is not None
    assert events_long[0].trade.quantity == D("-4")
    assert events_long[0].trade.fees == D("0.400")
    assert ex_long.open_orders() == ()


_PRE_TRADE_LIMITS = st.builds(
    PreTradeLimits,
    max_gross_leverage=st.decimals(min_value=D("0.10"), max_value=D("10.00"), places=2),
    instrument_cost_cap_pct=st.one_of(
        st.none(),
        st.decimals(min_value=D("0.01"), max_value=D("2.00"), places=2),
    ),
    cash_floor=st.decimals(min_value=D("0.00"), max_value=D("50000.00"), places=2),
    collateral=st.sampled_from(list(CollateralMode)),
    instrument_loss_bound_pct=st.one_of(
        st.none(),
        st.decimals(min_value=D("0.00"), max_value=D("1.00"), places=2),
    ),
    allow_short=st.booleans(),
)

_VENUE_CASES = st.sampled_from(
    [
        ("robinhood", ["us_equity:MU"]),
        ("alpaca", ["alpaca_equity:AAPL"]),
        ("alpaca_paper", ["alpaca_equity:MSFT"]),
        ("coinbase", ["coinbase:BTC-USD"]),
        ("okx", ["okx_perp:BTC-USDT-SWAP"]),
        ("binance", ["binance_um:BTCUSDT"]),
        ("bybit", ["bybit_perp:ETHUSDT"]),
        ("polymarket", ["polymarket:0xabc"]),
        ("kalshi", ["kalshi:KXBTC"]),
    ]
)


@settings(max_examples=50, deadline=None, derandomize=True, database=None)
@given(
    limits=_PRE_TRADE_LIMITS,
    explicit_true_on_wire=st.booleans(),
    mode=st.sampled_from([m.value for m in ExecutionMode]),
    venue_case=_VENUE_CASES,
)
def test_property_allow_short_round_trip_and_realtime_pre_trade_limits(
    limits: PreTradeLimits,
    explicit_true_on_wire: bool,
    mode: str,
    venue_case: tuple[str, list[str]],
) -> None:
    exchange, instruments = venue_case
    canonical_limits = limits.to_dict()
    assert ("allow_short" in canonical_limits) is (not limits.allow_short)
    if not limits.allow_short:
        assert canonical_limits["allow_short"] is False
    assert pre_trade_limits_from_dict(canonical_limits) == limits

    wire_limits = (
        {**canonical_limits, "allow_short": True}
        if limits.allow_short and explicit_true_on_wire
        else canonical_limits
    )
    assert pre_trade_limits_from_dict(wire_limits) == limits

    raw_config: dict[str, object] = {
        "mode": mode,
        "exchange": exchange,
        "instruments": list(instruments),
        "bar_frequencies": ["1d"],
        "primary_frequency": "1d",
        "limits": wire_limits,
    }
    if mode == ExecutionMode.BACKTEST.value:
        raw_config["backtest_start"] = "2026-01-01"
        raw_config["backtest_end"] = "2026-01-10"

    parent = RivusConfig.from_dict(raw_config)
    assert parent.limits == limits
    assert parent.limits.allow_short is limits.allow_short

    serialized = parent.to_dict()
    serialized_limits = serialized["limits"]
    assert isinstance(serialized_limits, dict)
    assert serialized_limits == canonical_limits
    assert ("allow_short" in serialized_limits) is (not limits.allow_short)

    child = RivusConfig.from_dict(json.loads(json.dumps(serialized)))
    assert child.limits == limits
    assert child.limits.allow_short is limits.allow_short
    assert child.to_dict()["limits"] == canonical_limits

    if ExecutionMode.is_realtime_value(mode):
        assert realtime_pre_trade_limits(parent) == limits
        assert realtime_pre_trade_limits(child) == limits
        assert realtime_pre_trade_limits(child).allow_short is limits.allow_short
    else:
        with pytest.raises(ValueError, match="requires mode='paper' or 'live'"):
            realtime_pre_trade_limits(parent)
        with pytest.raises(ValueError, match="requires mode='paper' or 'live'"):
            realtime_pre_trade_limits(child)


@settings(max_examples=50, deadline=None, derandomize=True, database=None)
@given(
    settled=st.decimals(min_value=D("-50"), max_value=D("50"), places=2),
    in_flight=st.decimals(min_value=D("-50"), max_value=D("50"), places=2),
    sell_magnitude=st.decimals(min_value=D("0.01"), max_value=D("100"), places=2),
    price=st.decimals(min_value=D("1.00"), max_value=D("500.00"), places=2),
)
def test_property_admit_order_long_only_sell_never_opens_short(
    settled: Decimal,
    in_flight: Decimal,
    sell_magnitude: Decimal,
    price: Decimal,
) -> None:
    long_only = pre_trade_limits_for_leverage(D("1"), allow_short=False)
    book = AdmissionBook(
        equity=D("100000"),
        cash=D("100000"),
        settled_quantity=settled,
        entry_price=None if settled == 0 else price,
        in_flight_quantity=in_flight,
        other_gross=D("0"),
        other_in_flight_buy_notional=D("0"),
        cost_rate=D("0"),
    )
    verdict = admit_order(long_only, AdmissionOrder("us_equity:MU", -sell_magnitude, price), book)
    sellable_long = max(settled - max(-in_flight, D("0")), D("0"))
    expected_close = min(sell_magnitude, sellable_long)
    expected_qty = D("0") if expected_close == 0 else -expected_close

    assert verdict.quantity == expected_qty
    assert verdict.quantity <= D("0")
    if sell_magnitude > sellable_long:
        assert verdict.adjustment is not None
        assert verdict.adjustment.constraint == "pre_trade_limits.allow_short"
        assert verdict.adjustment.applied == "0"
    else:
        assert verdict.adjustment is None


class _LongThenShort:
    """Long ``held`` of equity on the first bar (nothing for 0), short 0.5 from the third."""

    def __init__(self, held: str) -> None:
        self._held = D(held)
        self._calls = 0

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        self._calls += 1
        if self._calls == 1 and self._held:
            return [TradingIntent("us_equity:MU", Side.LONG, self._held, "entry")]
        if self._calls == 3:
            return [TradingIntent("us_equity:MU", Side.SHORT, D("-0.5"), "flip")]
        return []


@pytest.mark.parametrize("held", ["0", "0.5"])
def test_a_long_only_engine_says_the_short_part_was_not_sent(held: str) -> None:
    """A flip cut to a close, and a short refused whole, carry the reason the bot page shows."""
    engine = TradingEngine(
        strategy=_LongThenShort(held),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=D("100000"),
            primary_frequency="1m",
            fees_bps=0.0,
            slippage_bps=0.0,
            max_historical_bars=50,
            limits=pre_trade_limits_for_leverage(D("1"), allow_short=False),
        ),
    )
    reasons: list[str | None] = []
    process = engine._process_signal_with_reason

    def _recording(signal: Signal, bar: Bar) -> str | None:
        reasons.append(process(signal, bar))
        return reasons[-1]

    engine._process_signal_with_reason = _recording
    for minute in range(4):
        engine.process_bar(_mu_bar(minute))

    assert reasons[-1] == "long_only_short_not_sent"
    position = engine.portfolio.get_position("us_equity:MU")
    assert position is None or position.quantity == 0

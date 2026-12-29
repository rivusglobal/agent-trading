"""TDD contracts for items 1881 and 2050: per-instrument record-against-account checks."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from typing import Optional, cast

import pytest

from rivus.adapters.alpaca.trading.exchange import (
    AlpacaEnv,
    AlpacaExchangeAdapter,
    AlpacaOwnerAccount,
)
from rivus.adapters.coinbase.exchange import CoinbaseExchangeAdapter
from rivus.adapters.okx.market_data.exchange import OKXExchangeAdapter, OKXPositionModeError
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.portfolio import Position, Trade
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.account_comparison import (
    AccountCompareContext,
    AccountComparisonStatus,
    AccountComparisonTracker,
    FirstStartHoldingError,
    InstrumentAccountState,
    InstrumentComparison,
    OrderFillSnapshot,
    closable_position_quantity,
    read_orders_positions_sandwich,
)
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import (
    SimulatedAdapter,
    SimulatedFillSettings,
)
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter, LiveAdapterPacing
from rivus.core.trading.engine.loss_guard_steps import TRADE_LOSS_REASON
from rivus.core.trading.engine.orders.stop_types import StopFillModel
from rivus.core.trading.engine.risk.pre_trade_limits import (
    default_pre_trade_limits,
    pre_trade_limits_from_dict,
)
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.engine.venue.reconciliation import UnbookedHoldingError
from rivus.core.trading.live.execution_engine import (
    ExchangeAdapter,
    ExecutionEngine,
    VenuePosition,
)


def _t(seconds: int = 0) -> datetime:
    return datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=seconds)


def _pos(instrument_id: str, qty: str, entry: str = "100") -> Position:
    q = Decimal(qty)
    e = Decimal(entry)
    return Position(
        instrument_id=instrument_id,
        quantity=q,
        entry_price=e,
        current_price=e,
    )


def _mismatch(
    instrument_id: str,
    quantities: tuple[str, str, str],
    *,
    is_contract: bool = False,
    is_equity: bool = False,
    status: AccountComparisonStatus = AccountComparisonStatus.MISMATCH,
) -> InstrumentComparison:
    record, account, free = quantities
    return InstrumentComparison(
        instrument_id=instrument_id,
        status=status,
        record_quantity=Decimal(record),
        account_quantity=Decimal(account),
        free_quantity=Decimal(free),
        is_contract=is_contract,
        is_equity=is_equity,
    )


class _DummyOkxConfigEngine:
    def __init__(self) -> None:
        self.adopted_order_ids: frozenset[str] = frozenset()
        self.known_customer_orders: Optional[frozenset[str]] = None
        self.customer_orders: tuple[object, ...] = ()
        self.recovered_working = SimpleNamespace(instruments=frozenset(), left_to_fills=frozenset())
        self.had_prior_record: bool = False
        self._trades: list[object] = []
        self._tracker = SimpleNamespace(
            portfolio=SimpleNamespace(positions={}),
            get_position_quantity=lambda _i: Decimal("0"),
        )


def test_okx_refuses_hedge_mode_at_startup_before_any_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = OKXExchangeAdapter(api_key="k", api_secret="s", passphrase="p")
    engine = _DummyOkxConfigEngine()

    def get(path: str, params: Optional[dict[str, str]] = None) -> SimpleNamespace:
        if path == "/api/v5/account/config":
            return SimpleNamespace(
                json=lambda: {"code": "0", "msg": "", "data": [{"posMode": "long_short_mode"}]}
            )
        raise AssertionError(f"unexpected endpoint called before posMode check: {path}")

    monkeypatch.setattr(adapter, "_get", get, raising=False)
    monkeypatch.setattr(adapter, "get_pending_orders", lambda _ids: (), raising=False)

    with pytest.raises(OKXPositionModeError, match="(?i)net mode|one-way"):
        reconcile = adapter.reconcile_at_startup
        reconcile(engine, ["okx_perp:BTC-USDT-SWAP"])


@pytest.mark.parametrize(
    "cross_first", [True, False], ids=["cross-then-isolated", "isolated-then-cross"]
)
def test_okx_get_positions_counts_only_cross_never_overwritten_by_isolated(
    monkeypatch: pytest.MonkeyPatch, cross_first: bool
) -> None:
    adapter = OKXExchangeAdapter(api_key="k", api_secret="s", passphrase="p")
    cross_row = {
        "instId": "BTC-USDT-SWAP",
        "mgnMode": "cross",
        "pos": "300",
        "posSide": "net",
        "avgPx": "60000",
        "last": "61000",
    }
    isolated_row = {
        "instId": "BTC-USDT-SWAP",
        "mgnMode": "isolated",
        "pos": "-100",
        "posSide": "net",
        "avgPx": "59000",
        "last": "61000",
    }
    rows = [cross_row, isolated_row] if cross_first else [isolated_row, cross_row]

    def get(path: str, params: dict[str, str]) -> SimpleNamespace:
        assert path == "/api/v5/account/positions"
        if params["instType"] == "SWAP":
            return SimpleNamespace(json=lambda: {"code": "0", "msg": "", "data": rows})
        return SimpleNamespace(json=lambda: {"code": "0", "msg": "", "data": []})

    monkeypatch.setattr(adapter, "_get", get, raising=False)
    monkeypatch.setattr(adapter, "_spot_balances", dict, raising=False)
    monkeypatch.setattr(
        adapter,
        "_get_instrument_info",
        lambda _i, _t: {"ctVal": Decimal("0.01"), "lotSz": Decimal("1"), "minSz": Decimal("1")},
        raising=False,
    )

    positions = adapter.get_positions()
    swap = positions["okx_perp:BTC-USDT-SWAP"]
    assert swap.quantity == Decimal("3.00")


def test_okx_get_positions_refuses_duplicate_cross_rows_instead_of_overwriting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = OKXExchangeAdapter(api_key="k", api_secret="s", passphrase="p")
    rows = [
        {
            "instId": "BTC-USDT-SWAP",
            "mgnMode": "cross",
            "pos": "300",
            "posSide": "long",
            "avgPx": "60000",
            "last": "61000",
        },
        {
            "instId": "BTC-USDT-SWAP",
            "mgnMode": "cross",
            "pos": "200",
            "posSide": "short",
            "avgPx": "60500",
            "last": "61000",
        },
    ]

    def get(path: str, params: dict[str, str]) -> SimpleNamespace:
        if params["instType"] == "SWAP":
            return SimpleNamespace(json=lambda: {"code": "0", "msg": "", "data": rows})
        return SimpleNamespace(json=lambda: {"code": "0", "msg": "", "data": []})

    monkeypatch.setattr(adapter, "_get", get, raising=False)
    monkeypatch.setattr(adapter, "_spot_balances", dict, raising=False)
    monkeypatch.setattr(
        adapter,
        "_get_instrument_info",
        lambda _i, _t: {"ctVal": Decimal("0.01"), "lotSz": Decimal("1"), "minSz": Decimal("1")},
        raising=False,
    )

    with pytest.raises(OKXPositionModeError):
        adapter.get_positions()


def test_closable_position_quantity_shared_for_long_short_split_and_okx_swaps() -> None:
    # Long equity/spot: customer bought 1 extra -> close min(10, 11) = -10.
    assert closable_position_quantity(
        Decimal("10"),
        _mismatch("alpaca_equity:SPY", ("10", "11", "11"), is_equity=True),
    ) == Decimal("-10")
    # Long equity/spot: customer sold 4 -> close min(10, 6) = -6.
    assert closable_position_quantity(
        Decimal("10"),
        _mismatch("alpaca_equity:SPY", ("10", "6", "6"), is_equity=True),
    ) == Decimal("-6")
    # Short equity: customer added short 1 -> close min(10, 11) = +10.
    assert closable_position_quantity(
        Decimal("-10"),
        _mismatch("alpaca_equity:SPY", ("-10", "-11", "-11"), is_equity=True),
    ) == Decimal("10")
    # Short equity: customer covered 4 -> close min(10, 6) = +6; covered & flipped long -> 0.
    assert closable_position_quantity(
        Decimal("-10"),
        _mismatch("alpaca_equity:SPY", ("-10", "-6", "-6"), is_equity=True),
    ) == Decimal("6")
    assert closable_position_quantity(
        Decimal("-10"),
        _mismatch("alpaca_equity:SPY", ("-10", "2", "2"), is_equity=True),
    ) == Decimal("0")
    # Unconfirmed possible stock split -> NO stop or loss close until cleared.
    assert closable_position_quantity(
        Decimal("10"),
        _mismatch(
            "alpaca_equity:SPY",
            ("10", "20", "20"),
            is_equity=True,
            status=AccountComparisonStatus.POSSIBLE_SPLIT,
        ),
    ) == Decimal("0")
    # OKX swap long/short: same dir min(3, 2) or min(3, 5); net 0 or opposite -> 0.
    assert closable_position_quantity(
        Decimal("3"),
        _mismatch("okx_perp:BTC-USDT-SWAP", ("3", "2", "2"), is_contract=True),
    ) == Decimal("-2")
    assert closable_position_quantity(
        Decimal("3"),
        _mismatch("okx_perp:BTC-USDT-SWAP", ("3", "5", "5"), is_contract=True),
    ) == Decimal("-3")
    assert closable_position_quantity(
        Decimal("-3"),
        _mismatch("okx_perp:BTC-USDT-SWAP", ("-3", "-2", "-2"), is_contract=True),
    ) == Decimal("2")
    assert closable_position_quantity(
        Decimal("3"),
        _mismatch("okx_perp:BTC-USDT-SWAP", ("3", "0", "0"), is_contract=True),
    ) == Decimal("0")
    assert closable_position_quantity(
        Decimal("3"),
        _mismatch("okx_perp:BTC-USDT-SWAP", ("3", "-1", "-1"), is_contract=True),
    ) == Decimal("0")
    assert closable_position_quantity(
        Decimal("-3"),
        _mismatch("okx_perp:BTC-USDT-SWAP", ("-3", "1", "1"), is_contract=True),
    ) == Decimal("0")


def test_account_comparison_rounding_5s_confirm_and_two_equal_recovery() -> None:
    tracker = AccountComparisonTracker()
    iid = "okx_perp:BTC-USDT-SWAP"
    # OKX swap step lotSz(1) * ctVal(0.01) = 0.01: gap 0.009 < 0.01 is EQUAL.
    r0 = tracker.record_sample(
        InstrumentAccountState(
            instrument_id=iid,
            record_quantity=Decimal("3.000"),
            account_quantity=Decimal("3.009"),
            free_quantity=Decimal("3.009"),
            order_step=Decimal("0.01"),
            is_contract=True,
            is_equity=False,
        ),
        _t(0),
    )
    assert r0.status is AccountComparisonStatus.MATCHED

    # First check differing by >= 1 step does not pause immediately (needs second check 5s apart).
    diff_state = InstrumentAccountState(
        instrument_id=iid,
        record_quantity=Decimal("3.00"),
        account_quantity=Decimal("2.00"),
        free_quantity=Decimal("2.00"),
        order_step=Decimal("0.01"),
        is_contract=True,
        is_equity=False,
    )
    r1 = tracker.record_sample(diff_state, _t(10))
    assert r1.status is AccountComparisonStatus.MATCHED

    # 4 seconds later is still too early; at 5 seconds the same gap confirms MISMATCH.
    assert tracker.record_sample(diff_state, _t(14)).status is AccountComparisonStatus.MATCHED
    r2 = tracker.record_sample(diff_state, _t(15))
    assert r2.status is AccountComparisonStatus.MISMATCH
    assert "3" in r2.reason and "2" in r2.reason
    assert "The bot's stop-loss can close at most 2 long, not 3 long." in r2.reason
    assert "The bot has stopped opening new positions in BTC-USDT-SWAP." in r2.reason
    assert "Stopping the bot does not close positions on OKX." in r2.reason

    # Contract 0-held and opposite-side branches also scope to symbol & avoid OKX for non-OKX venues
    zero_state = InstrumentAccountState(
        instrument_id=iid,
        record_quantity=Decimal("2"),
        account_quantity=Decimal("0"),
        free_quantity=Decimal("0"),
        order_step=Decimal("0.01"),
        is_contract=True,
        is_equity=False,
    )
    zero_res = tracker.record_sample(zero_state, _t(20), force_confirm=True)
    assert "The bot has stopped opening new positions in BTC-USDT-SWAP." in zero_res.reason
    assert "Stopping the bot does not close positions on OKX." in zero_res.reason

    other_contract_tracker = AccountComparisonTracker()
    other_state = InstrumentAccountState(
        instrument_id="hyperliquid_perp:ETH-USD",
        record_quantity=Decimal("2"),
        account_quantity=Decimal("-1"),
        free_quantity=Decimal("-1"),
        order_step=Decimal("0.01"),
        is_contract=True,
        is_equity=False,
    )
    other_res = other_contract_tracker.record_sample(other_state, _t(20), force_confirm=True)
    assert "OKX" not in other_res.reason
    assert "OKX" not in other_res.way_out
    assert "The bot has stopped opening new positions in ETH-USD." in other_res.reason
    assert "Stopping the bot does not close positions on exchange." in other_res.reason

    # 1000 vs 1001 shares (0.1% diff): still differs because 1 >= step 1 (no percentage!).
    eq_tracker = AccountComparisonTracker()
    eq_state = InstrumentAccountState(
        instrument_id="alpaca_equity:SPY",
        record_quantity=Decimal("1000"),
        account_quantity=Decimal("1001"),
        free_quantity=Decimal("1001"),
        order_step=Decimal("1"),
        is_contract=False,
        is_equity=True,
        explained_by_order=True,
    )
    eq_tracker.record_sample(eq_state, _t(0))
    eq_res = eq_tracker.record_sample(eq_state, _t(5))
    assert eq_res.status is AccountComparisonStatus.MISMATCH
    expected_way_out = (
        "The bot has stopped opening new positions in SPY while they differ. "
        "Check your account, then use Check again or Stop the bot. "
        "Stopping the bot does not close positions at your broker or exchange."
    )
    assert expected_way_out in eq_res.reason
    assert "yourself, then check again" not in eq_res.reason

    # Auto-recovery needs TWO equal checks in a row.
    equal_state = InstrumentAccountState(
        instrument_id=iid,
        record_quantity=Decimal("3.00"),
        account_quantity=Decimal("3.00"),
        free_quantity=Decimal("3.00"),
        order_step=Decimal("0.01"),
        is_contract=True,
        is_equity=False,
    )
    assert tracker.record_sample(equal_state, _t(60)).status is AccountComparisonStatus.MISMATCH
    assert tracker.record_sample(equal_state, _t(120)).status is AccountComparisonStatus.MATCHED


def test_account_comparison_unanswered_3m_and_not_known_yet_1m_email_suppression() -> None:
    tracker = AccountComparisonTracker()
    iid = "coinbase_spot:BTC-USD"

    # Bad answer never creates a mismatch; 3 min continuous missing -> UNANSWERED.
    assert (
        tracker.record_failure(iid, _t(0), venue_label="Coinbase").status
        is AccountComparisonStatus.MATCHED
    )
    assert (
        tracker.record_failure(iid, _t(179), venue_label="Coinbase").status
        is AccountComparisonStatus.MATCHED
    )
    unans = tracker.record_failure(iid, _t(180), venue_label="Coinbase")
    assert unans.status is AccountComparisonStatus.UNANSWERED
    assert "3 minutes" in unans.reason

    # Unclear own order -> NOT_KNOWN_YET, suppresses email for 1 minute (< 60s).
    nk_tracker = AccountComparisonTracker()
    nk1 = nk_tracker.record_unknown_order(iid, _t(0))
    assert nk1.status is AccountComparisonStatus.NOT_KNOWN_YET
    assert nk1.suppress_email is True
    nk2 = nk_tracker.record_unknown_order(iid, _t(60))
    assert nk2.status is AccountComparisonStatus.NOT_KNOWN_YET
    assert nk2.suppress_email is False


def test_equity_unexplained_gap_flags_possible_split_with_zero_closable() -> None:
    tracker = AccountComparisonTracker()
    iid = "alpaca_equity:NVDA"
    # Quantity doubled 10 -> 20, no broker order explains it and no split confirmed.
    s = InstrumentAccountState(
        instrument_id=iid,
        record_quantity=Decimal("10"),
        account_quantity=Decimal("20"),
        free_quantity=Decimal("20"),
        order_step=Decimal("1"),
        is_contract=False,
        is_equity=True,
        explained_by_order=False,
        confirmed_split_ratio=None,
    )
    tracker.record_sample(s, _t(0))
    verdict = tracker.record_sample(s, _t(5))
    assert verdict.status is AccountComparisonStatus.POSSIBLE_SPLIT
    assert closable_position_quantity(Decimal("10"), verdict) == Decimal("0")


def test_first_start_holding_error_exact_text() -> None:
    err = FirstStartHoldingError("alpaca_equity:SPY", Decimal("600"))
    assert str(err) == "This account already holds 600 SPY. Use an account without SPY."


def test_coinbase_hosted_bot_holding_eth_and_flat_btc_starts_blocks_btc_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coinbase bot holds ETH, flat in BTC where customer bought 0.5 BTC."""
    adapter = CoinbaseExchangeAdapter(
        token_provider=lambda: "test-token",
    )
    accounts = [
        {
            "currency": "ETH",
            "available_balance": {"value": "2"},
            "hold": {"value": "0"},
        },
        {
            "currency": "BTC",
            "available_balance": {"value": "0.5"},
            "hold": {"value": "0"},
        },
    ]
    monkeypatch.setattr(adapter, "_listed_accounts", lambda: iter(accounts), raising=False)
    monkeypatch.setattr(adapter, "get_pending_orders", lambda _ids: (), raising=False)
    monkeypatch.setattr(
        adapter,
        "_increments",
        lambda _p: SimpleNamespace(base=Decimal("0.0001"), price=Decimal("0.01")),
        raising=False,
    )

    eth = "coinbase_spot:ETH-USD"
    btc = "coinbase_spot:BTC-USD"
    t0 = _t(0)
    engine = _sim_engine({t0: [_qty_sig(eth, "buy-eth", "2", t0)]})
    engine.process_step([_bar_at(eth, t0, 3000.0), _bar_at(btc, t0, 60000.0)])
    engine.process_step([_bar_at(eth, _t(86400), 3000.0), _bar_at(btc, _t(86400), 60000.0)])

    # Must NOT raise UnbookedHoldingError when the bot already has a record in ETH-USD!
    reconcile = adapter.reconcile_at_startup
    reconcile(engine, [eth, btc])

    eth_cmp = engine.account_comparison(eth)
    btc_cmp = engine.account_comparison(btc)
    assert eth_cmp is not None and eth_cmp.status is AccountComparisonStatus.MATCHED
    assert btc_cmp is not None and btc_cmp.status is AccountComparisonStatus.MISMATCH
    assert btc_cmp.blocks_opening() is True


class _ScriptStrategy(StrategyBase):
    def __init__(self, script: dict[datetime, list[Signal]]) -> None:
        self._script = script

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        return list(self._script.get(context.timestamp - timedelta(days=1), ()))


def _bar_at(instrument_id: str, ts: datetime, price: float, *, low: float | None = None) -> Bar:
    return Bar(
        instrument_id=instrument_id,
        timestamp=ts,
        frequency=Frequency.D_1,
        open=price,
        high=price,
        low=price if low is None else low,
        close=price,
        volume=1_000_000.0,
        trade_count=1,
        is_sealed=True,
    )


def _sim_engine(
    script: dict[datetime, list[Signal]],
    *,
    max_trade_loss_pct: str | None = None,
) -> TradingEngine:
    base_limits = default_pre_trade_limits().to_dict()
    if max_trade_loss_pct is not None:
        base_limits["max_trade_loss_pct"] = max_trade_loss_pct
    limits = pre_trade_limits_from_dict(base_limits)
    return TradingEngine(
        strategy=_ScriptStrategy(script),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(
                fees_maker_bps=0.0,
                fees_taker_bps=0.0,
                slippage_bps=0.0,
                stop_fill_model=StopFillModel.LEGACY_STOP_LIMIT,
            )
        ),
        config=EngineConfig(
            initial_capital=Decimal("100000"),
            primary_frequency="1d",
            frequencies=["1d"],
            limits=limits,
            stop_fill_model=StopFillModel.LEGACY_STOP_LIMIT,
        ),
    )


def _qty_sig(instrument_id: str, sid: str, qty: str, ts: datetime) -> Signal:
    return Signal(
        signal_id=sid,
        strategy_id="t",
        instrument_id=instrument_id,
        timestamp=ts,
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal(qty),
        confidence=1.0,
        order_type=SignalOrderType.MARKET,
    )


def test_item_2050_real_coinbase_engine_blocks_btc_buys_and_keeps_eth_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coinbase bot holds ETH, blocks customer BTC buys, and keeps ETH stop."""
    eth = "coinbase_spot:ETH-USD"
    btc = "coinbase_spot:BTC-USD"
    t0 = _t(0)
    t1 = _t(86400)
    t2 = _t(172800)
    t3 = _t(259200)
    engine = _sim_engine(
        {
            t0: [_qty_sig(eth, "buy-eth", "2", t0)],
            t1: [
                Signal(
                    signal_id="trail-eth",
                    strategy_id="t",
                    instrument_id=eth,
                    timestamp=t1,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=Decimal("0"),
                    confidence=1.0,
                    order_type=SignalOrderType.TRAIL,
                    trail_distance=Decimal("6000"),
                    arm_distance=Decimal("6000"),
                    hard_stop_distance=Decimal("100"),
                ),
            ],
            t2: [_qty_sig(btc, "buy-btc", "0.5", t2)],
        }
    )
    engine.process_step([_bar_at(eth, t0, 3000.0), _bar_at(btc, t0, 60000.0)])
    engine.process_step([_bar_at(eth, t1, 3000.0), _bar_at(btc, t1, 60000.0)])
    assert engine._tracker.get_position_quantity(eth) == Decimal("2")

    adapter = CoinbaseExchangeAdapter(token_provider=lambda: "test-token")
    accounts = [
        {"currency": "ETH", "available_balance": {"value": "2"}, "hold": {"value": "0"}},
        {"currency": "BTC", "available_balance": {"value": "0.5"}, "hold": {"value": "0"}},
    ]
    monkeypatch.setattr(adapter, "_listed_accounts", lambda: iter(accounts), raising=False)
    monkeypatch.setattr(adapter, "get_pending_orders", lambda _ids: (), raising=False)
    monkeypatch.setattr(
        adapter,
        "_increments",
        lambda _p: SimpleNamespace(base=Decimal("0.0001"), price=Decimal("0.01")),
        raising=False,
    )
    adapter.reconcile_at_startup(engine, [eth, btc])

    eth_cmp = engine.account_comparison(eth)
    btc_cmp = engine.account_comparison(btc)
    assert eth_cmp is not None and eth_cmp.status is AccountComparisonStatus.MATCHED
    assert btc_cmp is not None and btc_cmp.status is AccountComparisonStatus.MISMATCH
    assert btc_cmp.blocks_opening()

    # Bar 2 queues BTC buy + ETH hard stop triggers on low=2800 (-6.7%).
    engine.process_step([_bar_at(eth, t2, 2900.0, low=2800.0), _bar_at(btc, t2, 60000.0)])
    engine.process_step([_bar_at(eth, t3, 2840.0), _bar_at(btc, t3, 60000.0)])

    assert engine._tracker.get_position_quantity(btc) == Decimal("0")
    assert engine._tracker.get_position_quantity(eth) == Decimal("0")


@pytest.mark.parametrize(
    ("direction", "free_qty", "expected_close"),
    [("10", "6", "-6"), ("-10", "-4", "4")],
    ids=["long-free-6", "short-net-4"],
)
def test_loss_limit_and_protective_exit_share_closable_quantity(
    direction: str, free_qty: str, expected_close: str
) -> None:
    """Loss limit and protective exit both obey closable_quantity (long & short)."""
    iid = "okx_perp:BTC-USDT-SWAP"
    t0 = _t(0)
    t1 = _t(86400)
    t2 = _t(172800)
    engine = _sim_engine(
        {t0: [_qty_sig(iid, "entry", direction, t0)]},
        max_trade_loss_pct="0.1",
    )
    engine.process_step([_bar_at(iid, t0, 100.0)])
    engine.process_step([_bar_at(iid, t1, 100.0)])
    assert engine._tracker.get_position_quantity(iid) == Decimal(direction)

    state = InstrumentAccountState(
        instrument_id=iid,
        record_quantity=Decimal(direction),
        account_quantity=Decimal(free_qty),
        free_quantity=Decimal(free_qty),
        order_step=Decimal("1"),
        is_contract=True,
        is_equity=False,
    )
    engine.record_account_comparison_sample(state, t1, force_confirm=True)
    # Trigger loss limit (>10% adverse move: 85 for long, 115 for short).
    bad_price = 85.0 if Decimal(direction) > 0 else 115.0
    engine.process_step([_bar_at(iid, t2, bad_price)])

    loss_trades = [t for t in engine.trades if t.reason == TRADE_LOSS_REASON]
    assert len(loss_trades) == 1
    assert loss_trades[0].quantity == Decimal(expected_close)


def test_polymarket_settled_unclaimed_is_matched_and_extra_shares_mismatch() -> None:
    iid = "polymarket:contract-1"
    engine = _sim_engine({})
    engine._record_trade(
        Trade("entry", iid, _t(0), Decimal("10"), Decimal("0.50"), fill_type="market")
    )
    engine._record_trade(
        Trade(
            "settlement_1",
            iid,
            _t(60),
            Decimal("-10"),
            Decimal("1.00"),
            reason="resolution_settlement",
            fill_type="settlement",
        )
    )
    assert engine._tracker.get_position_quantity(iid) == Decimal("0")
    assert engine.is_settled_unclaimed(iid, Decimal("10"), Decimal("0.01")) is True
    # Extra unclaimed shares beyond settled size DO mismatch.
    assert engine.is_settled_unclaimed(iid, Decimal("15"), Decimal("0.01")) is False


def test_sandwich_read_retries_when_orders_change_and_reports_unknown() -> None:
    reads = [
        [OrderFillSnapshot("o1", "alpaca_equity:SPY", Decimal("2"), False, False)],
        [OrderFillSnapshot("o1", "alpaca_equity:SPY", Decimal("5"), True, False)],
        [OrderFillSnapshot("o1", "alpaca_equity:SPY", Decimal("5"), True, False)],
        [OrderFillSnapshot("o1", "alpaca_equity:SPY", Decimal("5"), True, False)],
    ]
    pos_calls = 0

    def read_orders() -> list[OrderFillSnapshot]:
        return reads.pop(0)

    def read_positions() -> dict[str, Decimal]:
        nonlocal pos_calls
        pos_calls += 1
        return {"alpaca_equity:SPY": Decimal("5")}

    stable, has_unknown, orders, positions = read_orders_positions_sandwich(
        read_orders=read_orders, read_positions=read_positions
    )
    assert stable is True
    assert has_unknown is False
    assert pos_calls == 2
    assert positions == {"alpaca_equity:SPY": Decimal("5")}
    assert orders[0].filled_quantity == Decimal("5")

    unk_stable, unk_flag, _, unk_pos = read_orders_positions_sandwich(
        read_orders=lambda: [
            OrderFillSnapshot("o2", "alpaca_equity:SPY", Decimal("0"), False, True)
        ],
        read_positions=lambda: {},
    )
    assert (unk_stable, unk_flag, unk_pos) == (False, True, None)


def test_unconfirmed_split_is_refused_by_live_adapter_and_pause_survives_not_known_yet() -> None:
    pos = _pos("alpaca_equity:NVDA", "10", "100")
    broker = VenuePosition("alpaca_equity:NVDA", Decimal("20"), Decimal("50"), Decimal("50"))
    # Even at half price, without an explicit split event LiveAdapter refuses to guess a split.
    assert LiveAdapter._confirm_broker_split_ratio(pos, broker, Decimal("50"), None) is None
    assert LiveAdapter._confirm_broker_split_ratio(
        pos, broker, Decimal("50"), Decimal("2")
    ) == Decimal("2")

    tracker = AccountComparisonTracker()
    iid = "okx_spot:BTC-USDT"
    diff = InstrumentAccountState(
        iid, Decimal("1.0"), Decimal("0.5"), Decimal("0.5"), Decimal("0.0001"), False, False
    )
    tracker.record_sample(diff, _t(0), force_confirm=True)
    # Coin-fee adjusted record matches account when within 1 step; NOT_KNOWN_YET in between
    # cannot bypass the 2-consecutive-equal-checks requirement.
    assert tracker.record_unknown_order(iid, _t(10)).status is AccountComparisonStatus.NOT_KNOWN_YET
    eq = InstrumentAccountState(
        iid, Decimal("0.999"), Decimal("0.999"), Decimal("0.999"), Decimal("0.0001"), False, False
    )
    assert tracker.record_sample(eq, _t(60)).status is not AccountComparisonStatus.MATCHED
    assert tracker.record_sample(eq, _t(120)).status is AccountComparisonStatus.MATCHED


def test_alpaca_first_start_refuses_existing_shares_with_clear_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = AlpacaExchangeAdapter(
        account=AlpacaOwnerAccount(
            env=AlpacaEnv.PAPER,
            access_token="tok",
            account_number="PA123",
            instrument_ids=("alpaca_equity:SPY",),
            admissions=(),
        )
    )
    engine = _DummyOkxConfigEngine()
    monkeypatch.setattr(adapter, "_require_declared_account", lambda: None, raising=False)
    monkeypatch.setattr(adapter, "get_pending_orders", lambda _ids: (), raising=False)
    monkeypatch.setattr(adapter, "_bind", lambda _id: None, raising=False)
    monkeypatch.setattr(
        adapter,
        "get_positions",
        lambda: {
            "alpaca_equity:SPY": VenuePosition(
                "alpaca_equity:SPY", Decimal("600"), Decimal("500"), Decimal("510")
            )
        },
        raising=False,
    )
    with pytest.raises(FirstStartHoldingError, match="This account already holds 600 SPY"):
        reconcile = adapter.reconcile_at_startup
        reconcile(engine)


def test_coinbase_first_start_refuses_unbooked_holdings(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = CoinbaseExchangeAdapter(token_provider=lambda: "test-token")
    engine = _DummyOkxConfigEngine()
    monkeypatch.setattr(
        adapter,
        "_listed_accounts",
        lambda: iter(
            [{"currency": "BTC", "available_balance": {"value": "1"}, "hold": {"value": "0"}}]
        ),
        raising=False,
    )
    monkeypatch.setattr(adapter, "get_pending_orders", lambda _ids: (), raising=False)
    monkeypatch.setattr(
        adapter,
        "_increments",
        lambda _p: SimpleNamespace(base=Decimal("0.0001"), price=Decimal("0.01")),
        raising=False,
    )
    monkeypatch.setattr(adapter, "get_positions", dict, raising=False)
    with pytest.raises(UnbookedHoldingError, match="coinbase_spot:BTC-USD: 1"):
        reconcile = adapter.reconcile_at_startup
        reconcile(engine, ["coinbase_spot:BTC-USD"])


def test_coinbase_first_start_flat_populates_account_comparisons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = CoinbaseExchangeAdapter(token_provider=lambda: "test-token")
    engine = _sim_engine({})
    monkeypatch.setattr(adapter, "_listed_accounts", lambda: iter(()), raising=False)
    monkeypatch.setattr(adapter, "get_pending_orders", lambda _ids: (), raising=False)
    monkeypatch.setattr(
        adapter,
        "_increments",
        lambda _p: SimpleNamespace(base=Decimal("0.0001"), price=Decimal("0.01")),
        raising=False,
    )

    adapter.reconcile_at_startup(engine, ["coinbase_spot:BTC-USD", "coinbase_spot:ETH-USD"])

    for iid in ("coinbase_spot:BTC-USD", "coinbase_spot:ETH-USD"):
        cmp = engine.account_comparison(iid)
        assert cmp is not None
        assert cmp.status is AccountComparisonStatus.MATCHED
        assert cmp.record_quantity == Decimal("0")
        assert cmp.account_quantity == Decimal("0")


def test_coinbase_and_okx_shared_spot_coin_multipair_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    btc_usd = "coinbase_spot:BTC-USD"
    btc_usdc = "coinbase_spot:BTC-USDC"
    t0 = _t(0)
    t1 = _t(86400)
    engine = _sim_engine(
        {
            t0: [
                _qty_sig(btc_usd, "buy-usd", "0.4", t0),
                _qty_sig(btc_usdc, "buy-usdc", "0.6", t0),
            ]
        }
    )
    engine.process_step([_bar_at(btc_usd, t0, 60000.0), _bar_at(btc_usdc, t0, 60000.0)])
    engine.process_step([_bar_at(btc_usd, t1, 60000.0), _bar_at(btc_usdc, t1, 60000.0)])

    cb = CoinbaseExchangeAdapter(token_provider=lambda: "test-token")
    btc_balance = [{"value": "1.0"}]
    monkeypatch.setattr(
        cb,
        "_listed_accounts",
        lambda: iter(
            [{"currency": "BTC", "available_balance": btc_balance[0], "hold": {"value": "0"}}]
        ),
        raising=False,
    )
    monkeypatch.setattr(cb, "get_pending_orders", lambda _ids: (), raising=False)
    monkeypatch.setattr(
        cb,
        "_increments",
        lambda _p: SimpleNamespace(base=Decimal("0.0001"), price=Decimal("0.01")),
        raising=False,
    )

    # Matching multi-pair holdings must NOT trigger false MISMATCH on either pair.
    cb.reconcile_at_startup(engine, [btc_usd, btc_usdc])
    for iid, expected_free in ((btc_usd, Decimal("0.4")), (btc_usdc, Decimal("0.6"))):
        cmp = engine.account_comparison(iid)
        assert cmp is not None
        assert cmp.status is AccountComparisonStatus.MATCHED
        assert cmp.free_quantity == expected_free

    # Extra 0.5 BTC bought by customer externally must block BOTH pairs.
    btc_balance[0] = {"value": "1.5"}
    cb.reconcile_at_startup(engine, [btc_usd, btc_usdc])
    for iid in (btc_usd, btc_usdc):
        cmp = engine.account_comparison(iid)
        assert cmp is not None
        assert cmp.status is AccountComparisonStatus.MISMATCH
        assert cmp.blocks_opening() is True

    # Periodic / OKX spot multi-pair check when customer sold 0.6 BTC externally:
    # Periodic / OKX spot multi-pair check when customer sold 0.2 BTC externally:
    # remaining 0.1 BTC belongs to BTC-USDT's 0.1 record and BTC-USDC has 0.2 record,
    # so neither pair may borrow the other pair's coins on close (closable = 0).
    okx_usdt = "okx_spot:BTC-USDT"
    okx_usdc = "okx_spot:BTC-USDC"
    okx_engine = _sim_engine(
        {
            t0: [
                _qty_sig(okx_usdt, "okx-usdt", "0.1", t0),
                _qty_sig(okx_usdc, "okx-usdc", "0.2", t0),
            ]
        }
    )
    okx_engine.process_step([_bar_at(okx_usdt, t0, 60000.0), _bar_at(okx_usdc, t0, 60000.0)])
    okx_engine.process_step([_bar_at(okx_usdt, t1, 60000.0), _bar_at(okx_usdc, t1, 60000.0)])
    assert okx_engine._tracker.get_position_quantity(okx_usdt) == Decimal("0.1")
    assert okx_engine._tracker.get_position_quantity(okx_usdc) == Decimal("0.2")

    okx_account = {"qty": Decimal("0.1")}

    class _FakeOkxVenue:
        execution_venue = "okx"

        def get_positions(self) -> dict[str, VenuePosition]:
            q = okx_account["qty"]
            return {
                okx_usdt: VenuePosition(okx_usdt, q, Decimal("60000"), Decimal("60000")),
                okx_usdc: VenuePosition(okx_usdc, q, Decimal("60000"), Decimal("60000")),
            }

        def get_pending_orders(self, _ids: list[str]) -> list[object]:
            return []

        def unplaceable_below(self, _iid: str) -> Decimal:
            return Decimal("0.0001")

    live = LiveAdapter(
        execution_engine=ExecutionEngine(exchange_adapter=cast(ExchangeAdapter, _FakeOkxVenue())),
        pacing=LiveAdapterPacing(
            fill_timeout_seconds=0.0, sleeper=lambda _s: None, clock=lambda: 0.0
        ),
        order_admission=SimpleNamespace(admit=lambda _r: None),
    )
    results = live.compare_account(
        okx_engine,
        [okx_usdt, okx_usdc],
        context=AccountCompareContext(force_confirm=True),
    )
    for iid, qty in ((okx_usdt, Decimal("0.1")), (okx_usdc, Decimal("0.2"))):
        assert results[iid].status is AccountComparisonStatus.MISMATCH
        assert results[iid].free_quantity == Decimal("0")
        assert closable_position_quantity(qty, results[iid]) == Decimal("0")


def test_quote_retry_exit_skips_when_open_exit_blocked_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = "alpaca_equity:SPY"
    t0 = datetime(2026, 12, 28, 15, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(days=1)
    t2 = t0 + timedelta(days=2)
    engine = _sim_engine({t0: [_qty_sig(spy, "buy-spy", "10", t0)]})
    engine.process_step([_bar_at(spy, t0, 100.0)])
    engine.process_step([_bar_at(spy, t1, 100.0)])
    engine.process_step([_bar_at(spy, t2, 100.0)])
    assert engine._tracker.get_position_quantity(spy) == Decimal("10")
    engine.record_account_comparison_sample(
        InstrumentAccountState(
            instrument_id=spy,
            record_quantity=Decimal("10"),
            account_quantity=Decimal("5"),
            free_quantity=Decimal("5"),
            order_step=Decimal("1"),
            is_contract=False,
            is_equity=True,
        ),
        t2,
        force_confirm=True,
    )
    assert engine._open_exit_blocked_zero(spy) is True

    retried: list[str] = []
    monkeypatch.setattr(
        engine._exchange,
        "retry_exit",
        lambda bar, _ts: retried.append(bar.instrument_id) or [],
    )
    assert engine._retry_exit_on_quote(_bar_at(spy, t2 + timedelta(seconds=60), 99.0)) == []
    assert retried == []


def test_unanswered_then_mismatch_stays_paused_without_fabricating_matched() -> None:
    """UNANSWERED -> mismatch must never clear blocks_opening() for the 5s window."""
    tracker = AccountComparisonTracker()
    iid = "coinbase_spot:BTC-USD"

    assert tracker.record_failure(iid, _t(0)).status is AccountComparisonStatus.MATCHED
    unans = tracker.record_failure(iid, _t(180))
    assert unans.status is AccountComparisonStatus.UNANSWERED
    assert unans.blocks_opening() is True

    # A mismatch observed right after UNANSWERED must transition immediately, not wait 5s.
    first_gap = InstrumentAccountState(
        instrument_id=iid,
        record_quantity=Decimal("1.5"),
        account_quantity=Decimal("0"),
        free_quantity=Decimal("0"),
        order_step=Decimal("0.01"),
        is_contract=False,
        is_equity=False,
    )
    verdict = tracker.record_sample(first_gap, _t(181))
    assert verdict.status is AccountComparisonStatus.MISMATCH
    assert verdict.blocks_opening() is True
    assert verdict.account_quantity == Decimal("0")


def test_not_known_yet_then_mismatch_stays_paused_and_keep_prior_never_unpauses() -> None:
    """NOT_KNOWN_YET -> mismatch transitions immediately and preserves blocking."""
    tracker = AccountComparisonTracker()
    iid = "alpaca_equity:NVDA"

    unknown = tracker.record_unknown_order(iid, _t(0))
    assert unknown.status is AccountComparisonStatus.NOT_KNOWN_YET
    assert unknown.blocks_opening() is True

    gap = InstrumentAccountState(
        instrument_id=iid,
        record_quantity=Decimal("10"),
        account_quantity=Decimal("20"),
        free_quantity=Decimal("20"),
        order_step=Decimal("1"),
        is_contract=False,
        is_equity=True,
        explained_by_order=False,
    )
    # Direct _keep_unpaused_prior defense: never overwrite a paused prior with MATCHED.
    assert tracker._keep_unpaused_prior(gap, unknown, _t(1)) is unknown

    # Even within the 5s window, a mismatch after NOT_KNOWN_YET must stay paused immediately.
    verdict = tracker.record_sample(gap, _t(1))
    assert verdict.status is AccountComparisonStatus.POSSIBLE_SPLIT
    assert verdict.blocks_opening() is True
    assert verdict.account_quantity == Decimal("20")

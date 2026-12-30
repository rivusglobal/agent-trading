"""The strategy loss limits close positions and stop entries, the same in every simulated mode."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from rivus.adapters.local.state_manager import StateManager
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine import loss_limit_words
from rivus.core.trading.engine.attachments import EngineAttachments
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.constant import SUB_MINIMUM_TOP_UP_REASON
from rivus.core.trading.engine.execution.adapter import (
    FillResult,
    SimulatedAdapter,
    SimulatedFillSettings,
)
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter, LiveAdapterPacing
from rivus.core.trading.engine.loss_guard_steps import (
    LOSS_GUARD_LIVE_CLOSE_ONLY_ENV,
    LOSS_GUARD_RAN_ENV,
    TRADE_LOSS_REASON,
    LossGuardState,
    LossStop,
)
from rivus.core.trading.engine.orders.errors import OrderCancelHeldError
from rivus.core.trading.engine.orders.loss_guard_fence import (
    LOSS_GUARD_SYNC_REQUIRED_ENV,
    LossGuardSyncUnavailableError,
)
from rivus.core.trading.engine.orders.stop_types import StopFillModel, StopFillRequest
from rivus.core.trading.engine.orders.types import SubmitOrder
from rivus.core.trading.engine.risk.pre_trade_limits import (
    default_pre_trade_limits,
    pre_trade_limits_from_dict,
)
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.live.state_records import StateCorruptionError

_BTC = "coinbase_spot:BTC-USD"
_ETH = "coinbase_spot:ETH-USD"
_START = datetime(2026, 11, 19, tzinfo=timezone.utc)


class _Targets(StrategyBase):
    """Asks for the given BTC quantity on the step opening at each listed time."""

    def __init__(self, targets: dict[datetime, str], frequency: timedelta) -> None:
        self._targets = targets
        self._frequency = frequency

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        quantity = self._targets.get(context.timestamp - self._frequency)
        if quantity is None:
            return []
        common: dict[str, Any] = {
            "strategy_id": "t",
            "instrument_id": _BTC,
            "timestamp": context.timestamp,
            "confidence": 1.0,
        }
        return [
            Signal(
                signal_id=f"s-{context.timestamp.isoformat()}",
                signal_type=SignalType.TARGET_QUANTITY,
                value=Decimal(quantity),
                **common,
            )
        ]


def _bar(opened: datetime, price: float, low: float | None = None, instrument: str = _BTC) -> Bar:
    return Bar(
        instrument_id=instrument,
        timestamp=opened,
        frequency=Frequency.D_1,
        open=price,
        high=price,
        low=price if low is None else low,
        close=price,
        volume=1_000_000.0,
        trade_count=1,
        is_sealed=True,
    )


def _engine(
    targets: dict[datetime, str],
    model: StopFillModel = StopFillModel.LEGACY_STOP_LIMIT,
    **limits: str,
) -> TradingEngine:
    config_limits = pre_trade_limits_from_dict({**default_pre_trade_limits().to_dict(), **limits})
    return TradingEngine(
        strategy=_Targets(targets, timedelta(days=1)),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(
                fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0, stop_fill_model=model
            )
        ),
        config=EngineConfig(
            initial_capital=Decimal("100000"),
            primary_frequency="1d",
            frequencies=["1d"],
            limits=config_limits,
            stop_fill_model=model,
        ),
    )


def _day(n: int) -> datetime:
    return _START + timedelta(days=n)


def _run(engine: TradingEngine, bars: list[Bar]) -> list[tuple[Decimal, Decimal, str]]:
    for bar in bars:
        engine.process_step([bar])
    return [(t.quantity, t.price, t.reason or "") for t in engine.trades]


def test_a_trade_past_its_limit_is_closed_at_that_bars_close() -> None:
    engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
    trades = _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100), _bar(_day(2), 88, low=85)])
    assert trades[-1] == (Decimal("-100"), Decimal("88"), TRADE_LOSS_REASON)


def test_a_jump_past_the_limit_closes_at_the_price_there_is() -> None:
    engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
    trades = _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100), _bar(_day(2), 40)])
    assert trades[-1] == (Decimal("-100"), Decimal("40"), TRADE_LOSS_REASON)


def test_a_loss_inside_the_limit_closes_nothing() -> None:
    engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
    trades = _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100), _bar(_day(2), 95, low=91)])
    assert [t[0] for t in trades] == [Decimal("100")]


def test_a_short_is_closed_when_the_price_rises_past_its_limit() -> None:
    engine = _engine({_day(0): "-100"}, max_trade_loss_pct="0.1")
    trades = _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100), _bar(_day(2), 115)])
    assert trades[-1] == (Decimal("100"), Decimal("115"), TRADE_LOSS_REASON)


def test_the_overall_limit_closes_everything_and_takes_no_new_trade() -> None:
    engine = _engine({_day(0): "500", _day(3): "500"}, max_overall_loss_pct="0.1")
    # Equity 87,500 after the fall: 12.5% below the start money.
    bars = [_bar(_day(0), 100), _bar(_day(1), 100), _bar(_day(2), 75)]
    bars += [_bar(_day(n), 100) for n in (3, 4, 5)]
    trades = _run(engine, bars)
    assert [t[0] for t in trades] == [Decimal("500"), Decimal("-500")]
    assert engine.loss_stop is LossStop.OVERALL


def test_the_account_is_judged_at_the_close_of_the_bar_that_filled_it() -> None:
    engine = _engine({_day(0): "500"}, max_overall_loss_pct="0.1")
    # Filled at 100 on a bar that closes at 70: already 15% down on the start money.
    fill_bar = Bar(_BTC, _day(1), Frequency.D_1, 100.0, 100.0, 70.0, 70.0, 1_000_000.0, 1, True)
    trades = _run(engine, [_bar(_day(0), 100), fill_bar])
    assert [t[0] for t in trades] == [Decimal("500"), Decimal("-500")]


def test_the_overall_stop_survives_a_restart() -> None:
    engine = _engine({_day(0): "500"}, max_overall_loss_pct="0.1")
    _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100), _bar(_day(2), 75)])
    restarted = _engine({_day(3): "500"}, max_overall_loss_pct="0.1")
    store = MagicMock()
    store.recover_loss_guard_state.return_value = engine.loss_guard_state()
    restarted.recover_loss_guard(store)
    assert _run(restarted, [_bar(_day(3), 100), _bar(_day(4), 100)]) == []


def test_the_daily_stop_lasts_until_the_next_utc_day() -> None:
    # Day 2 loses 6% of that day's starting equity; day 3 trades again.
    engine = _engine({_day(0): "500", _day(3): "100"}, max_daily_loss_pct="0.05")
    _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100), _bar(_day(2), 88)])
    assert engine.loss_stop is LossStop.DAILY
    trades = _run(engine, [_bar(_day(3), 88), _bar(_day(4), 88)])
    assert [t[0] for t in trades] == [Decimal("500"), Decimal("-500"), Decimal("100")]


def test_a_held_position_without_a_price_is_reported_as_not_checked() -> None:
    engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
    _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100)])
    engine.process_step([_bar(_day(2), 100, instrument=_ETH)])
    assert engine.loss_unchecked_instruments == {_BTC}
    engine.process_step([_bar(_day(3), 100)])
    assert engine.loss_unchecked_instruments == set()


def test_account_limits_refuse_a_book_in_two_currencies() -> None:
    engine = _engine({}, max_overall_loss_pct="0.1")
    with pytest.raises(ValueError, match="different currencies"):
        engine.process_step(
            [_bar(_day(0), 100), _bar(_day(0), 10, instrument="ashare_equity:600000.SH")]
        )


def test_account_limits_allow_tushare_and_ashare_cny_book() -> None:
    """tushare_ashare and ashare_equity .SH/.SZ both settle in CNY."""
    engine = _engine({}, max_overall_loss_pct="0.1")
    engine.process_step(
        [
            _bar(_day(0), 100, instrument="tushare_ashare:600519.SH"),
            _bar(_day(0), 50, instrument="ashare_equity:600519.SH"),
        ]
    )
    assert engine.loss_stop is None


@pytest.mark.parametrize(
    ("first_instrument", "second_instrument"),
    [
        ("tushare_ashare:600519.SH", "us_equity:AAPL"),
        ("hk_equity:0700.HK", "us_equity:AAPL"),
        ("twelve_data_equity:7203.T", "us_equity:AAPL"),
        ("binance_spot:BTCEUR", "binance_spot:BTCUSDT"),
        ("coinbase_spot:ETH-BTC", "coinbase_spot:BTC-USD"),
    ],
)
def test_account_limits_refuse_mixed_settlement_currencies(
    first_instrument: str, second_instrument: str
) -> None:
    """_update_account_loss delegates to require_one_currency for every currency."""
    engine = _engine({}, max_daily_loss_pct="0.1")
    with pytest.raises(ValueError, match="different currencies"):
        engine.process_step(
            [
                _bar(_day(0), 100, instrument=first_instrument),
                _bar(_day(0), 100, instrument=second_instrument),
            ]
        )


def test_backtest_and_paper_exit_alike_on_the_same_bars() -> None:
    bars = [_bar(_day(0), 100), _bar(_day(1), 100), _bar(_day(2), 88, low=85), _bar(_day(3), 80)]
    runs = [
        _run(_engine({_day(0): "100"}, model, max_trade_loss_pct="0.1"), bars)
        for model in (StopFillModel.LEGACY_STOP_LIMIT, StopFillModel.MARKET_WORST_OF_BAR)
    ]
    assert runs[0] == runs[1] and len(runs[0]) == 2


@pytest.mark.parametrize("value", ["0", "1.5", "-0.1", "NaN"])
def test_a_limit_that_could_not_act_is_refused(value: str) -> None:
    with pytest.raises(ValueError):
        _engine({}, max_trade_loss_pct=value)


def test_the_saved_state_round_trips_through_the_state_file(tmp_path: Path) -> None:
    manager = StateManager(tmp_path)
    assert manager.recover_loss_guard_state() is None
    engine = _engine({_day(0): "500"}, max_overall_loss_pct="0.1")
    _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100), _bar(_day(2), 75)])
    manager.save_loss_guard_state(engine.loss_guard_state())
    restarted = _engine({}, max_overall_loss_pct="0.1")
    restarted.recover_loss_guard(manager)
    assert restarted.loss_stop is LossStop.OVERALL
    manager.close()


def test_loss_limit_sentences_promise_no_protection() -> None:
    """Compliance: these words never appear beside a loss limit."""
    sentences = " ".join(
        value
        for name, value in vars(loss_limit_words).items()
        if name.isupper() and isinstance(value, str)
    ).lower()
    assert sentences
    for word in ("guaranteed", "protected", "maximum loss", "safe", "recommended"):
        assert word not in sentences


def test_each_close_records_what_was_sent_and_filled() -> None:
    engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
    _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100), _bar(_day(2), 88, low=85)])
    (close,) = engine.loss_closes
    assert (close["limit"], close["instrument_id"], close["side"]) == (
        TRADE_LOSS_REASON,
        _BTC,
        "sell",
    )
    assert Decimal(close["sent"]) == Decimal(close["filled"]) == 100


def test_a_close_that_keeps_failing_is_recorded_once_until_something_fills() -> None:
    engine = _engine({}, max_trade_loss_pct="0.1")
    for day, filled in enumerate(("0", "0", "40", "0")):
        engine._note_loss_close(
            _BTC, TRADE_LOSS_REASON, Decimal("-100"), Decimal(filled), _day(day)
        )
    assert [close["filled"] for close in engine.loss_closes] == ["0", "40", "0"]


def test_a_daily_close_that_did_not_fill_is_still_owed_the_next_day() -> None:
    engine = _engine({_day(0): "500"}, max_daily_loss_pct="0.05")
    refused = replace(_bar(_day(2), 88), volume=0.0)
    other = _bar(_day(3), 50, instrument=_ETH)
    trades = _run(
        engine,
        [_bar(_day(0), 100), _bar(_day(1), 100), refused, other, _bar(_day(4), 88)],
    )

    assert [quantity for quantity, _price, _reason in trades] == [Decimal("500"), Decimal("-500")]


def test_a_venue_fill_is_not_judged_on_the_bar_that_ended_before_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.05")
    monkeypatch.setattr(engine._adapter, "fills_after_bar", True)

    _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100, low=90)])
    assert [t.quantity for t in engine.trades] == [Decimal("100")]

    _run(engine, [_bar(_day(2), 100, low=90)])
    assert [t.quantity for t in engine.trades] == [Decimal("100"), Decimal("-100")]


def test_a_run_the_server_saw_keeping_limits_does_not_start_without_their_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A takeover in another container finds neither the state nor its marker."""
    monkeypatch.setenv(LOSS_GUARD_RAN_ENV, "1")
    manager = StateManager(storage_path=tmp_path)

    with pytest.raises(StateCorruptionError):
        _engine({}, max_overall_loss_pct="0.1").recover_loss_guard(manager)
    manager.close()


def test_a_new_run_does_not_inherit_the_stop_of_an_old_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = StateManager(storage_path=tmp_path)
    manager.save_loss_guard_state(LossGuardState(overall_stopped=True, run="old").to_dict())

    monkeypatch.setenv("RIVUS_ENGINE_ID", "new")
    fresh = _engine({}, max_overall_loss_pct="0.1")
    fresh.recover_loss_guard(manager)
    assert fresh.loss_stop is None
    manager.close()


def test_a_saved_daily_stop_ends_with_its_day_even_without_a_limit() -> None:
    store = MagicMock()
    store.recover_loss_guard_state.return_value = LossGuardState(
        day=_START.date(), daily_stopped=True
    ).to_dict()
    engine = _engine({_day(1): "100"})
    engine.recover_loss_guard(store)

    trades = _run(engine, [_bar(_day(1), 100), _bar(_day(2), 100)])

    assert [quantity for quantity, _price, _reason in trades] == [Decimal("100")]


@pytest.mark.parametrize("prefix", ["loss-limit:", "protective-exit-"])
def test_no_two_processes_send_a_rederived_close_under_one_venue_id(prefix: str) -> None:
    """A second process is a restart, or a second bot on the same account."""
    code = (
        "from types import SimpleNamespace as S\n"
        "from unittest.mock import MagicMock\n"
        "from rivus.adapters.local.bootstrap import compose_local\n"
        "from rivus.core.trading.engine.execution.live_adapter import "
        "LiveAdapter, LiveAdapterPacing\n"
        "compose_local()\n"
        "a = LiveAdapter(execution_engine=MagicMock(), order_admission=S(admit=None), "
        "pacing=LiveAdapterPacing(lambda _: None, lambda: 0.0, 1.0))\n"
        f"print(a._client_order_id('{prefix}okx:BTC-USDT'))\n"
    )
    ids = {
        subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        ).stdout
        for _ in range(2)
    }

    assert len(ids) == 2


def test_a_loss_close_the_book_already_holds_is_free_to_be_sent_again() -> None:
    adapter = LiveAdapter(
        execution_engine=MagicMock(),
        order_admission=MagicMock(),
        pacing=LiveAdapterPacing(lambda _: None, lambda: 0.0, 1.0),
    )
    engine_id = f"loss-limit:{_BTC}"
    ended = MagicMock()
    adapter._resting_venue_orders[engine_id] = ended

    adapter._hold_in_book(engine_id, ended)

    assert engine_id not in adapter._resting_venue_orders


def test_a_close_ends_with_its_position_and_spares_the_next_one() -> None:
    """A resting order whose cancel is held fills after the close: that is a new position."""
    engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
    _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100), _bar(_day(2), 88, low=85)])

    assert engine.loss_guard_state()["closing"] == {}


def test_a_later_close_that_fails_is_told_again() -> None:
    engine = _engine({}, max_trade_loss_pct="0.1")

    def fails(reason: str, day: int) -> None:
        engine._note_loss_close(_BTC, reason, Decimal("-100"), Decimal(0), _day(day))

    fails(TRADE_LOSS_REASON, 0)
    fails(TRADE_LOSS_REASON, 1)
    fails("Overall loss limit", 2)
    # The position is gone by the next step: a failure after that is a new one.
    _run(engine, [_bar(_day(3), 100)])
    fails("Overall loss limit", 4)

    assert [close["limit"] for close in engine.loss_closes] == [
        TRADE_LOSS_REASON,
        "Overall loss limit",
        "Overall loss limit",
    ]


def test_restarted_live_bot_without_loss_record_opens_no_new_positions_but_allows_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Condition D: missing live loss-limit record enters close-only mode."""
    monkeypatch.setenv("RIVUS_ENGINE_ID", "live-run-1")
    monkeypatch.setenv(LOSS_GUARD_LIVE_CLOSE_ONLY_ENV, "1")
    store = StateManager(tmp_path / "empty-container")

    engine = _engine(
        {_day(0): "100", _day(2): "150", _day(3): "-100", _day(4): "100"},
        max_trade_loss_pct="0.1",
    )
    # Open the position first, then simulate restart on a fresh container with no loss record.
    _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100)])
    assert [t.quantity for t in engine.trades] == [Decimal("100")]

    engine.recover_loss_guard(store)
    assert engine.loss_limits_record_lost is True

    # Day 2 target 150 (add +50) is blocked even at 85 (past the lost 10% limit);
    # Day 3 target -100 (flip) is capped to -100 (closing the +100 long to flat);
    # Day 4 target 100 (new open from flat) is blocked.
    trades = _run(
        engine,
        [
            _bar(_day(2), 85, low=80),
            _bar(_day(3), 85),
            _bar(_day(4), 85),
            _bar(_day(5), 85),
        ],
    )

    assert engine.loss_closes == []
    pos = engine._tracker.portfolio.get_position(_BTC)
    assert pos is None or pos.is_flat
    assert [t[0] for t in trades] == [Decimal("100"), Decimal("-100")]
    assert "The bot opens no new positions." in loss_limit_words.LOSS_LIMIT_LIVE_RESTARTED
    assert (
        "Stopping the bot does not close its positions."
        in loss_limit_words.LOSS_LIMIT_LIVE_RESTARTED
    )
    assert (
        'To trade again without loss limits, stop this bot and start it again with "No limit".'
        in loss_limit_words.LOSS_LIMIT_LIVE_RESTARTED
    )
    assert "until you confirm" not in loss_limit_words.LOSS_LIMIT_LIVE_RESTARTED
    assert "confirm that it may go on" not in loss_limit_words.LOSS_LIMIT_LIVE_RESTARTED
    store.close()


def _enter_close_only(
    engine: TradingEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> StateManager:
    monkeypatch.setenv("RIVUS_ENGINE_ID", "live-run-close-only")
    monkeypatch.setenv(LOSS_GUARD_LIVE_CLOSE_ONLY_ENV, "1")
    store = StateManager(tmp_path / "empty-close-only")
    engine.recover_loss_guard(store)
    assert engine.loss_limits_record_lost is True
    return store


def test_close_only_cancels_resting_entry_before_it_can_fill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pre-existing resting entry order cannot open a position after entering close-only."""
    engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
    _run(engine, [_bar(_day(0), 100)])
    assert len(engine._exchange.open_orders()) == 1

    store = _enter_close_only(engine, tmp_path, monkeypatch)
    trades = _run(engine, [_bar(_day(1), 100)])

    assert trades == []
    assert engine._exchange.open_orders() == ()
    pos = engine._tracker.portfolio.get_position(_BTC)
    assert pos is None or pos.is_flat
    store.close()


def test_close_only_cancels_resting_add_and_flip_but_preserves_valid_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In close-only mode, resting adds and flips are cancelled while reducing closes survive."""
    engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
    _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100)])
    assert [t.quantity for t in engine.trades] == [Decimal("100")]

    bar_end = _day(2)
    sig = Signal(
        signal_id="s-rest",
        strategy_id="t",
        instrument_id=_BTC,
        timestamp=bar_end,
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("0"),
        confidence=1.0,
    )
    # Resting add (+50), resting flip (-150), valid reducing close (-60), and excess second
    # reducing close (-60) whose cumulative size would flip the +100 long to -20.
    for order_id, qty, order_type, limit_price in (
        ("add-limit", Decimal("50"), SignalOrderType.LIMIT, Decimal("100")),
        ("flip-limit", Decimal("-150"), SignalOrderType.LIMIT, Decimal("100")),
        ("close-1", Decimal("-60"), SignalOrderType.LIMIT, Decimal("100")),
        ("close-excess", Decimal("-60"), SignalOrderType.LIMIT, Decimal("100")),
    ):
        engine._exchange.submit(
            SubmitOrder(
                order_id=order_id,
                signal=sig,
                instrument_id=_BTC,
                quantity=qty,
                order_type=order_type,
                stop_price=None,
                limit_price=limit_price,
                created_bar_end=bar_end,
                ttl_bars=5,
            )
        )
    engine._exchange.submit(
        SubmitOrder(
            order_id="stop-close",
            signal=sig,
            instrument_id=_BTC,
            quantity=Decimal("-100"),
            order_type=SignalOrderType.STOP,
            stop_price=Decimal("80"),
            limit_price=None,
            created_bar_end=bar_end,
            ttl_bars=None,
            reduce_only=True,
        )
    )

    store = _enter_close_only(engine, tmp_path, monkeypatch)
    trades = _run(engine, [_bar(_day(2), 100)])

    assert [t[0] for t in trades] == [Decimal("100"), Decimal("-60")]
    pos = engine._tracker.portfolio.get_position(_BTC)
    assert pos is not None and pos.quantity == Decimal("40")
    remaining_ids = {order.order_id for order in engine._exchange.open_orders()}
    assert remaining_ids == {"stop-close"}
    store.close()


def test_close_only_parks_resting_entry_when_cancel_is_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A HELD venue cancel parks the resting entry out of the fill queue without crashing."""
    engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
    _run(engine, [_bar(_day(0), 100)])
    (resting,) = engine._exchange.open_orders()

    def _hold_cancel(order_id: str) -> bool:
        raise OrderCancelHeldError(order_id, _BTC, Decimal("100"))

    monkeypatch.setattr(engine._adapter, "cancel_order", _hold_cancel)
    store = _enter_close_only(engine, tmp_path, monkeypatch)
    trades = _run(engine, [_bar(_day(1), 100)])

    assert trades == []
    assert engine._exchange.open_orders() == ()
    assert resting.order_id in engine._exchange.held_orders
    store.close()


@pytest.mark.parametrize(
    "case",
    [
        ("50", "100", Decimal("-50"), Decimal("-100"), Decimal("90"), Decimal("105"), 105.0, 85.0),
        ("-50", "-100", Decimal("50"), Decimal("100"), Decimal("110"), Decimal("95"), 115.0, 95.0),
    ],
    ids=["long_to_short", "short_to_long"],
)
def test_close_only_blocks_same_bar_flip_with_smaller_stop_and_non_closing_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[str, str, Decimal, Decimal, Decimal, Decimal, float, float],
) -> None:
    """A non-closing opposite limit queued when smaller cannot survive alongside a smaller stop."""
    first_target, second_target, stop_qty, flip_qty, stop_price, limit_price, high, low = case
    engine = _engine({_day(0): first_target, _day(1): second_target}, max_trade_loss_pct="0.1")
    # Bar 1 fills first_target (+50 or -50); queue a flip order (-100 or +100) while held is 50
    # so it is NOT recorded as closing, then grow held to 100 on bar 2 (price 100, limit out of
    # range so flip-100 stays resting).
    _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100)])
    sig = Signal(
        signal_id="s-flip",
        strategy_id="t",
        instrument_id=_BTC,
        timestamp=_day(2),
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("0"),
        confidence=1.0,
    )
    engine._exchange.submit(
        SubmitOrder(
            order_id="flip-100",
            signal=sig,
            instrument_id=_BTC,
            quantity=flip_qty,
            order_type=SignalOrderType.LIMIT,
            stop_price=None,
            limit_price=limit_price,
            created_bar_end=_day(2),
            ttl_bars=5,
        )
    )
    _run(engine, [_bar(_day(2), 100)])
    pos = engine._tracker.portfolio.get_position(_BTC)
    assert pos is not None and pos.quantity == Decimal(second_target)
    engine._exchange.submit(
        SubmitOrder(
            order_id="stop-50",
            signal=sig,
            instrument_id=_BTC,
            quantity=stop_qty,
            order_type=SignalOrderType.STOP,
            stop_price=stop_price,
            limit_price=None,
            created_bar_end=_day(3),
            ttl_bars=None,
            reduce_only=True,
        )
    )

    store = _enter_close_only(engine, tmp_path, monkeypatch)
    # Bar 3's OHLC crosses BOTH stop_price and limit_price on the same bar.
    trigger_bar = Bar(_BTC, _day(3), Frequency.D_1, 100.0, high, low, 100.0, 1_000_000.0, 1, True)
    _run(engine, [trigger_bar])

    pos = engine._tracker.portfolio.get_position(_BTC)
    assert pos is not None and pos.quantity == Decimal(first_target)
    assert engine._exchange.open_orders() == ()
    store.close()


def test_close_only_caps_legitimate_close_after_same_bar_partial_stop_fill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a reduce_only stop partially fills on the same bar, a surviving close caps to flat."""
    engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
    _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100)])
    sig = Signal(
        signal_id="s-close",
        strategy_id="t",
        instrument_id=_BTC,
        timestamp=_day(2),
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("0"),
        confidence=1.0,
    )
    engine._exchange.submit(
        SubmitOrder(
            order_id="stop-100",
            signal=sig,
            instrument_id=_BTC,
            quantity=Decimal("-100"),
            order_type=SignalOrderType.STOP,
            stop_price=Decimal("90"),
            limit_price=None,
            created_bar_end=_day(2),
            ttl_bars=None,
            reduce_only=True,
        )
    )
    engine._exchange.submit(
        SubmitOrder(
            order_id="close-100",
            signal=sig,
            instrument_id=_BTC,
            quantity=Decimal("-100"),
            order_type=SignalOrderType.LIMIT,
            stop_price=None,
            limit_price=Decimal("105"),
            created_bar_end=_day(2),
            ttl_bars=5,
        )
    )

    orig_stop = engine._adapter.try_fill_stop_order

    def _partial_stop(
        request: StopFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        result = orig_stop(request, bar, timestamp)
        if result.trade is not None:
            return replace(result, trade=replace(result.trade, quantity=Decimal("-60")))
        return result

    monkeypatch.setattr(engine._adapter, "try_fill_stop_order", _partial_stop)
    store = _enter_close_only(engine, tmp_path, monkeypatch)
    # Opens at 100 (limit 105 not marketable at open), hits stop 90 first (fills -60),
    # then reaches limit 105 which must cap from -100 to -40 (flat, never short).
    bar = Bar(_BTC, _day(2), Frequency.D_1, 100.0, 105.0, 85.0, 100.0, 1_000_000.0, 1, True)
    trades = _run(engine, [bar])

    assert [t[0] for t in trades] == [Decimal("100"), Decimal("-60"), Decimal("-40")]
    pos = engine._tracker.portfolio.get_position(_BTC)
    assert pos is None or pos.is_flat
    assert engine._exchange.open_orders() == ()
    store.close()


def test_close_only_cancels_forged_and_orphaned_sub_minimum_top_up_orders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Strategy-forged or post-restart orphaned SUB_MINIMUM_TOP_UP_REASON orders are cancelled."""
    engine = _engine({}, max_trade_loss_pct="0.1")
    forged_sig = Signal(
        signal_id="s-forged",
        strategy_id="t",
        instrument_id=_BTC,
        timestamp=_day(0),
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("100"),
        confidence=1.0,
        reason=SUB_MINIMUM_TOP_UP_REASON,
    )
    engine._exchange.submit(
        SubmitOrder(
            order_id="forged-topup",
            signal=forged_sig,
            instrument_id=_BTC,
            quantity=Decimal("100"),
            order_type=SignalOrderType.LIMIT,
            stop_price=None,
            limit_price=Decimal("100"),
            created_bar_end=_day(0),
            ttl_bars=5,
        )
    )
    store = _enter_close_only(engine, tmp_path, monkeypatch)
    assert _run(engine, [_bar(_day(1), 100)]) == []
    assert engine._exchange.open_orders() == ()
    pos = engine._tracker.portfolio.get_position(_BTC)
    assert pos is None or pos.is_flat

    # Orphaned engine-owned top-up from before restart: checkpoint does not restore engine_owned,
    # so even with an open position it is cancelled on restart into close-only.
    prior = _engine({_day(0): "10"}, max_trade_loss_pct="0.1")
    _run(prior, [_bar(_day(0), 100), _bar(_day(1), 100)])
    prior._exchange.submit(
        SubmitOrder(
            order_id="orphaned-topup",
            signal=forged_sig,
            instrument_id=_BTC,
            quantity=Decimal("20"),
            order_type=SignalOrderType.MARKET,
            stop_price=None,
            limit_price=None,
            created_bar_end=_day(1),
            ttl_bars=5,
        ),
        engine_owned=True,
    )
    checkpoint = prior._exchange.checkpoint()

    restarted = _engine({}, max_trade_loss_pct="0.1")
    restarted._tracker.seed_position(_BTC, Decimal("10"), Decimal("100"), Decimal("100"))
    restarted._exchange.restore(checkpoint)
    restarted_store = _enter_close_only(restarted, tmp_path / "r2", monkeypatch)
    assert _run(restarted, [_bar(_day(2), 100)]) == []
    assert restarted._exchange.open_orders() == ()
    pos_r = restarted._tracker.portfolio.get_position(_BTC)
    assert pos_r is not None and pos_r.quantity == Decimal("10")
    restarted_store.close()
    store.close()


def test_close_only_cancels_stale_opposite_entry_without_starving_legitimate_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An older out-of-the-money opposite entry must not consume close budget and cancel a close."""
    engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
    stale_sig = Signal(
        signal_id="s-stale",
        strategy_id="t",
        instrument_id=_BTC,
        timestamp=_day(0),
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("-100"),
        confidence=1.0,
    )
    # Queued while flat -> NOT a closing order.
    engine._exchange.submit(
        SubmitOrder(
            order_id="stale-short-entry-500",
            signal=stale_sig,
            instrument_id=_BTC,
            quantity=Decimal("-100"),
            order_type=SignalOrderType.LIMIT,
            stop_price=None,
            limit_price=Decimal("500"),
            created_bar_end=_day(0),
            ttl_bars=10,
        )
    )
    # Open +100 long on bar 1.
    _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100)])
    assert [t.quantity for t in engine.trades] == [Decimal("100")]

    # Queued while holding +100 -> recorded as a legitimate closing order.
    close_sig = Signal(
        signal_id="s-legit-close",
        strategy_id="t",
        instrument_id=_BTC,
        timestamp=_day(1),
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("0"),
        confidence=1.0,
    )
    engine._exchange.submit(
        SubmitOrder(
            order_id="legit-close-100",
            signal=close_sig,
            instrument_id=_BTC,
            quantity=Decimal("-100"),
            order_type=SignalOrderType.LIMIT,
            stop_price=None,
            limit_price=Decimal("100"),
            created_bar_end=_day(1),
            ttl_bars=5,
        )
    )

    store = _enter_close_only(engine, tmp_path, monkeypatch)
    trades = _run(engine, [_bar(_day(2), 100)])

    assert [t[0] for t in trades] == [Decimal("100"), Decimal("-100")]
    pos = engine._tracker.portfolio.get_position(_BTC)
    assert pos is None or pos.is_flat
    assert engine._exchange.open_orders() == ()
    store.close()


def test_loss_limit_close_cannot_oversell_after_same_bar_partial_stop_fill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a same-bar partial stop reduces +100 to +40, a loss close sells only -40."""
    engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
    _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100)])
    sig = Signal(
        signal_id="s-stop-part",
        strategy_id="t",
        instrument_id=_BTC,
        timestamp=_day(2),
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("0"),
        confidence=1.0,
    )
    engine._exchange.submit(
        SubmitOrder(
            order_id="stop-part",
            signal=sig,
            instrument_id=_BTC,
            quantity=Decimal("-100"),
            order_type=SignalOrderType.STOP,
            stop_price=Decimal("92"),
            limit_price=None,
            created_bar_end=_day(2),
            ttl_bars=None,
            reduce_only=True,
        )
    )
    orig_stop = engine._adapter.try_fill_stop_order

    def _partial_stop(
        request: StopFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        result = orig_stop(request, bar, timestamp)
        if result.trade is not None:
            return replace(
                result,
                trade=replace(result.trade, quantity=Decimal("-60")),
                partial=True,
                remaining_quantity=Decimal("-40"),
            )
        return result

    monkeypatch.setattr(engine._adapter, "try_fill_stop_order", _partial_stop)
    bar = Bar(_BTC, _day(2), Frequency.D_1, 95.0, 95.0, 85.0, 85.0, 1_000_000.0, 1, True)
    trades = _run(engine, [bar])

    assert [t[0] for t in trades] == [Decimal("100"), Decimal("-60"), Decimal("-40")]
    assert trades[-1][2] == TRADE_LOSS_REASON
    pos = engine._tracker.portfolio.get_position(_BTC)
    assert pos is None or pos.is_flat
    assert engine.loss_guard_state()["closing"] == {}


def test_loss_limit_close_respects_a_share_t1_and_finishes_next_session() -> None:
    """An A-share loss close sells only settled shares today and finishes unsettled shares T+1."""
    share = "ashare_equity:600000.SH"
    monday = datetime(2026, 12, 7, tzinfo=timezone.utc)
    tuesday = monday + timedelta(days=1)
    wednesday = monday + timedelta(days=2)
    thursday = monday + timedelta(days=3)

    class _AShareTargets(StrategyBase):
        def generate_signals(self, context: MarketContext) -> list[Signal]:
            opened = context.timestamp - timedelta(days=1)
            target = {monday: Decimal("200"), tuesday: Decimal("300")}.get(opened)
            if target is None:
                return []
            return [
                Signal(
                    signal_id=f"cn-{opened.isoformat()}",
                    strategy_id="t",
                    instrument_id=share,
                    timestamp=context.timestamp,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=target,
                    confidence=1.0,
                )
            ]

    limits = pre_trade_limits_from_dict(
        {**default_pre_trade_limits().to_dict(), "max_trade_loss_pct": "0.05"}
    )
    engine = TradingEngine(
        strategy=_AShareTargets(),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("100000"),
            primary_frequency="1d",
            frequencies=["1d"],
            limits=limits,
            market_rule_policy="a_share",
        ),
    )
    # Monday queues buy 200; Tuesday fills 200 at 10.0 and queues +100;
    # Wednesday fills +100 at 10.0 (unsettled today) and drops to 9.2 (>5% loss):
    # only the 200 settled shares may close on Wednesday; the remaining 100 close Thursday.
    bars = [
        _bar(monday, 10.0, instrument=share),
        _bar(tuesday, 10.0, instrument=share),
        Bar(share, wednesday, Frequency.D_1, 10.0, 10.0, 9.2, 9.2, 1_000_000.0, 1, True),
        _bar(thursday, 9.8, instrument=share),
    ]
    trades = _run(engine, bars)

    assert [t[0] for t in trades] == [
        Decimal("200"),
        Decimal("100"),
        Decimal("-200"),
        Decimal("-100"),
    ]
    pos = engine._tracker.portfolio.get_position(share)
    assert pos is None or pos.is_flat
    assert engine.loss_guard_state()["closing"] == {}


def test_close_only_reversal_limit_caps_target_and_cannot_flip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In close-only mode, a reversal LIMIT signal caps its target to 0 and never flips short."""

    class _ReversalLimit(StrategyBase):
        def generate_signals(self, context: MarketContext) -> list[Signal]:
            opened = context.timestamp - timedelta(days=1)
            if opened == _day(0):
                return [
                    Signal(
                        signal_id="open-100",
                        strategy_id="t",
                        instrument_id=_BTC,
                        timestamp=context.timestamp,
                        signal_type=SignalType.TARGET_QUANTITY,
                        value=Decimal("100"),
                        confidence=1.0,
                    )
                ]
            if opened == _day(2):
                return [
                    Signal(
                        signal_id="flip-limit",
                        strategy_id="t",
                        instrument_id=_BTC,
                        timestamp=context.timestamp,
                        signal_type=SignalType.TARGET_QUANTITY,
                        value=Decimal("-50"),
                        order_type=SignalOrderType.LIMIT,
                        limit_price=Decimal("100"),
                        confidence=1.0,
                    )
                ]
            return []

    limits = pre_trade_limits_from_dict(
        {**default_pre_trade_limits().to_dict(), "max_trade_loss_pct": "0.1"}
    )
    engine = TradingEngine(
        strategy=_ReversalLimit(),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("100000"),
            primary_frequency="1d",
            frequencies=["1d"],
            limits=limits,
        ),
    )
    _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100)])
    store = _enter_close_only(engine, tmp_path, monkeypatch)
    _run(engine, [_bar(_day(2), 100)])
    (queued,) = engine._exchange.open_orders()
    assert queued.quantity == Decimal("-100")
    assert queued.target == Decimal("0")

    trades = _run(engine, [_bar(_day(3), 100)])
    assert [t[0] for t in trades] == [Decimal("100"), Decimal("-100")]
    pos = engine._tracker.portfolio.get_position(_BTC)
    assert pos is None or pos.is_flat
    store.close()


def test_loss_limit_close_fires_after_crash_between_pending_orders_and_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fill held in pending_orders.json across a kill recovers and still triggers a loss close."""

    class _Killed(BaseException):
        pass

    limits = pre_trade_limits_from_dict(
        {**default_pre_trade_limits().to_dict(), "max_trade_loss_pct": "0.1"}
    )
    config = EngineConfig(
        initial_capital=Decimal("100000"),
        primary_frequency="1d",
        frequencies=["1d"],
        limits=limits,
    )

    def _build(state: StateManager, targets: dict[datetime, str]) -> TradingEngine:
        return TradingEngine(
            strategy=_Targets(targets, timedelta(days=1)),
            execution_adapter=SimulatedAdapter(
                SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
            ),
            config=config,
            attachments=EngineAttachments(state_persistence=state),
        )

    with StateManager(tmp_path) as state:
        engine = _build(state, {_day(0): "100"})
        engine.recover_loss_guard(state)
        engine.process_step([_bar(_day(0), 100)])

        def _crash_on_wal(_trade: object) -> None:
            raise _Killed

        monkeypatch.setattr(state, "save_trade", _crash_on_wal)
        with pytest.raises(_Killed):
            engine.process_step([_bar(_day(1), 100)])

    with StateManager(tmp_path) as state:
        queue = state.recover_pending_orders()
        assert queue is not None
        restarted = _build(state, {})
        restarted._exchange.restore(queue)
        restarted.recover_loss_guard(state)
        _snapshot, trades = state.recover()
        assert len(trades) == 1 and trades[0].quantity == Decimal("100")
        for trade in trades:
            restarted._tracker.apply_trade(trade)

        restarted.process_step([_bar(_day(2), 85, low=80)])
        assert [t.quantity for t in restarted.trades] == [Decimal("-100")]
        assert restarted.trades[0].reason == TRADE_LOSS_REASON
        pos = restarted._tracker.portfolio.get_position(_BTC)
        assert pos is None or pos.is_flat


def test_uncertified_timer_copied_file_cannot_bypass_live_close_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timer-copied on-disk loss record without server_synced=True cannot defeat close_only."""
    monkeypatch.setenv("RIVUS_ENGINE_ID", "live-run-timer")
    monkeypatch.setenv(LOSS_GUARD_LIVE_CLOSE_ONLY_ENV, "1")
    with StateManager(tmp_path / "timer-disk") as store:
        store.save_loss_guard_state(
            LossGuardState(run="live-run-timer", close_only=False, server_synced=False).to_dict()
        )
        engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
        engine.recover_loss_guard(store)
        assert engine.loss_limits_record_lost is True
        assert _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100)]) == []


@pytest.mark.parametrize(
    ("stop_flag", "expected_stop", "owed_reason"),
    [
        ("overall_stopped", LossStop.OVERALL, "Overall loss limit"),
        ("daily_stopped", LossStop.DAILY, "Daily loss stop"),
    ],
)
def test_live_close_only_preserves_prior_stop_and_executes_owed_closing_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop_flag: str,
    expected_stop: LossStop,
    owed_reason: str,
) -> None:
    """Entering live close_only on uncertified same-run state must keep stops and owed exits."""
    monkeypatch.setenv("RIVUS_ENGINE_ID", "live-run-owed")
    monkeypatch.setenv(LOSS_GUARD_LIVE_CLOSE_ONLY_ENV, "1")
    with StateManager(tmp_path / f"owed-{stop_flag}") as store:
        engine = _engine(
            {_day(0): "100", _day(3): "100"},
            max_overall_loss_pct="0.1",
            max_daily_loss_pct="0.05",
        )
        _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100)])
        assert [t.quantity for t in engine.trades] == [Decimal("100")]

        prior_state = LossGuardState(
            day=_day(1).date(),
            run="live-run-owed",
            overall_stopped=(stop_flag == "overall_stopped"),
            daily_stopped=(stop_flag == "daily_stopped"),
            closing={_BTC: owed_reason},
            close_only=False,
            server_synced=False,
        )
        store.save_loss_guard_state(prior_state.to_dict())

        engine.recover_loss_guard(store)
        assert engine.loss_limits_record_lost is True
        assert engine.loss_stop is expected_stop
        assert engine.loss_guard_state()["closing"] == {_BTC: owed_reason}

        # Even at a recovered price of 100 where no fresh threshold triggers, the owed forced
        # exit executes immediately and later bars still open no new position.
        trades = _run(engine, [_bar(_day(2), 100), _bar(_day(3), 100), _bar(_day(4), 100)])
        assert trades[-1] == (Decimal("-100"), Decimal("100"), owed_reason)
        assert [t[0] for t in trades] == [Decimal("100"), Decimal("-100")]
        pos = engine._tracker.portfolio.get_position(_BTC)
        assert pos is None or pos.is_flat
        assert engine.loss_guard_state()["closing"] == {}


def test_recover_loss_guard_requires_sync_and_fails_startup_on_initial_sync_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When server sync is required, missing sync or failed initial sync refuses startup."""
    monkeypatch.setenv("RIVUS_ENGINE_ID", "live-synced-1")
    monkeypatch.setenv(LOSS_GUARD_SYNC_REQUIRED_ENV, "1")

    with StateManager(tmp_path / "no-sync") as store:
        engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
        with pytest.raises(LossGuardSyncUnavailableError):
            engine.recover_loss_guard(store)

    failing_sync = MagicMock()
    failing_sync.persist.side_effect = LossGuardSyncUnavailableError("server down")
    with StateManager(tmp_path / "fail-init") as store:
        engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
        with pytest.raises(LossGuardSyncUnavailableError, match="server down"):
            engine.recover_loss_guard(store, sync=failing_sync)
        assert store.recover_loss_guard_state() is None

    # Uncertified local file on restart is refused when server sync is required.
    ok_sync = MagicMock()
    with StateManager(tmp_path / "uncertified") as store:
        store.save_loss_guard_state(
            LossGuardState(run="live-synced-1", server_synced=False).to_dict()
        )
        engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
        with pytest.raises(StateCorruptionError, match="was not saved to the server"):
            engine.recover_loss_guard(store, sync=ok_sync)

    # Certified initial start persists server_synced=True and restarts cleanly.
    with StateManager(tmp_path / "certified") as store:
        engine = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
        engine.recover_loss_guard(store, sync=ok_sync)
        assert engine.loss_guard_state()["server_synced"] is True
        ok_sync.persist.assert_called_once()
        restarted = _engine({_day(0): "100"}, max_trade_loss_pct="0.1")
        restarted.recover_loss_guard(store, sync=ok_sync)
        assert restarted.loss_guard_state()["server_synced"] is True


def test_loss_guard_sync_failure_on_step_does_not_block_loss_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If server sync fails when a limit triggers, the reduce-only loss close still executes."""
    monkeypatch.setenv("RIVUS_ENGINE_ID", "live-outage-close")
    sync = MagicMock()
    with StateManager(tmp_path / "outage") as store:
        limits = pre_trade_limits_from_dict(
            {**default_pre_trade_limits().to_dict(), "max_trade_loss_pct": "0.1"}
        )
        engine = TradingEngine(
            strategy=_Targets({_day(0): "100"}, timedelta(days=1)),
            execution_adapter=SimulatedAdapter(
                SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
            ),
            config=EngineConfig(
                initial_capital=Decimal("100000"),
                primary_frequency="1d",
                frequencies=["1d"],
                limits=limits,
            ),
            attachments=EngineAttachments(state_persistence=store),
        )
        engine.recover_loss_guard(store, sync=sync)
        _run(engine, [_bar(_day(0), 100), _bar(_day(1), 100)])

        sync.persist.side_effect = LossGuardSyncUnavailableError("store down")
        trades = _run(engine, [_bar(_day(2), 85, low=80)])
        assert trades[-1] == (Decimal("-100"), Decimal("85"), TRADE_LOSS_REASON)
        assert engine.loss_guard_state()["server_synced"] is False

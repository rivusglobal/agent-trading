"""An intent above 100% of equity is one refused order on paper/live, not a dead engine."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from rivus.core.contracts.errors import CandidateContractViolationError
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.strategies.pipeline.order_type import OrderType
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.trading_engine import EngineAttachments, TradingEngine
from rivus.core.trading.live.order_rejection_log import OrderRejectionLog

HELD = "okx_perp:BTC-USDT-SWAP"
OTHER = "okx_perp:ETH-USDT-SWAP"
START = datetime(2026, 1, 2, tzinfo=timezone.utc)
# The weights production stopped on (2026-12-22, 2026-12-11, 2026-11-29).
OVERSIZED = ["1.001493217344258150622452353", "1.2499", "1.9726"]


def _buy(instrument_id: str, weight: str) -> TradingIntent:
    return TradingIntent(instrument_id, Side.LONG, Decimal(weight), reason="entry")


class _Scripted:
    def __init__(self, steps: list[list[TradingIntent]]) -> None:
        self._steps = iter(steps)

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        return next(self._steps)


def _engine(
    steps: list[list[TradingIntent]], rejections: OrderRejectionLog | None
) -> TradingEngine:
    return TradingEngine(
        strategy=_Scripted(steps),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("100"),
            primary_frequency="1m",
            frequencies=["1m"],
            fees_bps=0.0,
            slippage_bps=0.0,
            max_historical_bars=10,
            limit_order_ttl_bars=4,
        ),
        attachments=EngineAttachments(
            on_intent_rejected=(
                None
                if rejections is None
                else lambda instrument_id, reason: rejections.record(
                    instrument_id=instrument_id, reason=reason
                )
            )
        ),
    )


def _run(engine: TradingEngine, steps: range) -> None:
    for n in steps:
        engine.process_step(
            [
                Bar(
                    instrument_id=name,
                    timestamp=START + timedelta(minutes=n),
                    frequency=Frequency("1m"),
                    open=Decimal("10"),
                    high=Decimal("10"),
                    low=Decimal("10"),
                    close=Decimal("10"),
                    volume=Decimal("1000000"),
                )
                for name in (HELD, OTHER)
            ]
        )


def _step(engine: TradingEngine, n: int, price: str = "10") -> None:
    engine.process_step(
        [
            Bar(
                instrument_id=name,
                timestamp=START + timedelta(minutes=n),
                frequency=Frequency("1m"),
                open=Decimal(price),
                high=Decimal(price),
                low=Decimal(price),
                close=Decimal(price),
                volume=Decimal("1000000"),
            )
            for name in (HELD, OTHER)
        ]
    )


def _target(
    weight: str,
    order_type: OrderType = OrderType.MARKET,
    limit_price: Decimal | None = None,
    stop_price: Decimal | None = None,
) -> TradingIntent:
    value = Decimal(weight)
    side = Side.LONG if value > 0 else Side.SHORT if value < 0 else Side.FLAT
    return TradingIntent(HELD, side, value, "target", order_type, limit_price, stop_price)


def _held(engine: TradingEngine, instrument_id: str) -> Decimal:
    position = engine._tracker.portfolio.get_position(instrument_id)
    return Decimal("0") if position is None else position.quantity


@pytest.mark.parametrize("weight", OVERSIZED)
def test_oversized_order_is_refused_exits_run_and_the_engine_keeps_trading(weight: str) -> None:
    rejections = OrderRejectionLog()
    exit_held = TradingIntent(HELD, Side.FLAT, Decimal("0"), reason="stop_loss")
    engine = _engine(
        [
            [_buy(HELD, "0.5")],
            [],
            # The stop-loss arrives with an oversized order.
            [exit_held, _buy(OTHER, weight)],
            [],
            [_buy(OTHER, "0.2")],
            [],
        ],
        rejections,
    )

    _run(engine, range(4))

    assert _held(engine, HELD) == 0
    assert _held(engine, OTHER) == 0
    assert rejections.count == 1
    assert rejections.summary is not None
    assert rejections.latest_at is not None
    assert rejections.latest_at.tzinfo == timezone.utc
    assert rejections.summary.startswith(f"{OTHER}: order not placed")
    assert "above 100% of account equity" in rejections.summary
    assert "reductions still run" in rejections.summary  # not truncated by the log's length cap

    _run(engine, range(4, 6))

    assert _held(engine, OTHER) == Decimal("2")


@pytest.mark.parametrize("weight", OVERSIZED)
def test_without_a_rejection_sink_the_run_still_fails(weight: str) -> None:
    engine = _engine([[_buy(HELD, weight)]], None)

    with pytest.raises(CandidateContractViolationError, match="structural admission bound"):
        _run(engine, range(1))


@pytest.mark.parametrize("sign", [1, -1], ids=["long", "short"])
@pytest.mark.parametrize(
    ("target", "kept"),
    [
        ("0.2", "2"),  # partial reduce
        ("0", "0"),  # exit
        ("-0.5", "0"),  # reversal: only the closing part
        ("0.7", "5"),  # larger: refused
    ],
)
def test_beside_an_oversized_order_a_held_position_only_shrinks(
    sign: int, target: str, kept: str
) -> None:
    def signed(weight: str) -> str:
        return str(Decimal(weight) * sign)

    engine = _engine(
        [[_target(signed("0.5"))], [], [_target(signed(target)), _buy(OTHER, "1.2499")], [], []],
        OrderRejectionLog(),
    )

    for n in range(5):
        _step(engine, n)

    assert _held(engine, HELD) == Decimal(kept) * sign
    assert _held(engine, OTHER) == 0


@pytest.mark.parametrize("sign", [1, -1], ids=["long", "short"])
def test_beside_an_oversized_order_a_protective_stop_still_exits(sign: int) -> None:
    stop_price = "9" if sign > 0 else "11"
    stop = _target("0", order_type=OrderType.STOP, stop_price=Decimal(stop_price))
    # A stop down to a smaller non-zero weight: the quantity it sells is what matters.
    partial = _target(
        str(Decimal("0.2") * sign), order_type=OrderType.STOP, stop_price=stop.stop_price
    )
    for intent, remaining in ((stop, Decimal("0")), (partial, None)):
        engine = _engine(
            [[_target(str(Decimal("0.5") * sign))], [], [intent, _buy(OTHER, "1.2499")], []],
            OrderRejectionLog(),
        )

        for n in range(3):
            _step(engine, n)
        _step(engine, 3, stop_price)

        left = _held(engine, HELD) * sign
        assert left == remaining if remaining is not None else 0 < left < 5


@pytest.mark.parametrize(("cancel", "held"), [(True, "0"), (False, "4.5")])
def test_beside_an_oversized_order_a_cancel_still_cancels(cancel: bool, held: str) -> None:
    resting = _target("0.45", order_type=OrderType.LIMIT, limit_price=Decimal("9"))
    step = [_target("0", order_type=OrderType.CANCEL)] if cancel else []
    engine = _engine([[resting], [*step, _buy(OTHER, "1.2499")], []], OrderRejectionLog())

    _step(engine, 0)
    _step(engine, 1)
    _step(engine, 2, "9")

    assert _held(engine, HELD) == Decimal(held)


def test_beside_an_oversized_order_no_new_position_opens() -> None:
    engine = _engine([[_buy(HELD, "0.1"), _buy(OTHER, "1.2499")], []], OrderRejectionLog())

    _run(engine, range(2))

    assert _held(engine, HELD) == 0


def test_order_rejection_log_records_utc_timestamp_and_rejects_naive_time() -> None:
    log = OrderRejectionLog()
    assert log.summary is None
    assert log.latest_at is None

    t1 = datetime(2026, 12, 20, 14, 30, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 21, 9, 15, tzinfo=timezone.utc)
    log.record(instrument_id=HELD, reason="refused", at=t1)
    assert log.latest_at == t1

    log.record(instrument_id=HELD, reason="refused", at=t2)
    assert log.summary == f"{HELD}: refused"
    assert log.latest_at == t2

    with pytest.raises(ValueError, match="timezone-aware"):
        log.record(instrument_id=HELD, reason="refused", at=datetime(2026, 12, 21, 9, 15))

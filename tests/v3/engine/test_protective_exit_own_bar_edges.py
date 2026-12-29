"""A stop is armed and run only on the instrument's own in-session bar, wherever it sits in the
step."""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

import pytest

from rivus.core.contracts.protective_exit import ProtectiveExitParams
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.trading.engine.risk.types import ProtectiveExitNotSubmitted
from rivus.core.trading.engine.trading_engine import TradingEngine
from tests.v3.engine import test_protective_exit_needs_own_bar as helpers
from tests.v3.engine.test_protective_exit_needs_own_bar import (
    _BTC,
    _FRIDAY,
    _MONDAY,
    _SATURDAY,
    _STOP,
    _THURSDAY,
    _bar,
    _BuyThenTrail,
    _engine,
)

_TUESDAY = _MONDAY + timedelta(days=1)
# Sorts after the crypto id, so the step's representative bar is never the equity's.
_EQUITY = "us_equity:AAPL"


@pytest.fixture(autouse=True)
def _equity_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(helpers, "_AAPL", _EQUITY)


def _holding(strategy: _BuyThenTrail) -> TradingEngine:
    engine = _engine(strategy)
    engine.process_step([_bar(_EQUITY, _THURSDAY, 100.0), _bar(_BTC, _THURSDAY, 100.0)])
    engine.process_step([_bar(_EQUITY, _FRIDAY, 100.0), _bar(_BTC, _FRIDAY, 100.0)])
    assert len(engine.trades) == 1
    return engine


def _arm(engine: TradingEngine) -> None:
    engine._protective_exit.update_params(
        _EQUITY,
        ProtectiveExitParams(
            instrument_id=_EQUITY,
            trail_distance=Decimal("50"),
            arm_distance=Decimal("50"),
            hard_stop_distance=_STOP,
            min_hold_bars=0,
            min_hold_seconds=0,
        ),
    )


def _exits(engine: TradingEngine) -> int:
    return len(engine.trades) - 1


def test_params_and_stop_apply_when_the_equity_is_not_first_in_the_step() -> None:
    engine = _holding(_BuyThenTrail({_MONDAY}))
    engine.process_step([_bar(_BTC, _MONDAY, 100.0), _bar(_EQUITY, _MONDAY, 100.0)])
    engine.process_step([_bar(_BTC, _TUESDAY, 100.0), _bar(_EQUITY, _TUESDAY, 90.0)])
    assert _exits(engine) == 1


@pytest.mark.parametrize(
    ("trail_day", "step"),
    [
        # A weekday step on which AAPL has no bar.
        (_MONDAY, [_bar(_BTC, _MONDAY, 100.0)]),
        # A stray Saturday bar of AAPL itself.
        (_SATURDAY, [_bar(_EQUITY, _SATURDAY, 100.0), _bar(_BTC, _SATURDAY, 100.0)]),
    ],
)
def test_params_are_not_taken_without_an_in_session_bar(
    trail_day: datetime, step: list[Bar]
) -> None:
    engine = _holding(_BuyThenTrail({trail_day}))
    engine.process_step(step)
    engine.process_step([_bar(_EQUITY, _TUESDAY, 90.0), _bar(_BTC, _TUESDAY, 100.0)])
    assert _exits(engine) == 0


def test_an_armed_stop_does_not_fire_on_an_off_session_bar() -> None:
    engine = _holding(_BuyThenTrail(set()))
    _arm(engine)
    engine.process_step([_bar(_EQUITY, _SATURDAY, 90.0), _bar(_BTC, _SATURDAY, 100.0)])
    assert _exits(engine) == 0


def test_a_blocked_exit_stays_reported_on_steps_without_its_bar() -> None:
    engine = _holding(_BuyThenTrail(set()))
    _arm(engine)
    blocked = ProtectiveExitNotSubmitted(
        _EQUITY, Decimal("10"), OrderDeclineReason.BELOW_VENUE_MINIMUM, 1
    )
    engine._protective_exits_not_submitted = {_EQUITY: blocked}
    engine.process_step([_bar(_BTC, _SATURDAY, 100.0)])
    assert engine._protective_exits_not_submitted == {_EQUITY: blocked}

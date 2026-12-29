"""A live stop reads the whole bar of the run, also when finer bars of the instrument are stored."""

from __future__ import annotations

import threading
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from rivus.core.contracts.protective_exit import ProtectiveExitParams
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.trading_engine import TradingEngine
from tests.v3.engine.test_protective_exit_live_send import (
    Process,
    Venue,
    _deployed_env,
    _recover_position,
    venue,
)
from tests.v3.engine.test_protective_exit_timing import (
    FLAT,
    T0,
    TEN,
    Ohlc,
    Rule,
    StopStrategy,
    make_bar,
    settings,
)

D = Decimal
ZERO = D(0)
HOUR = timedelta(hours=1)
__all__ = ["_deployed_env", "venue"]


def _hour(step: int, ohlc: Ohlc) -> Bar:
    return replace(make_bar(0, ohlc), timestamp=T0 + step * HOUR, frequency=Frequency.H_1)


class Hourly(Process):
    """A 1h run; with ``minutes`` it also holds the last 1m bar of every hour, flat at its close."""

    def __init__(
        self,
        venue: Venue,
        state_dir: Path,
        sent: ProtectiveExitParams | Rule,
        *,
        minutes: bool,
        quantity: Decimal = TEN,
    ) -> None:
        rule: Rule = sent if callable(sent) else (lambda *_: sent)
        super().__init__(venue, state_dir, quantity=quantity)
        self.minutes = minutes
        self.engine = TradingEngine(
            strategy=StopStrategy(rule, quantity),
            execution_adapter=self.adapter,
            config=EngineConfig(
                initial_capital=D("10000"),
                primary_frequency="1h",
                frequencies=["1h", "1m"],
                max_position_pct=None,
                max_historical_bars=50,
            ),
        )

    def seal(self, step: int, ohlc: Ohlc) -> None:
        if self.minutes:
            close = ohlc[3]
            last = make_bar(0, (close, close, close, close))
            self.engine._store_bar(replace(last, timestamp=T0 + (step + 1) * HOUR - HOUR / 60))
        self._clock += 3600.0
        self.engine.process_step([_hour(step, ohlc)])
        self.adapter.reconcile(threading.Lock())


@pytest.mark.parametrize("minutes", [False, True], ids=["1h", "1h+1m"])
@pytest.mark.parametrize(
    ("sent", "bars"),
    [
        # The hour's low goes through the stop, its last minute does not.
        (settings(hard=5), [FLAT, FLAT, (100.0, 100.0, 90.0, 99.0)]),
        # The best price since the entry starts at the high of the hour the buy was booked on.
        (settings(trail=5), [FLAT, (100.0, 110.0, 100.0, 100.0), (107.0, 108.0, 104.0, 107.0)]),
        # A held hour's high ratchets the trail even when its last minute closes lower.
        (
            settings(trail=5),
            [FLAT, FLAT, (100.0, 110.0, 100.0, 106.0), (106.0, 107.0, 104.0, 107.0)],
        ),
    ],
    ids=["low-of-the-hour", "high-of-the-entry-hour", "high-of-a-held-hour"],
)
def test_a_live_stop_reads_the_whole_hour(
    venue: Venue, tmp_path: Path, sent: ProtectiveExitParams, bars: list[Ohlc], minutes: bool
) -> None:
    live = Hourly(venue, tmp_path, sent, minutes=minutes)

    for step, bar in enumerate(bars):
        live.seal(step, bar)

    assert (venue.exits, live.book, venue.held) == ([TEN], ZERO, ZERO)


@pytest.mark.parametrize("minutes", [False, True], ids=["1h", "1h+1m"])
def test_the_first_hour_after_a_restart_is_read_whole(
    venue: Venue, tmp_path: Path, minutes: bool
) -> None:
    venue.held = TEN
    restarted = Hourly(venue, tmp_path, settings(hard=5), minutes=minutes, quantity=ZERO)
    _recover_position(restarted, TEN)

    restarted.seal(1, (97.0, 98.0, 93.0, 97.0))

    assert (venue.exits, restarted.book) == ([TEN], ZERO)


@pytest.mark.parametrize("minutes", [False, True], ids=["1h", "1h+1m"])
def test_a_late_entry_fill_in_a_multi_instrument_step_reads_its_own_bars(
    venue: Venue, tmp_path: Path, minutes: bool
) -> None:
    """A held entry fill settled on a step led by another instrument starts its trail from its
    own bars."""
    live = Hourly(venue, tmp_path, settings(trail=5), minutes=minutes)
    # Buy is emitted and sent on step 0; simulate a lost submission answer so it settles as a held
    # order on step 1 alongside an alphabetically earlier instrument.
    venue.answer = "lost"
    live.seal(0, FLAT)
    venue.answer = "filled"
    other = replace(
        _hour(1, (500.0, 600.0, 400.0, 500.0)),
        instrument_id="coinbase_spot:AAA-USD",
    )
    if minutes:
        last = make_bar(0, (100.0, 100.0, 100.0, 100.0))
        live.engine._store_bar(replace(last, timestamp=T0 + 2 * HOUR - HOUR / 60))
    live._clock += 3600.0
    live.engine.process_step([other, _hour(1, (100.0, 110.0, 100.0, 100.0))])
    live.adapter.reconcile(threading.Lock())

    state = live.engine._protective_exit.get_state(other.instrument_id)
    assert state is None
    own_state = live.engine._protective_exit.get_state("coinbase_spot:BTC-USD")
    assert own_state is not None
    assert own_state.highest_since_entry == D("110.0")
    live.seal(2, (107.0, 108.0, 104.0, 107.0))
    assert (venue.exits, live.book, venue.held) == ([TEN], ZERO, ZERO)


def test_late_entry_in_multi_instrument_step_without_step_params_uses_step_hour_bar(
    venue: Venue, tmp_path: Path
) -> None:
    """When step 1 emits no protective-exit params, a late entry fill settled alongside an
    earlier instrument must still initialize highest_since_entry from its 1h step bar (110.0),
    not its stored 1m bar (100.0)."""
    trail = settings(trail=5)
    live = Hourly(
        venue,
        tmp_path,
        lambda step, _ctx: None if step == 1 else trail,
        minutes=True,
    )
    venue.answer = "lost"
    live.seal(0, FLAT)
    venue.answer = "filled"
    other = replace(
        _hour(1, (500.0, 600.0, 400.0, 500.0)),
        instrument_id="coinbase_spot:AAA-USD",
    )
    last_minute = make_bar(0, (100.0, 100.0, 100.0, 100.0))
    live.engine._store_bar(replace(last_minute, timestamp=T0 + 2 * HOUR - HOUR / 60))
    live._clock += 3600.0
    live.engine.process_step([other, _hour(1, (100.0, 110.0, 100.0, 100.0))])
    live.adapter.reconcile(threading.Lock())

    own_state = live.engine._protective_exit.get_state("coinbase_spot:BTC-USD")
    assert own_state is not None
    assert own_state.highest_since_entry == D("110.0")
    # Step 2 stays below 110 and re-emits trail=5, arming the stop at 105 (not 102).
    live.seal(2, (106.0, 107.0, 106.0, 106.0))
    live.seal(3, (106.0, 106.0, 104.0, 106.0))
    assert (venue.exits, live.book, venue.held) == ([TEN], ZERO, ZERO)


def test_simulated_protective_exit_fill_audits_against_own_bar_without_name_error() -> None:
    """A standing protective-exit fill audits against own_bar cleanly on 4d40ce23."""
    engine = TradingEngine(
        strategy=StopStrategy(lambda *_: settings(hard=5), TEN),
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=D("10000"),
            primary_frequency="1h",
            frequencies=["1h"],
            max_position_pct=None,
            max_historical_bars=50,
        ),
    )
    for step, ohlc in enumerate([FLAT, FLAT, (100.0, 100.0, 90.0, 99.0)]):
        engine.process_step([_hour(step, ohlc)])

    result = engine.get_result()
    assert engine._tracker.get_position_quantity("coinbase_spot:BTC-USD") == ZERO
    assert len(result.trades) == 2
    assert result.fill_integrity_audit is not None
    assert result.fill_integrity_audit.fills_beating_bar_range == 0
    assert result.fill_integrity_audit.zero_volume_fills == 0
    assert result.fill_integrity_audit.same_bar_decision_fills == 0

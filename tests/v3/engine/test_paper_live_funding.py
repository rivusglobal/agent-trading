"""Paper and live book funding as OKX states it: position value (base units times mark) times the
rate, paid by longs to shorts when the rate is positive, one trade-log line per charge."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from rivus.adapters.local.state_manager import StateManager
from rivus.core.contracts.portfolio import FUNDING_LINE_REASON, Portfolio, Trade, apply_trade
from rivus.core.contracts.types import TimestampSemantic
from rivus.core.market_data.funding_types import (
    FUNDING_SETTLEMENT_PUBLICATION_GRACE,
    FundingDataMissingError,
    FundingRate,
)
from rivus.core.trading.engine.perp_funding import LoggedFundingCharger, PerpFundingLedger
from rivus.core.trading.engine.structured_logger import StructuredEventType

_PERP = "okx_perp:BTC-USDT-SWAP"
_FUNDING_LOGGER = "rivus.core.trading.engine.perp_funding"
_HOUR = timedelta(hours=1)
_DAY = timedelta(days=1)


def _ms(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)


# OKX's published BTC-USDT-SWAP settlements (public/funding-rate-history) and the close of the
# hourly mark-price candle before each (market/history-mark-price-candles).
_SETTLEMENTS = (
    (_ms(1798041600000), "0.0001", Decimal("46656.4")),
    (_ms(1798070400000), "0.0000648137298068", Decimal("47043.4")),
    (_ms(1798099200000), "0.0000307730378773", Decimal("47800.3")),
)
_BTC = Decimal("0.5")  # 50 contracts of 0.01 BTC
_OPENED = _SETTLEMENTS[0][0] - 2 * _HOUR


class _Published:
    def __init__(
        self,
        until: datetime = _SETTLEMENTS[-1][0],
        *,
        settlements: Sequence[tuple[datetime, str, Decimal]] = _SETTLEMENTS,
        strict_until: bool = False,
    ) -> None:
        self.until = until
        self._settlements = tuple(settlements)
        self._strict_until = strict_until
        self.queries: list[tuple[datetime, datetime]] = []

    def settlements_after(
        self, instrument_id: str, after: datetime, through: datetime
    ) -> Sequence[FundingRate]:
        self.queries.append((after, through))
        if self._strict_until:
            if any(after < at <= through and at > self.until for at, _, _ in self._settlements):
                raise FundingDataMissingError("not published yet")
        elif through > self.until and through - self.until >= 8 * _HOUR:
            raise FundingDataMissingError("not published")
        return [
            FundingRate(timestamp=at, rate=float(rate))
            for at, rate, _ in self._settlements
            if after < at <= min(through, self.until)
        ]


def _fill(
    quantity: Decimal,
    at: datetime,
    *,
    fees: Decimal = Decimal("0"),
    reason: str | None = None,
    semantic: TimestampSemantic | None = None,
) -> Trade:
    return Trade(
        trade_id=f"fill-{at.isoformat()}-{quantity}",
        instrument_id=_PERP,
        timestamp=at,
        quantity=quantity,
        price=Decimal("46000"),
        fees=fees,
        reason=reason,
        timestamp_semantic=semantic,
    )


class _FailOnNthSave:
    def __init__(self, inner: StateManager, fail_on: int) -> None:
        self._inner = inner
        self._fail_on = fail_on
        self._writes = 0

    def save_trade(self, trade: Trade) -> None:
        self._writes += 1
        if self._writes == self._fail_on:
            raise OSError("simulated crash mid-catch-up")
        self._inner.save_trade(trade)

    def get_trade_history(self) -> list[Trade]:
        return self._inner.get_trade_history()

    def get_funding_lines(self) -> list[Trade]:
        return self._inner.get_funding_lines()


def _replayed_cash(state: StateManager) -> Decimal:
    book = Portfolio(cash=Decimal("100000"), positions={}, timestamp=_OPENED)
    for trade in state.recover()[1]:
        book = apply_trade(book, trade, trade.timestamp)
    return book.cash


@pytest.mark.parametrize("quantity", [_BTC, -_BTC], ids=["long", "short"])
def test_each_published_settlement_is_charged_once_across_a_restart(
    tmp_path: Path, quantity: Decimal
) -> None:
    expected = [-quantity * mark * Decimal(str(float(rate))) for _, rate, mark in _SETTLEMENTS]
    backtest = PerpFundingLedger(
        {_PERP: [FundingRate(timestamp=at, rate=float(rate)) for at, rate, _ in _SETTLEMENTS]}
    )
    backtest.charge(_OPENED, {}, {})
    booked = []
    with StateManager(tmp_path) as state:
        state.save_trade(_fill(quantity, _OPENED))
        charger = LoggedFundingCharger(_Published(), state)
        for at, _, mark in _SETTLEMENTS[:2]:
            # At the settlement instant the payment is inside publication grace; booked on next bar
            # using the mark recorded at the settlement bar close.
            assert charger.charge(at, {_PERP: quantity}, {_PERP: mark}) == 0
            booked.append(charger.charge(at + _HOUR, {_PERP: quantity}, {_PERP: mark + 100}))

    with StateManager(tmp_path) as state:  # restart: the log says what is already charged
        charger = LoggedFundingCharger(_Published(), state)
        at, _, mark = _SETTLEMENTS[2]
        assert charger.charge(at - 6 * _HOUR, {_PERP: quantity}, {_PERP: mark}) == 0
        assert charger.charge(at, {_PERP: quantity}, {_PERP: mark}) == 0
        booked.append(charger.charge(at + _HOUR, {_PERP: quantity}, {_PERP: mark + 100}))

        assert booked == expected
        assert [-line.fees for line in state.get_funding_lines()] == expected
        assert state.get_trade_history() == [_fill(quantity, _OPENED)]
        assert _replayed_cash(state) == Decimal("100000") - quantity * 46000 + sum(expected)

    for at, _, mark in _SETTLEMENTS:
        backtest.charge(at, {_PERP: quantity}, {_PERP: mark})
    assert backtest.summary().funding_pnl == sum(expected)


def test_publication_grace_holds_boundary_and_books_on_next_step_without_losing_mark(
    tmp_path: Path,
) -> None:
    """Asking only through ``as_of - FUNDING_SETTLEMENT_PUBLICATION_GRACE`` lets a boundary step
    succeed when the boundary settlement is not published yet, and books it on the next step."""
    at0, rate0, mark0 = _SETTLEMENTS[0]
    at1, rate1, mark1 = _SETTLEMENTS[1]
    feed = _Published(until=at0 - timedelta(seconds=1), strict_until=True)
    with StateManager(tmp_path) as state:
        state.save_trade(_fill(_BTC, _OPENED))
        charger = LoggedFundingCharger(feed, state)
        # Boundary step at at0: cutoff is at0 - 5m <= until, so the feed succeeds without raising.
        assert charger.charge(at0, {_PERP: _BTC}, {_PERP: mark0}) == 0
        assert feed.queries[-1][1] == at0 - FUNDING_SETTLEMENT_PUBLICATION_GRACE

        # 15 seconds after at0, at0 is published. Next bar at at0 + 1h books at0 using mark0.
        feed.until = at1 - timedelta(seconds=1)
        paid0 = charger.charge(at0 + _HOUR, {_PERP: _BTC}, {_PERP: mark1})
        assert paid0 == -_BTC * mark0 * Decimal(str(float(rate0)))
        assert feed.queries[-1] == (
            at0 - FUNDING_SETTLEMENT_PUBLICATION_GRACE,
            at0 + _HOUR - FUNDING_SETTLEMENT_PUBLICATION_GRACE,
        )

    # Restart after at0 booked: at0 is not double-booked, and at1 books once published.
    feed.until = at1
    with StateManager(tmp_path) as state:
        charger = LoggedFundingCharger(feed, state)
        assert charger.charge(at1, {_PERP: _BTC}, {_PERP: mark1}) == 0
        paid1 = charger.charge(at1 + _HOUR, {_PERP: _BTC}, {_PERP: mark1 + 50})
        assert paid1 == -_BTC * mark1 * Decimal(str(float(rate1)))
        assert len(state.get_funding_lines()) == 2


def test_a_late_settlement_is_charged_on_what_was_held_then(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    at, rate, mark = _SETTLEMENTS[0]
    feed = _Published(until=at - 8 * _HOUR)
    with StateManager(tmp_path) as state:
        state.save_trade(_fill(_BTC, _OPENED))
        charger = LoggedFundingCharger(feed, state)
        assert charger.charge(at, {_PERP: _BTC}, {_PERP: mark}) == 0
        state.save_trade(_fill(-_BTC, at + _HOUR / 2))  # closed before it was published
        with caplog.at_level(logging.INFO, logger="rivus.core.trading.engine.perp_funding"):
            assert charger.charge(at + _HOUR, {}, {}) == 0  # still unpublished beyond grace
        deferred = [r for r in caplog.records if r.message == "funding_charge_deferred"]
        assert len(deferred) == 1
        assert deferred[0].levelno == logging.INFO
        assert deferred[0].exc_info is None
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]

        feed.until = at
        paid = charger.charge(at + 2 * _HOUR, {}, {})

        assert paid == -_BTC * mark * Decimal(str(float(rate)))
        assert charger.charge(at + 3 * _HOUR, {}, {}) == 0


def test_simulated_daily_fills_compare_at_bar_open_for_entry_exit_flip_and_restart(
    tmp_path: Path,
) -> None:
    """Simulated fills are stamped at bar close (``BUCKET_CLOSE``). Comparing at bar open matches
    backtest on daily bars: intrabar settlements after entry are charged, settlements after exit
    are not, and flips charge pre-flip at the boundary and post-flip inside the bar."""
    day0 = datetime(2026, 12, 21, 0, 0, tzinfo=timezone.utc)
    day1 = day0 + _DAY  # 2026-12-22 00:00Z
    day2 = day1 + _DAY  # 2026-12-23 00:00Z
    day3 = day2 + _DAY  # 2026-12-24 00:00Z
    day4 = day3 + _DAY  # 2026-12-25 00:00Z
    mark1, mark2 = Decimal("47000"), Decimal("48000")
    rate = "0.0001"
    settlements = tuple(
        (day0 + timedelta(hours=8 * k), rate, mark1) for k in range(1, 13)
    )  # Dec 21 08:00Z .. Dec 25 00:00Z
    feed = _Published(until=day4, settlements=settlements, strict_until=True)

    with StateManager(tmp_path) as state:
        # Day 1 [day1, day2]: entry +0.5 filled at open (day1), stamped at close (day2).
        state.save_trade(_fill(_BTC, day2, semantic=TimestampSemantic.BUCKET_CLOSE))
        # Simulate restart right after entry fill, before any funding line was written.
    with StateManager(tmp_path) as state:
        charger = LoggedFundingCharger(feed, state, bar_duration=_DAY)
        # Day 1 step (day2): books Dec 22 08:00Z and 16:00Z; holds back Dec 23 00:00Z.
        p1 = charger.charge(day2, {_PERP: _BTC}, {_PERP: mark1})
        assert p1 == 2 * (-_BTC * mark1 * Decimal(rate))

        # Day 2 [day2, day3]: flip +0.5 -> -0.5 (-1.0 fill at open day2, stamped day3).
        state.save_trade(_fill(-2 * _BTC, day3, semantic=TimestampSemantic.BUCKET_CLOSE))
        # Day 2 step (day3): Dec 23 00:00Z on +0.5 at mark1; 08:00/16:00 on -0.5 at mark2.
        p2 = charger.charge(day3, {_PERP: -_BTC}, {_PERP: mark2})
        assert p2 == (-_BTC * mark1 * Decimal(rate) + 2 * (_BTC * mark2 * Decimal(rate)))

        # Day 3 [day3, day4]: exit -0.5 -> 0 (+0.5 fill at open day3, stamped day4).
        state.save_trade(_fill(_BTC, day4, semantic=TimestampSemantic.BUCKET_CLOSE))
        # Day 3 step (day4): Dec 24 00:00Z charged on -0.5 at mark2; Dec 24 08:00/16:00 charged 0.
        p3 = charger.charge(day4, {}, {})
        assert p3 == _BTC * mark2 * Decimal(rate)
        assert len(state.get_funding_lines()) == 6


def test_live_exchange_time_fills_charge_settlements_held_at_the_venue(
    tmp_path: Path,
) -> None:
    """A live fill one second after a daily close is held from that instant. The venue then
    settles 12-14 08:00 through 12-16 00:00, not the previous day's settlements."""
    day0 = datetime(2026, 12, 13, 0, 0, tzinfo=timezone.utc)
    entry = datetime(2026, 12, 14, 0, 0, 1, tzinfo=timezone.utc)
    exit_at = datetime(2026, 12, 16, 0, 0, 1, tzinfo=timezone.utc)
    mark = Decimal("47000")
    rate = "0.0001"
    settlements = tuple((day0 + timedelta(hours=8 * k), rate, mark) for k in range(1, 13))
    last_close = datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc)
    feed = _Published(until=last_close, settlements=settlements, strict_until=True)
    held_settlements = (
        datetime(2026, 12, 14, 8, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 14, 16, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 15, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 15, 16, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc),
    )

    with StateManager(tmp_path) as state:
        state.save_trade(_fill(_BTC, entry, semantic=TimestampSemantic.EXCHANGE_TIME))
        state.save_trade(_fill(-_BTC, exit_at, semantic=TimestampSemantic.EXCHANGE_TIME))
        charger = LoggedFundingCharger(feed, state, bar_duration=_DAY)
        for day in range(14, 18):
            close = datetime(2026, 12, day, 0, 0, tzinfo=timezone.utc) + _DAY
            charger.charge(close, {_PERP: _BTC} if close < exit_at else {}, {_PERP: mark})
        prefix = f"funding:{_PERP}:"
        booked = [
            datetime.fromisoformat(line.trade_id[len(prefix) :])
            for line in state.get_funding_lines()
        ]
        assert booked == list(held_settlements)
        assert datetime(2026, 12, 13, 8, 0, tzinfo=timezone.utc) not in booked
        assert datetime(2026, 12, 14, 0, 0, tzinfo=timezone.utc) not in booked


def test_interval_shortening_from_8h_to_4h_charges_first_4h_settlement(tmp_path: Path) -> None:
    """When a venue shortens its interval from 8h to 4h, the grace cutoff keeps ``_through`` behind
    the 4h boundary so the first 4h settlement is booked once published, never skipped."""
    t0 = datetime(2026, 12, 23, 0, 0, tzinfo=timezone.utc)
    mark = Decimal("47000")
    rate = "0.0001"
    # 8h spacing at 08:00, 16:00 then switches to 4h spacing at 20:00, 00:00.
    schedule = (
        (t0 + timedelta(hours=8), rate, mark),
        (t0 + timedelta(hours=16), rate, mark),
        (t0 + timedelta(hours=20), rate, mark),
        (t0 + timedelta(hours=24), rate, mark),
    )
    feed = _Published(until=t0 + timedelta(hours=16), settlements=schedule, strict_until=True)
    with StateManager(tmp_path) as state:
        state.save_trade(_fill(_BTC, t0))
        charger = LoggedFundingCharger(feed, state)
        # Step through 20:00 before the 20:00 settlement is published (still at until=16:00).
        total = Decimal("0")
        for h in range(1, 21):
            total += charger.charge(t0 + timedelta(hours=h), {_PERP: _BTC}, {_PERP: mark})
        # Publish 20:00 and 24:00, then step through 25:00.
        feed.until = t0 + timedelta(hours=24)
        for h in range(21, 26):
            total += charger.charge(t0 + timedelta(hours=h), {_PERP: _BTC}, {_PERP: mark})

        expected = 4 * (-_BTC * mark * Decimal(rate))
        assert total == expected
        assert len(state.get_funding_lines()) == 4


def test_defer_fetches_runs_feed_outside_charge_and_accounts_for_intervening_fill(
    tmp_path: Path,
) -> None:
    """``defer_fetches`` keeps the feed out of ``charge`` so a lock can be released; a fill that
    lands before ``apply_fetched`` is still subtracted from settlements before that fill."""
    at, rate, mark = _SETTLEMENTS[0]
    feed = _Published(until=at, strict_until=True)
    with StateManager(tmp_path) as state:
        state.save_trade(_fill(_BTC, _OPENED))
        charger = LoggedFundingCharger(feed, state)
        assert charger.charge(at, {_PERP: _BTC}, {_PERP: mark}) == 0

        with charger.defer_fetches() as pending:
            assert charger.charge(at + _HOUR, {_PERP: _BTC}, {_PERP: mark + 50}) == 0
        assert len(pending) == 1
        assert feed.queries == [(_OPENED, at - FUNDING_SETTLEMENT_PUBLICATION_GRACE)]

        # Run the feed outside any lock, while a stop exit fills concurrently at at + 1h + 1s.
        as_of, plans = pending[0]
        fetched = charger.fetch_planned(plans)
        state.save_trade(_fill(-_BTC, at + _HOUR + timedelta(seconds=1)))

        # Apply with the post-exit flat position: still charges +0.5 BTC for the earlier settlement.
        paid = charger.apply_fetched(as_of, {}, fetched)
        assert paid == -_BTC * mark * Decimal(str(float(rate)))
        assert len(state.get_funding_lines()) == 1


def test_restart_after_fill_during_deferred_settlement_charges_pre_fill_quantity(
    tmp_path: Path,
) -> None:
    """A fill written while an earlier settlement was unpublished must not advance the charger past
    that settlement on restart; once published, it charges the pre-fill quantity exactly once."""
    at, rate, mark = _SETTLEMENTS[0]
    add = Decimal("0.1")
    feed = _Published(until=at - 8 * _HOUR)
    with StateManager(tmp_path) as state:
        state.save_trade(_fill(_BTC, _OPENED))
        charger = LoggedFundingCharger(feed, state)
        assert charger.charge(at, {_PERP: _BTC}, {_PERP: mark}) == 0
        assert charger.charge(at + _HOUR, {_PERP: _BTC}, {_PERP: mark}) == 0
        state.save_trade(_fill(add, at + timedelta(minutes=5)))

    feed.until = at
    with StateManager(tmp_path) as state:
        charger = LoggedFundingCharger(feed, state)
        paid = charger.charge(at + 2 * _HOUR, {_PERP: _BTC + add}, {_PERP: mark})
        assert paid == -_BTC * mark * Decimal(str(float(rate)))
        # Re-running after another restart must never charge the same settlement twice.
    with StateManager(tmp_path) as state:
        charger = LoggedFundingCharger(feed, state)
        assert charger.charge(at + 3 * _HOUR, {_PERP: _BTC + add}, {_PERP: mark}) == 0
        assert len(state.get_funding_lines()) == 1


def test_real_fill_with_funding_reason_is_not_classified_as_funding_line(
    tmp_path: Path,
) -> None:
    """User strategy fills with reason='funding' must stay in trade history, never spoof funding
    lines, and never advance charged_through past a deferred settlement on restart."""
    at, rate, mark = _SETTLEMENTS[0]
    add = Decimal("0.1")
    fill1 = _fill(_BTC, _OPENED, fees=Decimal("23"), reason=FUNDING_LINE_REASON)
    fill2 = _fill(add, at + timedelta(minutes=5), fees=Decimal("4.67"), reason=FUNDING_LINE_REASON)
    expected = -_BTC * mark * Decimal(str(float(rate)))
    feed = _Published(until=at - 8 * _HOUR)

    with StateManager(tmp_path) as state:
        state.save_trade(fill1)
        charger = LoggedFundingCharger(feed, state)
        assert charger.charge(at, {_PERP: _BTC}, {_PERP: mark}) == 0
        assert charger.charge(at + _HOUR, {_PERP: _BTC}, {_PERP: mark}) == 0
        state.save_trade(fill2)

        assert state.get_trade_history() == [fill1, fill2]
        assert state.get_funding_lines() == []
        assert charger.summary().funding_pnl == Decimal("0")
        assert charger.summary().settlements_charged == 0

    feed.until = at
    with StateManager(tmp_path) as state:
        charger = LoggedFundingCharger(feed, state)
        paid = charger.charge(at + 2 * _HOUR, {_PERP: _BTC + add}, {_PERP: mark})

        assert paid == expected
        assert state.get_trade_history() == [fill1, fill2]
        assert len(state.get_funding_lines()) == 1
        assert charger.summary().funding_pnl == expected
        assert charger.summary().settlements_charged == 1
        assert _replayed_cash(state) == (
            Decimal("100000")
            - (_BTC + add) * Decimal("46000")
            - Decimal("23")
            - Decimal("4.67")
            + expected
        )


def test_mid_catch_up_crash_resumes_from_settlement_timestamp_not_booking_time(
    tmp_path: Path,
) -> None:
    """A crash after booking the first settlement of a multi-settlement catch-up must resume from
    the settlement timestamp rather than its later booking time so remaining settlements are
    charged on restart."""
    at0, rate0, _ = _SETTLEMENTS[0]
    at1, rate1, mark1 = _SETTLEMENTS[1]
    catch_up_at = at1 + _HOUR
    expected0 = -_BTC * mark1 * Decimal(str(float(rate0)))
    expected1 = -_BTC * mark1 * Decimal(str(float(rate1)))

    with StateManager(tmp_path) as state:
        state.save_trade(_fill(_BTC, _OPENED))
        charger = LoggedFundingCharger(_Published(), _FailOnNthSave(state, fail_on=2))
        with pytest.raises(OSError, match="simulated crash mid-catch-up"):
            charger.charge(catch_up_at, {_PERP: _BTC}, {_PERP: mark1})

    with StateManager(tmp_path) as state:
        lines_before = state.get_funding_lines()
        assert len(lines_before) == 1
        assert lines_before[0].timestamp == catch_up_at
        assert lines_before[0].trade_id == f"funding:{_PERP}:{at0.isoformat()}"

        charger = LoggedFundingCharger(_Published(), state)
        paid = charger.charge(at1 + 2 * _HOUR, {_PERP: _BTC}, {_PERP: mark1})

        assert paid == expected1
        lines_after = state.get_funding_lines()
        assert len(lines_after) == 2
        assert [-line.fees for line in lines_after] == [expected0, expected1]
        assert charger.summary().funding_pnl == expected0 + expected1
        assert charger.summary().settlements_charged == 2
        assert _replayed_cash(state) == (
            Decimal("100000") - _BTC * Decimal("46000") + expected0 + expected1
        )

    with StateManager(tmp_path) as state:
        charger = LoggedFundingCharger(_Published(), state)
        assert charger.charge(at1 + 3 * _HOUR, {_PERP: _BTC}, {_PERP: mark1}) == 0
        assert len(state.get_funding_lines()) == 2


def test_catch_up_prices_each_settlement_at_that_settlement_bar_close(tmp_path: Path) -> None:
    """A first-start catch-up must not price every missed settlement at the snapshot mark."""
    opened = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    first = datetime(2026, 12, 14, 0, 0, tzinfo=timezone.utc)
    settlements = tuple(
        (first + timedelta(hours=8 * k), "0.0001", Decimal("47000") + Decimal(k))
        for k in range(1, 22)
    )
    snapshot_at = settlements[-1][0] + _HOUR
    snapshot_mark = Decimal("60000")
    feed = _Published(until=snapshot_at, settlements=settlements, strict_until=True)
    closes = tuple((at, mark) for at, _, mark in settlements)

    with StateManager(tmp_path) as state:
        state.save_trade(_fill(_BTC, opened))
        charger = LoggedFundingCharger(feed, state, bar_duration=_HOUR)
        charger.seed_bar_closes(_PERP, closes)
        charger.seed_marks(snapshot_at, {_PERP: snapshot_mark})
        charger.charge(snapshot_at, {_PERP: _BTC}, {_PERP: snapshot_mark})
        lines = state.get_funding_lines()
        assert len(lines) == 21
        assert [line.price for line in lines] == [mark for _, _, mark in settlements]
        assert all(line.price != snapshot_mark for line in lines)


def test_never_held_perp_marks_are_not_retained_while_exiting_perp_keeps_exit_bar_mark(
    tmp_path: Path,
) -> None:
    """Passing all step bar marks keeps an exiting perp's bar close for grace-delayed boundary
    settlements without accumulating marks for perps the engine never held."""
    unheld = "okx_perp:ETH-USDT-SWAP"
    at, rate, mark = _SETTLEMENTS[0]
    exit_at = at + timedelta(seconds=1)
    feed = _Published(until=at, strict_until=True)
    with StateManager(tmp_path) as state:
        state.save_trade(_fill(_BTC, _OPENED, semantic=TimestampSemantic.EXCHANGE_TIME))
        charger = LoggedFundingCharger(feed, state, bar_duration=_HOUR)
        state.save_trade(_fill(-_BTC, exit_at, semantic=TimestampSemantic.EXCHANGE_TIME))
        assert charger.charge(at, {}, {_PERP: mark, unheld: Decimal("3000")}) == 0
        assert unheld not in charger._step_marks
        paid = charger.charge(at + _HOUR, {}, {_PERP: mark + 50, unheld: Decimal("3010")})
        assert paid == -_BTC * mark * Decimal(str(float(rate)))
        lines = state.get_funding_lines()
        assert len(lines) == 1
        assert lines[0].price == mark
        assert unheld not in charger._step_marks


def test_short_warmup_does_not_blackout_funding_across_7_days(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """When warmup covers fewer than 7 days, older catch-up settlements approximate cleanly and
    never head-of-line block newer seeded or live settlements."""
    opened = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    first = datetime(2026, 12, 14, 0, 0, tzinfo=timezone.utc)
    # 21 historical settlements (7d) + 6 live settlements (48h) = 27 total.
    settlements = tuple(
        (first + timedelta(hours=8 * k), "0.0001", Decimal("47000") + Decimal(k * 10))
        for k in range(1, 28)
    )
    snapshot_at = settlements[20][0] + _HOUR  # 2026-12-21 01:00Z
    last_bar = snapshot_at + timedelta(hours=48)
    feed = _Published(until=last_bar, settlements=settlements, strict_until=True)
    # Seed only the last 48h of warmup bars (covers settlements[15..20], omits settlements[0..14]).
    warmup_start = snapshot_at - timedelta(hours=48)
    warmup_closes = tuple(
        (at, mark) for at, _, mark in settlements[:21] if warmup_start <= at <= snapshot_at
    )
    earliest_warmup_mark = warmup_closes[0][1]

    with StateManager(tmp_path) as state:
        state.save_trade(_fill(_BTC, opened))
        charger = LoggedFundingCharger(feed, state, bar_duration=_HOUR)
        charger.seed_bar_closes(_PERP, warmup_closes)
        charger.seed_marks(snapshot_at, {_PERP: Decimal("60000")})
        live_marks = {at: mark for at, _, mark in settlements[21:]}
        with caplog.at_level(logging.WARNING, logger="rivus.core.trading.engine.perp_funding"):
            for hour in range(1, 49):
                step_ts = snapshot_at + timedelta(hours=hour)
                bar_close = live_marks.get(step_ts, Decimal("50000") + Decimal(hour))
                charger.charge(step_ts, {_PERP: _BTC}, {_PERP: bar_close})

        lines = state.get_funding_lines()
        assert len(lines) == 27
        # First 15 settlements predated the 48h warmup and fell back to earliest seeded bar close.
        for line in lines[:15]:
            assert line.price == earliest_warmup_mark
        # Seeded warmup settlements [15..20] and all 6 live settlements [21..26] use exact marks.
        for line, (_, _, exact_mark) in zip(lines[15:], settlements[15:], strict=True):
            assert line.price == exact_mark
        approx = [r for r in caplog.records if r.message == "funding_mark_approximated"]
        assert len(approx) == 15
        assert not [r for r in caplog.records if r.message == "funding_charge_deferred_no_mark"]


def test_single_missing_bar_gap_does_not_stall_subsequent_settlements(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Omitting one hourly bar at a settlement boundary must not head-of-line block later
    settlements for 7 days."""
    opened = datetime(2026, 12, 14, 23, 0, tzinfo=timezone.utc)
    start = datetime(2026, 12, 15, 0, 0, tzinfo=timezone.utc)
    missing_bar = datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc)
    settlements = tuple(
        (start + timedelta(hours=8 * k), "0.0001", Decimal("48000") + Decimal(k * 25))
        for k in range(1, 10)
    )
    end = start + timedelta(hours=73)
    feed = _Published(until=end, settlements=settlements, strict_until=True)
    exact_by_ts = {at: mark for at, _, mark in settlements}
    pre_gap_close = Decimal("47999")

    with StateManager(tmp_path) as state:
        state.save_trade(_fill(_BTC, opened))
        charger = LoggedFundingCharger(feed, state, bar_duration=_HOUR)
        with caplog.at_level(logging.WARNING, logger="rivus.core.trading.engine.perp_funding"):
            for hour in range(1, 74):
                step_ts = start + timedelta(hours=hour)
                if step_ts == missing_bar:
                    continue
                if step_ts == missing_bar - _HOUR:
                    close = pre_gap_close
                else:
                    close = exact_by_ts.get(step_ts, Decimal("47500") + Decimal(hour))
                charger.charge(step_ts, {_PERP: _BTC}, {_PERP: close})

        lines = state.get_funding_lines()
        assert len(lines) == 9
        # Missing 08:00Z bar resolves nearest recorded mark (07:00Z pre-gap close).
        assert lines[0].price == pre_gap_close
        # All 8 subsequent settlements use their exact bar closes.
        for line, (_, _, exact_mark) in zip(lines[1:], settlements[1:], strict=True):
            assert line.price == exact_mark
        assert len([r for r in caplog.records if r.message == "funding_mark_approximated"]) == 1
        assert not [r for r in caplog.records if r.message == "funding_charge_deferred_no_mark"]


def test_intrabar_snapshot_timestamp_restart_does_not_stall_funding(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A snapshot timestamp 1s after a settlement boundary without warmup bars uses that nearby
    snapshot mark for the boundary settlement and exact bar closes afterwards."""
    at0, rate0, _ = _SETTLEMENTS[0]
    at1, rate1, mark1 = _SETTLEMENTS[1]
    snap_ts = at0 + timedelta(seconds=1)
    snap_mark = Decimal("46700")
    feed = _Published(until=at1 + _HOUR, strict_until=True)

    with StateManager(tmp_path) as state:
        state.save_trade(_fill(_BTC, _OPENED))
        charger = LoggedFundingCharger(feed, state, bar_duration=_HOUR)
        charger.seed_marks(snap_ts, {_PERP: snap_mark})
        with caplog.at_level(logging.WARNING, logger="rivus.core.trading.engine.perp_funding"):
            paid = Decimal("0")
            for hour in range(1, 10):
                step_ts = at0 + timedelta(hours=hour)
                close = mark1 if step_ts == at1 else Decimal("46900") + Decimal(hour)
                paid += charger.charge(step_ts, {_PERP: _BTC}, {_PERP: close})

        lines = state.get_funding_lines()
        assert len(lines) == 2
        assert lines[0].price == snap_mark
        assert lines[1].price == mark1
        assert paid == (
            -_BTC * snap_mark * Decimal(str(float(rate0)))
            - _BTC * mark1 * Decimal(str(float(rate1)))
        )
        assert len([r for r in caplog.records if r.message == "funding_mark_approximated"]) == 1


def test_exit_bar_settlement_restart_without_history_books_boundary_settlement(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """After a live exit 1s past a settlement boundary and a restart with no warmup bars, the next
    step books the boundary settlement instead of deferring forever."""
    at0, rate0, _ = _SETTLEMENTS[0]
    exit_at = at0 + timedelta(seconds=1)
    next_close = Decimal("46800")
    feed = _Published(until=at0 + _HOUR, strict_until=True)

    with StateManager(tmp_path) as state:
        state.save_trade(_fill(_BTC, _OPENED, semantic=TimestampSemantic.EXCHANGE_TIME))
        state.save_trade(_fill(-_BTC, exit_at, semantic=TimestampSemantic.EXCHANGE_TIME))
        charger = LoggedFundingCharger(feed, state, bar_duration=_HOUR)
        with caplog.at_level(logging.WARNING, logger="rivus.core.trading.engine.perp_funding"):
            paid = charger.charge(at0 + _HOUR, {}, {_PERP: next_close})

        lines = state.get_funding_lines()
        assert len(lines) == 1
        assert lines[0].trade_id == f"funding:{_PERP}:{at0.isoformat()}"
        assert lines[0].price == next_close
        assert paid == -_BTC * next_close * Decimal(str(float(rate0)))
        assert len([r for r in caplog.records if r.message == "funding_mark_approximated"]) == 1
        assert not [r for r in caplog.records if r.message == "funding_charge_deferred_no_mark"]


def test_funding_charge_emits_info_and_structured_logs_for_paid_and_received(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Booking a settlement emits both an INFO log and a structured FUNDING_CHARGED JSON event
    with exact signed values for both paid (positive rate) and received (negative rate) funding."""
    at0, _, mark0 = _SETTLEMENTS[0]
    at1, _, mark1 = _SETTLEMENTS[1]
    rate0_str = "0.0001"
    rate1_str = "-0.00025"
    settlements = (
        (at0, rate0_str, mark0),
        (at1, rate1_str, mark1),
    )
    feed = _Published(until=at1, settlements=settlements, strict_until=True)
    book0_at = at0 + _HOUR
    book1_at = at1 + _HOUR

    with StateManager(tmp_path) as state:
        state.save_trade(_fill(_BTC, _OPENED))
        charger = LoggedFundingCharger(feed, state)
        with (
            caplog.at_level(logging.INFO, logger="rivus.core.trading.engine.perp_funding"),
            caplog.at_level(logging.INFO, logger="trading_engine.structured"),
        ):
            assert charger.charge(at0, {_PERP: _BTC}, {_PERP: mark0}) == 0
            pnl0 = charger.charge(book0_at, {_PERP: _BTC}, {_PERP: mark0 + 10})
            assert charger.charge(at1, {_PERP: _BTC}, {_PERP: mark1}) == 0
            pnl1 = charger.charge(book1_at, {_PERP: _BTC}, {_PERP: mark1 + 10})

    rate0 = Decimal(str(float(rate0_str)))
    rate1 = Decimal(str(float(rate1_str)))
    paid0 = _BTC * mark0 * rate0
    paid1 = _BTC * mark1 * rate1
    assert pnl0 == -paid0
    assert pnl1 == -paid1
    assert paid0 > 0 and pnl0 < 0
    assert paid1 < 0 and pnl1 > 0

    info_records = [
        r
        for r in caplog.records
        if r.name == _FUNDING_LOGGER and r.message == "perp_funding_charged"
    ]
    assert len(info_records) == 2
    expected_extras = [
        {
            "trade_id": f"funding:{_PERP}:{at0.isoformat()}",
            "instrument_id": _PERP,
            "settled_at": at0.isoformat(),
            "quantity": str(_BTC),
            "mark_price": str(mark0),
            "funding_rate": str(rate0),
            "fees_paid": str(paid0),
            "funding_pnl": str(-paid0),
        },
        {
            "trade_id": f"funding:{_PERP}:{at1.isoformat()}",
            "instrument_id": _PERP,
            "settled_at": at1.isoformat(),
            "quantity": str(_BTC),
            "mark_price": str(mark1),
            "funding_rate": str(rate1),
            "fees_paid": str(paid1),
            "funding_pnl": str(-paid1),
        },
    ]
    for record, expected in zip(info_records, expected_extras, strict=True):
        assert record.levelno == logging.INFO
        for key, value in expected.items():
            assert getattr(record, key) == value

    structured_events = [
        json.loads(r.getMessage()) for r in caplog.records if r.name == "trading_engine.structured"
    ]
    assert structured_events == [
        {
            "event_type": StructuredEventType.FUNDING_CHARGED.value,
            "timestamp": book0_at.isoformat(),
            **expected_extras[0],
        },
        {
            "event_type": StructuredEventType.FUNDING_CHARGED.value,
            "timestamp": book1_at.isoformat(),
            **expected_extras[1],
        },
    ]


def test_funding_charge_does_not_log_when_save_trade_raises(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Neither INFO nor structured FUNDING_CHARGED logs emit if save_trade fails."""
    at0, rate0_str, _ = _SETTLEMENTS[0]
    at1, _, mark1 = _SETTLEMENTS[1]
    catch_up_at = at1 + _HOUR

    with StateManager(tmp_path) as state:
        state.save_trade(_fill(_BTC, _OPENED))
        charger = LoggedFundingCharger(_Published(), _FailOnNthSave(state, fail_on=1))
        with (
            caplog.at_level(logging.INFO, logger="rivus.core.trading.engine.perp_funding"),
            caplog.at_level(logging.INFO, logger="trading_engine.structured"),
            pytest.raises(OSError, match="simulated crash mid-catch-up"),
        ):
            charger.charge(catch_up_at, {_PERP: _BTC}, {_PERP: mark1})

    assert not [
        r
        for r in caplog.records
        if r.name == _FUNDING_LOGGER and r.message == "perp_funding_charged"
    ]
    assert not [r for r in caplog.records if r.name == "trading_engine.structured"]

    caplog.clear()
    with StateManager(tmp_path) as state:
        charger = LoggedFundingCharger(_Published(), _FailOnNthSave(state, fail_on=2))
        with (
            caplog.at_level(logging.INFO, logger="rivus.core.trading.engine.perp_funding"),
            caplog.at_level(logging.INFO, logger="trading_engine.structured"),
            pytest.raises(OSError, match="simulated crash mid-catch-up"),
        ):
            charger.charge(catch_up_at, {_PERP: _BTC}, {_PERP: mark1})

    info_records = [
        r
        for r in caplog.records
        if r.name == _FUNDING_LOGGER and r.message == "perp_funding_charged"
    ]
    structured_events = [
        json.loads(r.getMessage()) for r in caplog.records if r.name == "trading_engine.structured"
    ]
    expected_trade_id = f"funding:{_PERP}:{at0.isoformat()}"
    expected_rate = Decimal(str(float(rate0_str)))
    expected_paid = _BTC * mark1 * expected_rate
    assert len(info_records) == 1
    assert info_records[0].__dict__["trade_id"] == expected_trade_id
    assert structured_events == [
        {
            "event_type": StructuredEventType.FUNDING_CHARGED.value,
            "timestamp": catch_up_at.isoformat(),
            "settled_at": at0.isoformat(),
            "trade_id": expected_trade_id,
            "instrument_id": _PERP,
            "quantity": str(_BTC),
            "mark_price": str(mark1),
            "funding_rate": str(expected_rate),
            "fees_paid": str(expected_paid),
            "funding_pnl": str(-expected_paid),
        }
    ]

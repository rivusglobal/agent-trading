"""A missing funding settlement is told from a late one, and the ledger refuses only the former."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rivus.core.market_data.funding_types import (
    FUNDING_SETTLEMENT_PUBLICATION_GRACE,
    FundingDataMissingError,
    FundingRate,
    UpcomingFundingSchedule,
    covers_settlements_through,
    funding_publication_grace_for_window,
    is_missing_settlement_gap,
    settlements_covering,
)
from rivus.core.trading.engine.perp_funding import PerpFundingLedger

PERP = "okx_perp:BTC-USDT-SWAP"
DAY = datetime(2024, 1, 1, tzinfo=timezone.utc)


def at(hours: float, extra_seconds: int = 0) -> datetime:
    return DAY + timedelta(hours=hours, seconds=extra_seconds)


@pytest.mark.parametrize(
    "times",
    [
        [at(0), at(8), at(16), at(24), at(32)],
        [at(0), at(8, 60), at(16), at(24), at(32)],
        [at(0), at(9 + 20 / 60), at(16), at(24), at(32)],
        [at(0), at(8), at(16, 60), at(24), at(32)],
        [at(0), at(8), at(16), at(24, 60), at(32)],
    ],
)
def test_late_stamps_on_the_eight_hour_grid_are_not_gaps(times: list[datetime]) -> None:
    assert not any(is_missing_settlement_gap(times, k) for k in range(1, len(times)))


def test_a_skipped_eight_hour_settlement_is_a_gap() -> None:
    times = [at(0), at(16), at(24), at(32), at(40)]
    assert is_missing_settlement_gap(times, 1)
    assert not is_missing_settlement_gap(times, 2)


def test_interval_change_is_accepted_up_to_the_wider_interval() -> None:
    times = [at(0), at(1), at(2), at(3), at(11), at(19), at(27)]
    assert not is_missing_settlement_gap(times, 4)


def test_interval_change_is_refused_beyond_the_wider_interval() -> None:
    times = [at(6), at(7), at(8), at(23), at(31), at(39)]
    assert is_missing_settlement_gap(times, 3)


def test_a_side_without_spacing_uses_the_other_side() -> None:
    times = [at(0), at(8), at(16)]
    assert not is_missing_settlement_gap(times, 2)
    assert is_missing_settlement_gap([at(0), at(24), at(32), at(40)], 1)


def test_a_series_with_no_spacing_on_either_side_defaults_to_eight_hours() -> None:
    assert not is_missing_settlement_gap([at(0), at(8)], 1)
    assert is_missing_settlement_gap([at(0), at(16)], 1)


def test_an_early_stamp_is_not_snapped_forward_and_the_next_gap_is_refused() -> None:
    times = [at(0), at(8, -30), at(16), at(24), at(32)]
    assert not is_missing_settlement_gap(times, 1)
    assert is_missing_settlement_gap(times, 2)


def _ledger(times: list[datetime]) -> PerpFundingLedger:
    ledger = PerpFundingLedger({PERP: [FundingRate(timestamp=t, rate=0.0001) for t in times]})
    ledger.charge(times[0], {}, {})
    return ledger


HELD = {PERP: Decimal("1")}
MARK = {PERP: Decimal("100")}


def test_a_late_next_settlement_keeps_the_tail_charge_and_does_not_look_ahead() -> None:
    ledger = _ledger([at(0), at(8), at(17), at(24)])
    assert ledger.charge(at(16, 30 * 60), HELD, MARK) == Decimal("-0.01")
    assert ledger.summary().settlements_charged == 1


def test_a_stale_tail_still_raises() -> None:
    ledger = _ledger([at(0), at(8)])
    with pytest.raises(FundingDataMissingError, match="last funding settlement"):
        ledger.charge(at(17), HELD, MARK)


def test_a_missing_settlement_inside_the_charged_span_raises() -> None:
    ledger = _ledger([at(0), at(16), at(24), at(32)])
    with pytest.raises(FundingDataMissingError, match="has a gap"):
        ledger.charge(at(16, 30 * 60), HELD, MARK)


def test_a_late_stamp_inside_the_charged_span_is_charged_not_refused() -> None:
    ledger = _ledger([at(0), at(8, 60), at(16), at(24)])
    assert ledger.charge(at(24, 30 * 60), HELD, MARK) == Decimal("-0.03")
    assert ledger.summary().settlements_charged == 3


def test_the_tail_is_judged_by_the_gap_before_the_next_settlement_not_before_the_last() -> None:
    times = [at(0), at(16), at(25), at(33)]
    ledger = PerpFundingLedger({PERP: [FundingRate(timestamp=t, rate=0.0001) for t in times]})
    ledger.charge(at(16), {}, {})
    assert ledger.charge(at(24, 30 * 60), HELD, MARK) == Decimal("0")


def test_a_stamp_exactly_at_the_jitter_edge_is_on_time_and_one_second_past_is_a_gap() -> None:
    on_edge = [at(0), at(1), at(2), at(3), at(5, 300), at(7), at(9)]
    assert not is_missing_settlement_gap(on_edge, 4)
    past_edge = [at(0), at(1), at(2), at(3), at(5, 301), at(7), at(9)]
    assert is_missing_settlement_gap(past_edge, 4)


def test_spacing_exactly_at_the_jitter_edge_still_reads_as_that_interval() -> None:
    times = [at(0), at(2, 300), at(4, 600), at(8, 1200), at(10, 1500), at(12, 1800)]
    assert is_missing_settlement_gap(times, 3)


def test_spacing_wider_than_every_interval_reads_as_eight_hours() -> None:
    times = [at(0), at(9), at(18), at(27), at(36)]
    assert not any(is_missing_settlement_gap(times, k) for k in range(1, len(times)))


@pytest.mark.parametrize(
    ("hours", "k"),
    [
        ([0, 1, 3, 5], 3),
        ([0, 2, 3, 5], 3),
        ([0, 2, 4, 5], 1),
    ],
)
def test_one_outage_beside_a_gap_does_not_widen_the_interval(hours: list[int], k: int) -> None:
    assert is_missing_settlement_gap([at(h) for h in hours], k)


@pytest.mark.parametrize(
    "times",
    [
        [
            datetime(2026, 12, 27, 0, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 27, 8, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 27, 16, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 27, 17, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 27, 18, 0, tzinfo=timezone.utc),
        ],
        [at(6), at(7), at(8), at(16), at(24)],
        [at(0), at(8), at(16), at(20), at(24)],
        [at(0), at(4), at(8), at(9), at(10)],
        [at(0), at(4), at(8), at(16), at(24)],
        [at(2), at(3), at(4), at(8), at(12)],
        [at(0), at(8, 300), at(16), at(17), at(18)],
    ],
)
def test_boundary_interval_transition_two_steps_inside_window_has_no_gap(
    times: list[datetime],
) -> None:
    assert not any(is_missing_settlement_gap(times, k) for k in range(1, len(times)))


@pytest.mark.parametrize(
    ("hours", "k"),
    [
        ([0, 1, 2, 4, 5], 3),
        ([0, 2, 3, 4, 5], 1),
        ([0, 8, 16, 32, 40], 3),
        ([0, 16, 24, 25, 26], 1),
        ([0, 8, 24, 25, 26], 1),
        ([0, 8, 24, 25, 26], 2),
        ([0, 8, 16, 18, 19, 20], 1),
        ([0, 8, 16, 17, 19, 20], 4),
        ([5, 6, 8, 16, 24], 4),
        ([6, 7, 8, 24, 32], 3),
        ([6, 7, 8, 24, 32], 4),
        ([1, 2, 4, 6], 3),
        ([1, 9, 17, 18, 19], 1),
        ([0, 1, 2, 3, 5, 7], 5),
        ([0, 16, 32, 33, 34], 1),
    ],
)
def test_real_missing_settlements_including_beside_transitions_remain_flagged(
    hours: list[int], k: int
) -> None:
    assert is_missing_settlement_gap([at(h) for h in hours], k)


@pytest.mark.parametrize(
    "times",
    [
        [at(0), at(8, 301), at(16), at(17), at(18)],
        [at(0), at(8, -1), at(16), at(17), at(18)],
    ],
)
def test_boundary_interval_transition_refuses_past_jitter_and_early_stamps(
    times: list[datetime],
) -> None:
    assert is_missing_settlement_gap(times, 1)


def test_ledger_charges_head_and_tail_boundary_interval_transitions() -> None:
    head = [
        datetime(2026, 12, 27, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 27, 8, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 27, 16, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 27, 17, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 27, 18, 0, tzinfo=timezone.utc),
    ]
    ledger = _ledger(head)
    assert ledger.charge(datetime(2026, 12, 27, 18, 30, tzinfo=timezone.utc), HELD, MARK) == (
        Decimal("-0.04")
    )
    assert ledger.summary().settlements_charged == 4

    tail = [at(6), at(7), at(8), at(16), at(24)]
    assert covers_settlements_through(tail, at(17.5)) is True
    assert settlements_covering(tail, at(17.5)) == 5


def test_a_held_perp_before_its_first_settlement_raises() -> None:
    ledger = _ledger([at(8), at(16)])
    with pytest.raises(FundingDataMissingError, match="last funding settlement"):
        ledger.charge(at(4), HELD, MARK)


@pytest.mark.parametrize(
    ("hours", "stale", "covered", "charged"),
    [
        ([0, 1, 2, 3], 5, 3.5, Decimal("-0.03")),
        ([0, 4, 8], 13, 11, Decimal("-0.02")),
        ([0, 2, 4], 7, 5, Decimal("-0.02")),
    ],
)
def test_a_short_interval_tail_stopping_short_of_the_step_raises_and_one_inside_charges(
    hours: list[int], stale: float, covered: float, charged: Decimal
) -> None:
    times = [at(h) for h in hours]
    with pytest.raises(FundingDataMissingError, match="last funding settlement"):
        _ledger(times).charge(at(stale), HELD, MARK)
    assert _ledger(times).charge(at(covered), HELD, MARK) == charged


@pytest.mark.parametrize(
    ("hours", "end", "expected"),
    [
        ([0, 8], 16, False),
        ([0, 8], 15.99, True),
        ([0, 8, 25], 16.5, False),
        ([0, 8, 17], 16.5, True),
        ([0], 7.99, True),
        ([0], 8, False),
        ([8], 4, False),
        ([], 4, False),
        ([0, 1, 2, 3], 3.99, True),
        ([0, 1, 2, 3], 4, False),
        ([8], 8, True),
        ([0, 1, 2, 4], 5.5, False),
        ([0, 8, 16, 17], 18.5, False),
        ([0, 4, 8, 9], 10.5, False),
        ([0, 8, 16 + 60 / 3600], 24 + 30 / 3600, False),
    ],
)
def test_coverage_ends_at_the_next_grid_point_unless_a_late_settlement_shows_none_missed(
    hours: list[float], end: float, expected: bool
) -> None:
    assert covers_settlements_through([at(h) for h in hours], at(end)) is expected


@pytest.mark.parametrize(
    ("hours", "end", "expected"),
    [
        ([0, 8], 16, 0),
        ([0, 8, 25], 16.5, 0),
        ([0, 8, 24], 12, 2),
        ([0, 8, 17], 16.5, 3),
        ([0, 8, 17, 24], 16.5, 3),
        ([8], 8, 1),
        ([0, 1, 2, 2.5], 2.5, 4),
    ],
)
def test_settlements_covering_counts_the_leading_settlements_the_window_needs(
    hours: list[float], end: float, expected: int
) -> None:
    assert settlements_covering([at(h) for h in hours], at(end)) == expected


@pytest.mark.parametrize("boundary_hour", [0, 8, 16])
def test_publication_grace_covers_unsettled_boundary_within_grace_and_refuses_past_grace(
    boundary_hour: int,
) -> None:
    times = [at(boundary_hour - 16), at(boundary_hour - 8)]
    grace = FUNDING_SETTLEMENT_PUBLICATION_GRACE
    within = at(boundary_hour, 10)
    just_before_expiry = at(boundary_hour) + grace - timedelta(seconds=1)
    at_expiry = at(boundary_hour) + grace
    past_expiry = at(boundary_hour) + grace + timedelta(seconds=1)

    assert covers_settlements_through(times, within, publication_grace=grace) is True
    assert settlements_covering(times, within, publication_grace=grace) == len(times)
    assert covers_settlements_through(times, just_before_expiry, publication_grace=grace) is True
    assert covers_settlements_through(times, at_expiry, publication_grace=grace) is False
    assert settlements_covering(times, at_expiry, publication_grace=grace) == 0
    assert covers_settlements_through(times, past_expiry, publication_grace=grace) is False
    # Zero grace (historical/backtest default) stays strict even 10s past the boundary.
    assert covers_settlements_through(times, within) is False


def test_publication_grace_keeps_published_boundary_settlement_and_refuses_real_gap() -> None:
    grace = FUNDING_SETTLEMENT_PUBLICATION_GRACE
    published = [at(0), at(8)]
    assert settlements_covering(published, at(8, 10), publication_grace=grace) == 2

    # Missing 00:00Z settlement at 08:00:10Z is a full interval past due, never masked by grace.
    missing_earlier = [at(-16), at(-8)]
    assert covers_settlements_through(missing_earlier, at(8, 10), publication_grace=grace) is False
    assert settlements_covering(missing_earlier, at(8, 10), publication_grace=grace) == 0


def test_funding_publication_grace_for_window_bounds_live_vs_historical_windows() -> None:
    grace = FUNDING_SETTLEMENT_PUBLICATION_GRACE
    boundary = at(8)
    live_end = at(8, 10)

    assert funding_publication_grace_for_window(live_end, live_end) == grace
    assert funding_publication_grace_for_window(boundary, at(8, 10)) == grace - timedelta(
        seconds=10
    )
    assert funding_publication_grace_for_window(boundary, boundary + grace) == timedelta(0)
    assert funding_publication_grace_for_window(boundary, at(24)) == timedelta(0)

    with pytest.raises(ValueError, match="non-negative"):
        funding_publication_grace_for_window(boundary, boundary, grace=timedelta(seconds=-1))
    with pytest.raises(ValueError, match="non-negative"):
        covers_settlements_through([at(0)], at(8, 10), publication_grace=timedelta(seconds=-1))
    with pytest.raises(ValueError, match="timezone-aware"):
        funding_publication_grace_for_window(datetime(2024, 1, 1, 8, 0), live_end)


def test_funding_publication_grace_for_window_handles_dst_transitions_and_non_utc_offsets() -> None:
    ny = ZoneInfo("America/New_York")
    grace = FUNDING_SETTLEMENT_PUBLICATION_GRACE

    # Spring-forward: 01:59 EST (06:59Z) -> 03:01 EDT (07:01Z) is 2 real minutes, not 1h02m.
    spring_end = datetime(2026, 3, 8, 1, 59, tzinfo=ny)
    spring_now = datetime(2026, 3, 8, 3, 1, tzinfo=ny)
    assert funding_publication_grace_for_window(spring_end, spring_now) == grace - timedelta(
        minutes=2
    )

    # Fall-back: 01:59 EDT fold=0 (05:59Z) -> 01:01 EST fold=1 (06:01Z) is +2 real minutes,
    # not -58m; and 01:29 EST fold=1 (06:29Z) is +30 real minutes (zero grace).
    fall_end = datetime(2026, 11, 1, 1, 59, fold=0, tzinfo=ny)
    fall_now_2m = datetime(2026, 11, 1, 1, 1, fold=1, tzinfo=ny)
    fall_now_30m = datetime(2026, 11, 1, 1, 29, fold=1, tzinfo=ny)
    assert funding_publication_grace_for_window(fall_end, fall_now_2m) == grace - timedelta(
        minutes=2
    )
    assert funding_publication_grace_for_window(fall_end, fall_now_30m) == timedelta(0)

    # Fixed non-UTC offset: 16:00+08:00 (08:00Z) -> 16:00:10+08:00 (08:00:10Z) is 10s elapsed.
    plus8 = timezone(timedelta(hours=8))
    fixed_end = datetime(2026, 2, 2, 16, 0, 0, tzinfo=plus8)
    fixed_now = datetime(2026, 2, 2, 16, 0, 10, tzinfo=plus8)
    assert funding_publication_grace_for_window(fixed_end, fixed_now) == grace - timedelta(
        seconds=10
    )


_TEST_ZONES = (
    timezone.utc,
    ZoneInfo("America/New_York"),
    ZoneInfo("Europe/London"),
    ZoneInfo("Asia/Tokyo"),
    timezone(timedelta(hours=8)),
    timezone(timedelta(hours=-5, minutes=-30)),
)

_ANCHOR_UTC = st.one_of(
    st.integers(min_value=0, max_value=7200).map(
        lambda s: datetime(2026, 3, 8, 6, 0, tzinfo=timezone.utc) + timedelta(seconds=s)
    ),
    st.integers(min_value=0, max_value=7200).map(
        lambda s: datetime(2026, 11, 1, 5, 0, tzinfo=timezone.utc) + timedelta(seconds=s)
    ),
    st.integers(min_value=0, max_value=86400 * 365).map(lambda s: DAY + timedelta(seconds=s)),
)


@st.composite
def _funding_grid_series(draw: st.DrawFn) -> tuple[list[datetime], datetime]:
    interval_hours = draw(st.sampled_from((1, 2, 4, 8)))
    base_day = draw(
        st.sampled_from(
            (
                DAY,
                datetime(2026, 3, 8, tzinfo=timezone.utc),
                datetime(2026, 11, 1, tzinfo=timezone.utc),
            )
        )
    )
    count = draw(st.integers(min_value=2, max_value=8))
    jitters = [draw(st.integers(min_value=0, max_value=300)) for _ in range(count)]
    times = [
        base_day + timedelta(hours=i * interval_hours, seconds=jitter)
        for i, jitter in enumerate(jitters)
    ]
    due = base_day + timedelta(hours=count * interval_hours)
    return times, due


@settings(max_examples=50, deadline=None, derandomize=True, database=None)
@given(
    anchor_utc=_ANCHOR_UTC,
    elapsed_seconds=st.integers(min_value=-600, max_value=3600),
    step_seconds=st.integers(min_value=0, max_value=1800),
    grace_seconds=st.integers(min_value=0, max_value=1800),
    tz_pair=st.tuples(st.sampled_from(_TEST_ZONES), st.sampled_from(_TEST_ZONES)),
)
def test_funding_publication_grace_tz_dst_invariance_and_monotonicity(
    anchor_utc: datetime,
    elapsed_seconds: int,
    step_seconds: int,
    grace_seconds: int,
    tz_pair: tuple[timezone | ZoneInfo, timezone | ZoneInfo],
) -> None:
    tz_end, tz_now = tz_pair
    grace = timedelta(seconds=grace_seconds)
    end_utc = anchor_utc
    now_utc = anchor_utc + timedelta(seconds=elapsed_seconds)
    step = timedelta(seconds=step_seconds)

    end_tz = end_utc.astimezone(tz_end)
    now_tz = now_utc.astimezone(tz_now)

    rem_tz = funding_publication_grace_for_window(end_tz, now_tz, grace=grace)
    rem_utc = funding_publication_grace_for_window(end_utc, now_utc, grace=grace)
    assert rem_tz == rem_utc
    assert timedelta(0) <= rem_tz <= grace

    if elapsed_seconds <= 0:
        assert rem_tz == grace
    elif elapsed_seconds >= grace_seconds:
        assert rem_tz == timedelta(0)
    else:
        assert rem_tz == grace - timedelta(seconds=elapsed_seconds)

    later_now_tz = (now_utc + step).astimezone(tz_now)
    later_end_tz = (end_utc + step).astimezone(tz_end)
    assert funding_publication_grace_for_window(end_tz, later_now_tz, grace=grace) <= rem_tz
    assert funding_publication_grace_for_window(later_end_tz, now_tz, grace=grace) >= rem_tz


@settings(max_examples=50, deadline=None, derandomize=True, database=None)
@given(
    series=_funding_grid_series(),
    grace_seconds=st.integers(min_value=0, max_value=1800),
    end_offset_seconds=st.integers(min_value=0, max_value=1800),
    now_lag_seconds=st.integers(min_value=0, max_value=1800),
)
def test_covers_settlements_through_boundary_and_window_grace_invariants(
    series: tuple[list[datetime], datetime],
    grace_seconds: int,
    end_offset_seconds: int,
    now_lag_seconds: int,
) -> None:
    times, due = series
    grace = timedelta(seconds=grace_seconds)
    expiry = due + grace

    before_first = times[0] - timedelta(seconds=1 + end_offset_seconds)
    assert covers_settlements_through(times, before_first, publication_grace=grace) is False
    assert settlements_covering(times, before_first, publication_grace=grace) == 0

    assert covers_settlements_through(times, times[-1], publication_grace=grace) is True
    assert settlements_covering(times, times[-1], publication_grace=grace) == len(times)

    just_before_expiry = expiry - timedelta(seconds=1)
    assert covers_settlements_through(times, just_before_expiry, publication_grace=grace) is True
    assert settlements_covering(times, just_before_expiry, publication_grace=grace) == len(times)

    assert covers_settlements_through(times, expiry, publication_grace=grace) is False
    assert settlements_covering(times, expiry, publication_grace=grace) == 0

    past_expiry = expiry + timedelta(seconds=1 + end_offset_seconds)
    assert covers_settlements_through(times, past_expiry, publication_grace=grace) is False
    assert settlements_covering(times, past_expiry, publication_grace=grace) == 0

    wider_grace = grace + timedelta(seconds=1 + end_offset_seconds)
    assert covers_settlements_through(times, expiry, publication_grace=wider_grace) is True

    ny = ZoneInfo("America/New_York")
    end_utc = due + timedelta(seconds=end_offset_seconds)
    now_utc = end_utc + timedelta(seconds=now_lag_seconds)
    window_grace = funding_publication_grace_for_window(
        end_utc.astimezone(ny), now_utc.astimezone(ny), grace=grace
    )
    assert covers_settlements_through(times, end_utc, publication_grace=window_grace) is (
        now_utc < due + grace
    )


def test_upcoming_schedule_covers_live_widening_before_first_wider_settlement() -> None:
    grace = FUNDING_SETTLEMENT_PUBLICATION_GRACE
    times = [
        datetime(2026, 12, 28, 22, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 28, 23, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 29, 0, 0, tzinfo=timezone.utc),
    ]
    schedule = UpcomingFundingSchedule(
        previous_settlement=datetime(2026, 12, 29, 0, 0, tzinfo=timezone.utc),
        current_settlement=datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc),
        next_settlement=datetime(2026, 12, 29, 16, 0, tzinfo=timezone.utc),
    )
    live_end = datetime(2026, 12, 29, 6, 5, tzinfo=timezone.utc)

    assert covers_settlements_through(times, live_end, publication_grace=grace) is False
    assert settlements_covering(times, live_end, publication_grace=grace) == 0

    assert (
        covers_settlements_through(
            times, live_end, publication_grace=grace, upcoming_schedule=schedule
        )
        is True
    )
    assert settlements_covering(
        times, live_end, publication_grace=grace, upcoming_schedule=schedule
    ) == len(times)
    assert not any(
        is_missing_settlement_gap(times, k, upcoming_schedule=schedule)
        for k in range(1, len(times))
    )

    within_next_grace = datetime(2026, 12, 29, 8, 4, 59, tzinfo=timezone.utc)
    past_next_grace = datetime(2026, 12, 29, 8, 5, 0, tzinfo=timezone.utc)
    assert (
        covers_settlements_through(
            times, within_next_grace, publication_grace=grace, upcoming_schedule=schedule
        )
        is True
    )
    assert (
        covers_settlements_through(
            times, past_next_grace, publication_grace=grace, upcoming_schedule=schedule
        )
        is False
    )
    assert (
        settlements_covering(
            times, past_next_grace, publication_grace=grace, upcoming_schedule=schedule
        )
        == 0
    )


@pytest.mark.parametrize(
    ("times", "schedule", "live_end"),
    [
        (
            [
                datetime(2026, 12, 28, 22, 0, tzinfo=timezone.utc),
                datetime(2026, 12, 28, 23, 0, tzinfo=timezone.utc),
                datetime(2026, 12, 29, 0, 0, tzinfo=timezone.utc),
                datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc),
            ],
            UpcomingFundingSchedule(
                previous_settlement=datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc),
                current_settlement=datetime(2026, 12, 29, 16, 0, tzinfo=timezone.utc),
                next_settlement=datetime(2026, 12, 30, 0, 0, tzinfo=timezone.utc),
            ),
            datetime(2026, 12, 29, 8, 30, tzinfo=timezone.utc),
        ),
        (
            [
                datetime(2026, 12, 28, 22, 0, tzinfo=timezone.utc),
                datetime(2026, 12, 28, 23, 0, tzinfo=timezone.utc),
                datetime(2026, 12, 29, 0, 0, tzinfo=timezone.utc),
                datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc),
            ],
            UpcomingFundingSchedule(
                previous_settlement=datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc),
                current_settlement=datetime(2026, 12, 29, 16, 0, tzinfo=timezone.utc),
                next_settlement=datetime(2026, 12, 30, 0, 0, tzinfo=timezone.utc),
            ),
            datetime(2026, 12, 29, 9, 5, tzinfo=timezone.utc),
        ),
        (
            [
                datetime(2026, 12, 29, 6, 0, tzinfo=timezone.utc),
                datetime(2026, 12, 29, 7, 0, tzinfo=timezone.utc),
                datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc),
                datetime(2026, 12, 29, 16, 0, tzinfo=timezone.utc),
            ],
            UpcomingFundingSchedule(
                previous_settlement=datetime(2026, 12, 29, 16, 0, tzinfo=timezone.utc),
                current_settlement=datetime(2026, 12, 30, 0, 0, tzinfo=timezone.utc),
                next_settlement=datetime(2026, 12, 30, 8, 0, tzinfo=timezone.utc),
            ),
            datetime(2026, 12, 29, 18, 0, tzinfo=timezone.utc),
        ),
        (
            [at(2), at(3), at(4), at(8)],
            UpcomingFundingSchedule(at(8), at(12), at(16)),
            at(10),
        ),
    ],
)
def test_upcoming_schedule_confirms_single_widened_tail_step_before_second_settlement(
    times: list[datetime],
    schedule: UpcomingFundingSchedule,
    live_end: datetime,
) -> None:
    grace = FUNDING_SETTLEMENT_PUBLICATION_GRACE

    assert is_missing_settlement_gap(times, len(times) - 1) is True
    assert (
        covers_settlements_through(
            times, live_end, publication_grace=grace, upcoming_schedule=schedule
        )
        is True
    )
    assert settlements_covering(
        times, live_end, publication_grace=grace, upcoming_schedule=schedule
    ) == len(times)
    assert not any(
        is_missing_settlement_gap(times, k, upcoming_schedule=schedule)
        for k in range(1, len(times))
    )


def test_upcoming_schedule_never_masks_genuine_missing_hourly_or_boundary_settlements() -> None:
    grace = FUNDING_SETTLEMENT_PUBLICATION_GRACE

    # Genuine missing 01:00Z settlement on an active 1h cadence: live schedule has moved to 06:00Z.
    hourly_stale = [at(22), at(23), at(24)]
    active_hourly_schedule = UpcomingFundingSchedule(at(30), at(31), at(32))
    assert (
        covers_settlements_through(
            hourly_stale,
            at(30, 5 * 60),
            publication_grace=grace,
            upcoming_schedule=active_hourly_schedule,
        )
        is False
    )

    # Even a stuck 1h schedule (00:00Z -> 01:00Z -> 02:00Z) fails once end >= 01:05Z.
    stuck_hourly_schedule = UpcomingFundingSchedule(at(24), at(25), at(26))
    assert (
        covers_settlements_through(
            hourly_stale,
            at(30, 5 * 60),
            publication_grace=grace,
            upcoming_schedule=stuck_hourly_schedule,
        )
        is False
    )

    # Missing 23:00Z right before an 8h widening must still be flagged as a gap.
    missing_23z = [at(21), at(22), at(24)]
    widening_at_24 = UpcomingFundingSchedule(at(24), at(32), at(40))
    assert is_missing_settlement_gap(missing_23z, 2, upcoming_schedule=widening_at_24) is True

    # Missing 00:00Z (23:00Z -> 08:00Z or 16:00Z -> 08:00Z) must still be flagged as a gap.
    missing_00z_from_23 = [at(22), at(23), at(32)]
    missing_00z_from_16 = [at(15), at(16), at(32)]
    widening_at_32 = UpcomingFundingSchedule(at(32), at(40), at(48))
    assert (
        is_missing_settlement_gap(missing_00z_from_23, 2, upcoming_schedule=widening_at_32) is True
    )
    assert (
        is_missing_settlement_gap(missing_00z_from_16, 2, upcoming_schedule=widening_at_32) is True
    )


@pytest.mark.parametrize(
    "bad_schedule",
    [
        # Stale previous_settlement (1h behind last settled).
        UpcomingFundingSchedule(at(23), at(31), at(39)),
        # Ahead previous_settlement (8h ahead of last settled).
        UpcomingFundingSchedule(at(32), at(40), at(48)),
        # Non-monotonic schedule.
        UpcomingFundingSchedule(at(24), at(24), at(32)),
        UpcomingFundingSchedule(at(24), at(32), at(32)),
        UpcomingFundingSchedule(at(24), at(32), at(28)),
        # Unsupported interval spacing (3h, 6h, 12h, and valid step + invalid next_step).
        UpcomingFundingSchedule(at(24), at(27), at(30)),
        UpcomingFundingSchedule(at(24), at(30), at(36)),
        UpcomingFundingSchedule(at(24), at(36), at(48)),
        UpcomingFundingSchedule(at(24), at(32), at(38)),
        # Off-hour / off-grid boundaries (including mixed-step off-grid 00Z -> 04Z -> 12Z).
        UpcomingFundingSchedule(at(24, 30 * 60), at(32, 30 * 60), at(40, 30 * 60)),
        UpcomingFundingSchedule(at(24), at(32, 60), at(40, 60)),
        UpcomingFundingSchedule(at(24), at(28), at(36)),
    ],
)
def test_stale_mismatched_or_malformed_upcoming_schedule_is_ignored(
    bad_schedule: UpcomingFundingSchedule,
) -> None:
    times = [at(22), at(23), at(24)]
    live_end = at(30, 5 * 60)
    grace = FUNDING_SETTLEMENT_PUBLICATION_GRACE
    assert (
        covers_settlements_through(
            times, live_end, publication_grace=grace, upcoming_schedule=bad_schedule
        )
        is False
    )
    assert (
        settlements_covering(
            times, live_end, publication_grace=grace, upcoming_schedule=bad_schedule
        )
        == 0
    )


def test_whole_hour_off_grid_upcoming_schedule_matching_last_settled_is_ignored() -> None:
    # 01:00Z -> 09:00Z -> 17:00Z has valid 8h/8h spacing and matches last=01:00Z,
    # but is off the 00/08/16 UTC 8h grid and must be ignored.
    times = [at(23), at(24), at(25)]
    off_grid = UpcomingFundingSchedule(at(25), at(33), at(41))
    assert (
        covers_settlements_through(
            times,
            at(30),
            publication_grace=FUNDING_SETTLEMENT_PUBLICATION_GRACE,
            upcoming_schedule=off_grid,
        )
        is False
    )


def test_upcoming_schedule_keeps_witness_coverage_when_first_widened_settlement_just_landed() -> (
    None
):
    grace = FUNDING_SETTLEMENT_PUBLICATION_GRACE
    times = [
        datetime(2026, 12, 28, 22, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 28, 23, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 29, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc),
    ]
    schedule = UpcomingFundingSchedule(
        previous_settlement=datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc),
        current_settlement=datetime(2026, 12, 29, 16, 0, tzinfo=timezone.utc),
        next_settlement=datetime(2026, 12, 30, 0, 0, tzinfo=timezone.utc),
    )
    # end = 07:56Z (just before the newly-landed 08:00Z witness row, k == len(times) - 1).
    end_before_witness = datetime(2026, 12, 29, 7, 56, tzinfo=timezone.utc)
    assert (
        covers_settlements_through(
            times, end_before_witness, publication_grace=grace, upcoming_schedule=schedule
        )
        is True
    )
    assert (
        settlements_covering(
            times, end_before_witness, publication_grace=grace, upcoming_schedule=schedule
        )
        == 4
    )


@pytest.mark.parametrize(
    ("anchor_day", "tz"),
    [
        (datetime(2026, 3, 7, tzinfo=timezone.utc), ZoneInfo("America/New_York")),
        (datetime(2026, 10, 31, tzinfo=timezone.utc), ZoneInfo("America/New_York")),
        (datetime(2026, 12, 28, tzinfo=timezone.utc), timezone(timedelta(hours=8))),
    ],
)
def test_upcoming_schedule_is_utc_invariant_across_dst_and_non_utc_offsets(
    anchor_day: datetime, tz: timezone | ZoneInfo
) -> None:
    grace = FUNDING_SETTLEMENT_PUBLICATION_GRACE
    times_utc = [
        anchor_day + timedelta(hours=22),
        anchor_day + timedelta(hours=23),
        anchor_day + timedelta(hours=24),
        anchor_day + timedelta(hours=32),
    ]
    schedule_utc = UpcomingFundingSchedule(
        previous_settlement=anchor_day + timedelta(hours=32),
        current_settlement=anchor_day + timedelta(hours=40),
        next_settlement=anchor_day + timedelta(hours=48),
    )
    end_utc = anchor_day + timedelta(hours=33, minutes=5)

    times_tz = [t.astimezone(tz) for t in times_utc]
    schedule_tz = UpcomingFundingSchedule(
        previous_settlement=schedule_utc.previous_settlement.astimezone(tz),
        current_settlement=schedule_utc.current_settlement.astimezone(tz),
        next_settlement=schedule_utc.next_settlement.astimezone(tz),
    )
    end_tz = end_utc.astimezone(tz)

    assert is_missing_settlement_gap(times_utc, 3, upcoming_schedule=schedule_utc) is False
    assert is_missing_settlement_gap(times_tz, 3, upcoming_schedule=schedule_tz) is False
    assert (
        covers_settlements_through(
            times_tz, end_tz, publication_grace=grace, upcoming_schedule=schedule_tz
        )
        is True
    )
    assert (
        settlements_covering(
            times_tz, end_tz, publication_grace=grace, upcoming_schedule=schedule_tz
        )
        == 4
    )


def test_upcoming_schedule_jitter_bounds_naive_rejection_and_historical_isolation() -> None:
    grace = FUNDING_SETTLEMENT_PUBLICATION_GRACE
    schedule = UpcomingFundingSchedule(at(24), at(32), at(40))

    # Late execution within _STAMP_JITTER (5m) matches; early or past jitter is ignored.
    assert (
        covers_settlements_through(
            [at(22), at(23), at(24, 120)],
            at(30),
            publication_grace=grace,
            upcoming_schedule=schedule,
        )
        is True
    )
    assert (
        covers_settlements_through(
            [at(22), at(23), at(24, -1)],
            at(30),
            publication_grace=grace,
            upcoming_schedule=schedule,
        )
        is False
    )
    assert (
        covers_settlements_through(
            [at(22), at(23), at(24, 301)],
            at(30),
            publication_grace=grace,
            upcoming_schedule=schedule,
        )
        is False
    )

    # Historical window where a settled row exists after end ignores upcoming_schedule completely.
    historical_with_gap = [at(22), at(23), at(24), at(40)]
    assert (
        covers_settlements_through(
            historical_with_gap, at(30), publication_grace=grace, upcoming_schedule=schedule
        )
        is False
    )
    assert (
        settlements_covering(
            historical_with_gap, at(30), publication_grace=grace, upcoming_schedule=schedule
        )
        == 0
    )

    # Backtest ledger path (no upcoming schedule) stays strictly fail-closed.
    ledger = _ledger([at(22), at(23), at(24)])
    with pytest.raises(FundingDataMissingError, match="last funding settlement"):
        ledger.charge(at(30), HELD, MARK)

    with pytest.raises(ValueError, match="timezone-aware"):
        UpcomingFundingSchedule(datetime(2026, 12, 29, 0, 0), at(32), at(40))

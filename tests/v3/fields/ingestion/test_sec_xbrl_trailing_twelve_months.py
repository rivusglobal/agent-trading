"""SEC XBRL flows are trailing twelve months built from facts filed by the stamp.

Facts are shaped like AAPL's: each 10-Q prints the year-to-date and its prior-year
comparative, the 10-K the year only, on a 52/53-week fiscal calendar.
"""

from __future__ import annotations

import logging
from datetime import date

import pytest

from rivus.adapters.sec import xbrl_job as job
from rivus.adapters.sec.types import SecFactEntry

_CFO = "NetCashProvidedByUsedInOperatingActivities"
_CFO_CONTINUING = "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"
_SHARES = "WeightedAverageNumberOfSharesOutstandingBasic"
_FLOW_TAGS = ("Revenues", _CFO, "NetIncomeLoss")
_ATTRS = ("sales_ps", "cfo_ps", "roe")


def _fact(start: str, end: str, val: float, filed: str) -> SecFactEntry:
    return {"start": start, "end": end, "val": val, "filed": filed, "form": "10-Q"}


_FY24 = ("2023-10-01", "2024-09-28")
_Q2_24 = ("2023-10-01", "2024-03-30")
_FY24_ROW = _fact(*_FY24, 390.0, "2024-11-01")
_Q1_24 = ("2023-10-01", "2023-12-30")
_Q3_24 = ("2023-10-01", "2024-06-29")
_Q1_25 = ("2024-09-29", "2024-12-28")
_Q2_25 = ("2024-09-29", "2025-03-29")
_Q3_25 = ("2024-09-29", "2025-06-28")
_FY25 = ("2024-09-29", "2025-09-27")
_Q1_26 = ("2025-09-28", "2025-12-27")


def _ten_q(
    current: tuple[str, str], value: float, prior: tuple[str, str], was: float, filed: str
) -> list[SecFactEntry]:
    return [_fact(*current, value, filed), _fact(*prior, was, filed)]


def _aapl() -> list[SecFactEntry]:
    return [
        _fact(*_Q1_24, 110.0, "2024-02-02"),
        _fact(*_Q2_24, 200.0, "2024-05-03"),
        _fact(*_Q3_24, 290.0, "2024-08-02"),
        _FY24_ROW,
        *_ten_q(_Q1_25, 124.0, _Q1_24, 110.0, "2025-01-31"),
        *_ten_q(_Q2_25, 219.0, _Q2_24, 200.0, "2025-05-02"),
        *_ten_q(_Q3_25, 313.0, _Q3_24, 290.0, "2025-08-01"),
        _fact(*_FY25, 416.0, "2025-10-31"),
        *_ten_q(_Q1_26, 144.0, _Q1_25, 124.0, "2026-01-30"),
        # lone quarters, as the income statement also prints them
        _fact("2024-12-29", "2025-03-29", 95.0, "2025-05-02"),
        _fact("2025-03-30", "2025-06-28", 94.0, "2025-08-01"),
    ]


def _facts(flows: list[SecFactEntry]) -> dict[str, list[SecFactEntry]]:
    ends = {(e["end"], e["filed"]) for e in flows}
    return {
        "ProfitLoss": [],
        **{tag: list(flows) for tag in _FLOW_TAGS},
        "StockholdersEquity": [_fact(end, end, 1000.0, filed) for end, filed in ends],
        _SHARES: [_fact(end, end, 10.0, filed) for end, filed in ends],
    }


def _without(flows: list[SecFactEntry], span: tuple[str, str]) -> list[SecFactEntry]:
    return [e for e in flows if (e["start"], e["end"]) != span]


def _record(facts: dict[str, list[SecFactEntry]], period_end: str = "2025-03-29"):
    record = job.build_period_record(facts, "us_equity:AAPL", period_end)
    assert record is not None
    return record


def _flows(record) -> tuple[float | None, ...]:
    return tuple(getattr(record, attr) for attr in _ATTRS)


def _expected(total: float):
    return pytest.approx((total / 10.0, total / 10.0, total / 1000.0))


@pytest.mark.parametrize(
    ("period_end", "total", "filed"),
    (
        ("2024-12-28", 390.0 + 124.0 - 110.0, "2025-01-31"),
        ("2025-03-29", 390.0 + 219.0 - 200.0, "2025-05-02"),
        ("2025-06-28", 390.0 + 313.0 - 290.0, "2025-08-01"),
        ("2025-09-27", 416.0, "2025-10-31"),
        ("2025-12-27", 416.0 + 144.0 - 124.0, "2026-01-30"),
    ),
)
def test_every_aapl_shaped_period_carries_twelve_months(
    period_end: str, total: float, filed: str
) -> None:
    record = _record(_facts(_aapl()), period_end)
    assert record.filing_date == date.fromisoformat(filed)
    assert _flows(record) == _expected(total)


def test_a_comparative_restated_after_the_stamp_changes_nothing() -> None:
    record = _record(_facts([*_aapl(), _fact(*_Q2_24, 150.0, "2026-05-01")]))
    assert record.filing_date == date(2025, 5, 2)
    assert _flows(record) == _expected(409.0)


def test_the_comparative_printed_with_the_current_figure_is_the_one_subtracted() -> None:
    flows = _without(_aapl(), _Q2_24)
    flows += [_fact(*_Q2_24, 200.0, "2024-05-03"), _fact(*_Q2_24, 197.0, "2025-05-02")]
    assert _flows(_record(_facts(flows))) == _expected(390.0 + 219.0 - 197.0)


def test_a_restated_comparative_refuses_the_year_still_on_the_old_basis(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    flows = _without(_aapl(), _Q2_24)
    flows += [_fact(*_Q2_24, 200.0, "2024-05-03"), _fact(*_Q2_24, 130.0, "2025-05-02")]
    record = _record(_facts(flows))
    assert _flows(record) == (None, None, None)
    assert record.book_value_ps == pytest.approx(100.0)
    assert "sec_xbrl_restated_year_refused" in caplog.messages


@pytest.mark.parametrize("missing", (_FY24, _Q2_24))
def test_an_unbuildable_flow_is_absent_and_reported_while_book_value_stays(
    missing: tuple[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    [record] = job._records_for_instrument(
        _facts(_without(_aapl(), missing)), "AAPL", date(2025, 3, 29), date(2025, 3, 29)
    )
    assert _flows(record) == (None, None, None)
    assert record.book_value_ps == pytest.approx(100.0)
    [warning] = [r for r in caplog.records if r.message == "sec_xbrl_latest_period_incomplete"]
    assert warning.__dict__["absent"] == ["cfo_ps", "roe", "sales_ps"]


def test_a_complete_latest_period_raises_no_warning(caplog: pytest.LogCaptureFixture) -> None:
    # fiscal 2024's quarters have no prior year here: older gaps are not the warning's business.
    job._records_for_instrument(_facts(_aapl()), "AAPL", date(2024, 1, 1), date(2025, 12, 31))
    assert "sec_xbrl_latest_period_incomplete" not in caplog.messages


@pytest.mark.parametrize(
    ("year_filed", "current_filed", "stamp"),
    (("2025-06-15", "2025-05-02", "2025-06-15"), ("2024-11-01", "2025-07-01", "2025-07-01")),
)
def test_the_stamp_is_the_later_of_the_year_and_the_current_filing(
    year_filed: str, current_filed: str, stamp: str
) -> None:
    flows = [
        _fact(*_FY24, 390.0, year_filed),
        _fact(*_Q2_24, 200.0, "2024-05-03"),
        *_ten_q(_Q2_25, 219.0, _Q2_24, 200.0, current_filed),
    ]
    record = _record(_facts(flows))
    assert record.filing_date == date.fromisoformat(stamp)
    assert _flows(record) == _expected(409.0)


def test_a_late_flow_does_not_delay_book_value() -> None:
    flows = _without(_aapl(), _FY24) + [_fact(*_FY24, 390.0, "2025-06-15")]
    first, later = job._records_for_instrument(
        _facts(flows), "AAPL", date(2025, 3, 29), date(2025, 3, 29)
    )
    assert (first.filing_date, first.book_value_ps, first.sales_ps) == (
        date(2025, 5, 2),
        pytest.approx(100.0),
        None,
    )
    assert (later.filing_date, later.sales_ps) == (date(2025, 6, 15), pytest.approx(40.9))


@pytest.mark.parametrize("newer_filed", ("2025-09-01", "2025-09-15"))
def test_an_older_period_completed_late_is_never_shown_over_a_newer_one(newer_filed: str) -> None:
    flows = _without(_aapl(), _FY24) + [_fact(*_FY24, 390.0, "2025-09-15")]
    flows += [_fact(*_FY25, 416.0, newer_filed)]
    records = job._records_for_instrument(
        _facts(flows), "AAPL", date(2025, 3, 29), date(2025, 9, 27)
    )
    shown = [(r.filing_date, r.sales_ps) for r in records if r.sales_ps is not None]
    assert shown == [(date.fromisoformat(newer_filed), pytest.approx(41.6))]


def test_an_older_period_never_fills_a_newer_ones_gap_on_its_filing_date() -> None:
    facts = _facts(_aapl())
    late_year = _fact(*_FY24, 390.0, "2025-05-02")
    facts["Revenues"] = _without(_without(_aapl(), _FY24), _Q2_25) + [late_year]
    records = job._records_for_instrument(facts, "AAPL", date(2024, 12, 28), date(2025, 3, 29))
    assert [r.sales_ps for r in records if r.filing_date == date(2025, 5, 2)] == [None]


@pytest.mark.parametrize(
    ("interim_tag", "year_tag"), ((_CFO_CONTINUING, _CFO), (_CFO, _CFO_CONTINUING))
)
def test_the_year_may_sit_under_the_alternate_tag(interim_tag: str, year_tag: str) -> None:
    facts = _facts(_aapl())
    facts[interim_tag] = _without(_aapl(), _FY24)
    facts[year_tag] = [_FY24_ROW]
    assert _record(facts).cfo_ps == pytest.approx(40.9)


def test_tags_a_filing_reports_differently_are_not_bridged() -> None:
    facts = _facts(_aapl())
    facts[_CFO] = _without(_aapl(), _FY24)
    facts[_CFO_CONTINUING] = [
        _fact(*_FY24, 999.0, "2024-11-01"),
        _fact(*_Q2_25, 500.0, "2025-05-02"),
    ]
    assert _record(facts).cfo_ps is None


@pytest.mark.parametrize(
    ("year", "current", "prior", "builds"),
    (
        # 53-week year, and a year-to-date a week longer than its comparative
        (
            ("2023-09-30", "2024-10-05"),
            ("2024-10-06", "2025-04-05"),
            ("2023-09-30", "2024-03-30"),
            True,
        ),
        (_FY24, ("2024-09-29", "2025-04-05"), _Q2_24, True),
        # next year starts a few days after the year ends
        (_FY24, ("2024-10-03", "2025-04-03"), _Q2_24, True),
        # a 320-day or 450-day span is not a year
        (("2023-11-13", "2024-09-28"), _Q2_25, ("2023-11-13", "2024-05-12"), False),
        (("2023-07-06", "2024-09-28"), _Q2_25, ("2023-07-06", "2024-01-03"), False),
        # a gap of weeks, or a comparative of another length, is not the same calendar
        (_FY24, ("2024-10-19", "2025-04-19"), _Q2_24, False),
        (_FY24, _Q2_25, ("2023-10-01", "2024-02-29"), False),
    ),
)
def test_calendar_limits(
    year: tuple[str, str], current: tuple[str, str], prior: tuple[str, str], builds: bool
) -> None:
    flows = [_fact(*year, 390.0, "2024-11-01"), *_ten_q(current, 219.0, prior, 200.0, "2025-05-02")]
    sales = _record(_facts(flows), current[1]).sales_ps
    assert sales == (pytest.approx(40.9) if builds else None)


def test_the_earliest_buildable_total_wins_across_tags_and_within_one() -> None:
    facts = _facts(_aapl())
    facts["SalesRevenueNet"] = [_fact("2024-03-31", "2025-03-29", 500.0, "2025-05-02")]
    facts["Revenues"] = _without(_aapl(), _Q2_25) + [
        *_ten_q(_Q2_25, 219.0, _Q2_24, 200.0, "2026-05-01")
    ]
    assert _record(facts).sales_ps == pytest.approx(50.0)
    flows = _without(_aapl(), _FY24) + [
        _fact(*_FY24, 390.0, "2025-09-01"),
        _fact("2024-03-31", "2025-03-29", 700.0, "2025-06-01"),
    ]
    assert _record(_facts(flows)).sales_ps == pytest.approx(70.0)


def test_a_comparative_dated_a_day_off_cannot_dodge_the_restatement_refusal() -> None:
    restated = ("2023-10-02", _Q2_24[1])
    flows = _without(_aapl(), _Q2_24) + [_fact(*_Q2_24, 200.0, "2024-05-03")]
    flows += [_fact(*restated, 130.0, "2025-05-02")]
    assert _record(_facts(flows)).sales_ps is None


def test_a_small_correction_relative_to_the_year_is_one_basis() -> None:
    flows = _without(_aapl(), _Q2_24)
    flows += [_fact(*_Q2_24, 1.0, "2024-05-03"), _fact(*_Q2_24, 3.0, "2025-05-02")]
    assert _record(_facts(flows)).sales_ps == pytest.approx((390.0 + 219.0 - 3.0) / 10.0)


def test_a_comparative_first_printed_under_a_new_tag_is_checked_against_the_old_one() -> None:
    facts = _facts(_aapl())
    facts["Revenues"] = [_FY24_ROW, *_ten_q(_Q2_25, 219.0, _Q2_24, 130.0, "2025-05-02")]
    facts["SalesRevenueNet"] = [_fact(*_Q2_24, 200.0, "2024-05-03")]
    assert _record(facts).sales_ps is None


@pytest.mark.parametrize(
    ("evidence", "sales"),
    (
        ([], None),
        ([_fact(*_Q1_24, 110.0, "2024-02-02")], 40.9),
        ([_fact(*_Q1_24, 95.0, "2024-02-02")], None),
        ([_fact(*_Q1_24, 110.0, "2026-02-02")], None),
    ),
)
def test_a_revenue_year_is_borrowed_only_from_a_tag_seen_to_be_the_same_figure(
    evidence: list[SecFactEntry], sales: float | None
) -> None:
    facts = _facts(_aapl())
    facts["Revenues"] = _without(_aapl(), _FY24)
    facts["RevenueFromContractWithCustomerExcludingAssessedTax"] = [_FY24_ROW, *evidence]
    assert _record(facts).sales_ps == (sales and pytest.approx(sales))


@pytest.mark.parametrize(
    ("late_tag", "late_fields"),
    (
        (_SHARES, ["book_value_ps", "cfo_ps", "sales_ps"]),
        ("StockholdersEquity", ["book_value_ps", "roe"]),
    ),
)
def test_a_value_is_stamped_no_earlier_than_any_of_its_inputs(
    late_tag: str, late_fields: list[str]
) -> None:
    facts = _facts(_aapl())
    facts[late_tag] = [_fact(_Q2_25[1], _Q2_25[1], facts[late_tag][0]["val"], "2025-06-01")]
    records = job._records_for_instrument(facts, "AAPL", date(2025, 3, 29), date(2025, 3, 29))
    fields = ("book_value_ps", "cfo_ps", "roe", "sales_ps")
    stamped = {f: r.filing_date for r in records for f in fields if getattr(r, f) is not None}
    assert stamped == {
        f: date(2025, 6, 1) if f in late_fields else date(2025, 5, 2) for f in fields
    }

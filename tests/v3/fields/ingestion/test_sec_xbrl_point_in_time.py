"""SEC XBRL: a period is stamped when first available; wrong share counts are refused."""

from __future__ import annotations

from datetime import date
from typing import cast

import pytest

from rivus.adapters.sec import xbrl_job as job
from rivus.adapters.sec.types import SecCompanyFacts, SecFactEntry

_END = "2016-03-31"
_ORIGINAL = "2016-04-28"
_LATER = "2017-02-16"


def _fact(val: float, filed: str) -> SecFactEntry:
    return {"start": "2015-04-01", "end": _END, "val": val, "filed": filed, "form": "10-Q"}


def _facts(**tags: list[SecFactEntry]) -> dict[str, list[SecFactEntry]]:
    base = {
        "NetIncomeLoss": [_fact(100.0, _ORIGINAL)],
        "StockholdersEquity": [_fact(1000.0, _ORIGINAL)],
        "Revenues": [_fact(700.0, _ORIGINAL)],
        "NetCashProvidedByUsedInOperatingActivities": [_fact(300.0, _ORIGINAL)],
        "WeightedAverageNumberOfSharesOutstandingBasic": [_fact(10.0, _ORIGINAL)],
    }
    return {**base, **tags}


def test_alternate_tag_in_the_original_filing_beats_a_primary_tag_filed_later() -> None:
    facts = _facts(
        NetCashProvidedByUsedInOperatingActivities=[_fact(999.0, _LATER)],
        NetCashProvidedByUsedInOperatingActivitiesContinuingOperations=[_fact(300.0, _ORIGINAL)],
    )
    record = job.build_period_record(facts, "us_equity:T", _END)
    assert record is not None
    assert record.filing_date == date.fromisoformat(_ORIGINAL)
    assert record.cfo_ps == pytest.approx(30.0)


def test_earnings_basis_available_first_wins_over_the_preferred_basis_filed_later() -> None:
    facts = _facts(
        NetIncomeLoss=[_fact(100.0, _LATER)],
        ProfitLoss=[_fact(150.0, _ORIGINAL)],
        StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest=[
            _fact(2000.0, _ORIGINAL)
        ],
    )
    record = job.build_period_record(facts, "us_equity:T", _END)
    assert record is not None
    assert record.filing_date == date.fromisoformat(_ORIGINAL)
    assert record.roe == pytest.approx(0.075)


def test_a_restatement_does_not_move_or_change_the_first_filed_record() -> None:
    facts = _facts(Revenues=[_fact(700.0, _ORIGINAL), _fact(650.0, _LATER)])
    record = job.build_period_record(facts, "us_equity:T", _END)
    assert record is not None
    assert (record.filing_date, record.sales_ps) == (date.fromisoformat(_ORIGINAL), 70.0)


_SHARES = "WeightedAverageNumberOfSharesOutstandingBasic"
_ISSUED = "WeightedAverageNumberOfSharesIssuedBasic"
_COVER = "EntityCommonStockSharesOutstanding"


@pytest.mark.parametrize(
    "references",
    (
        {_COVER: [_fact(6000.0, _ORIGINAL)]},
        {_SHARES: [{**_fact(6000.0, "2015-04-30"), "end": "2015-03-31"}]},
    ),
)
def test_a_wrong_scale_share_count_filed_first_is_refused_and_reported(
    references: dict[str, list[SecFactEntry]], caplog: pytest.LogCaptureFixture
) -> None:
    primary = [*references.get(_SHARES, []), _fact(5900.0, _LATER)]
    tags = {**references, _SHARES: primary, _ISSUED: [_fact(0.0059, _ORIGINAL)]}
    facts = {**_facts(), **tags}
    record = job.build_period_record(facts, "us_equity:T", _END)
    assert record is not None
    assert record.filing_date == date.fromisoformat(_LATER)
    assert record.book_value_ps == pytest.approx(1000.0 / 5900.0)
    assert "sec_xbrl_share_count_refused" in caplog.messages


def test_a_period_with_only_an_implausible_share_count_stores_no_per_share_value() -> None:
    facts = _facts(**{_SHARES: [_fact(7.0, _ORIGINAL)], _COVER: [_fact(1.4e9, _ORIGINAL)]})
    record = job.build_period_record(facts, "us_equity:MDT", _END)
    assert record is not None
    assert (record.book_value_ps, record.cfo_ps, record.sales_ps) == (None, None, None)
    assert record.roe == pytest.approx(0.1)


def test_one_wrong_reference_does_not_refuse_a_count_the_other_confirms() -> None:
    earlier: SecFactEntry = {**_fact(11.0, "2015-04-30"), "end": "2015-03-31"}
    facts = _facts(
        **{_SHARES: [earlier, _fact(10.0, _ORIGINAL)], _COVER: [_fact(10000.0, "2015-04-30")]}
    )
    record = job.build_period_record(facts, "us_equity:T", _END)
    assert record is not None and record.book_value_ps == pytest.approx(100.0)


def test_the_filing_s_own_cover_page_outweighs_a_shell_s_earlier_counts() -> None:
    shell: SecFactEntry = {**_fact(7.0, "2015-04-30"), "end": "2015-03-31"}
    facts = _facts(**{_SHARES: [shell, _fact(7.0, _ORIGINAL)], _COVER: [_fact(1.4e9, _ORIGINAL)]})
    record = job.build_period_record(facts, "us_equity:MDT", _END)
    assert record is None or record.book_value_ps is None


@pytest.mark.parametrize(
    ("shares", "covers", "stored"),
    (
        (5e9, ((1e8, "2015-04-30"),), True),  # 50x off: a real change
        (5e9, ((1e7, "2015-04-30"),), False),  # 500x off: a unit error
        (5e6, ((5e9, _LATER),), True),  # not yet public: never consulted
        (5e6, ((1e6, "2014-04-30"), (5e9, "2015-04-30")), False),  # the latest cover page
        (0.0, (), False),
    ),
)
def test_share_scale_limits(
    shares: float, covers: tuple[tuple[float, str], ...], stored: bool
) -> None:
    facts = _facts(**{_SHARES: [_fact(shares, _ORIGINAL)], _COVER: [_fact(*c) for c in covers]})
    record = job.build_period_record(facts, "us_equity:T", _END)
    assert (record is not None and record.book_value_ps is not None) is stored


def test_cover_page_counts_are_read_from_the_dei_taxonomy() -> None:
    entry = _fact(5.0, _ORIGINAL)
    companyfacts = {"facts": {"dei": {_COVER: {"units": {"shares": [entry]}}}}}
    assert job.filter_us_gaap_facts(cast(SecCompanyFacts, companyfacts))[_COVER] == [entry]


def test_basis_is_chosen_by_when_both_of_its_facts_are_available() -> None:
    nci = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
    facts = _facts(
        StockholdersEquity=[_fact(1000.0, _LATER)],
        ProfitLoss=[_fact(150.0, "2016-05-30")],
        **{nci: [_fact(2000.0, "2016-05-30")]},
    )
    record = job.build_period_record(facts, "us_equity:T", _END)
    assert record is not None
    assert (record.filing_date, record.roe) == (date(2016, 5, 30), pytest.approx(0.075))

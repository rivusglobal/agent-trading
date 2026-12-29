"""Book value is dated by the first filing that reported equity, under either equity tag."""

from datetime import date

from rivus.adapters.sec import xbrl_job
from rivus.adapters.sec.types import SecFactEntry

_END = "2025-03-31"


def _fact(value: float, filed: str) -> SecFactEntry:
    return {"end": _END, "val": value, "filed": filed, "form": "10-Q"}


def test_equity_first_filed_under_the_alternate_tag_is_not_delayed_by_the_primary() -> None:
    primary, alternate = xbrl_job._EQUITY_TAGS[:2]
    facts = {
        xbrl_job._SHARES_TAGS[0]: [_fact(100.0, "2025-05-01")],
        primary: [_fact(900.0, "2025-08-01")],
        alternate: [_fact(500.0, "2025-05-01")],
    }

    record = xbrl_job.build_period_record(facts, "us_equity:AAA", _END)

    assert record is not None
    assert (record.book_value_ps, record.filing_date) == (5.0, date(2025, 5, 1))

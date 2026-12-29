"""Which restated comparatives still share the 10-K's basis, on MIDD's and BAC's filed revenue.

Figures are $ millions from SEC companyfacts; every filer is given 10 shares.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import cast

import pytest

from rivus.adapters.sec import xbrl_job
from rivus.adapters.sec import xbrl_new_method as job
from rivus.adapters.sec.types import SecCompanyFacts, SecFactEntry

_REV = "Revenues"
_SHARES = "WeightedAverageNumberOfSharesOutstandingBasic"
_Row = tuple[str, str, float, str]

# Row order: period start, period end, amount, filing date.
_MIDD: tuple[_Row, ...] = (
    ("2023-12-31", "2024-03-30", 926.926, "2024-05-09"),
    ("2023-12-31", "2024-06-29", 1918.472, "2024-08-08"),
    ("2023-12-31", "2024-09-28", 2861.281, "2024-11-07"),
    ("2023-12-31", "2024-12-28", 3875.162, "2025-02-26"),
    ("2023-12-31", "2024-03-30", 926.926, "2025-05-08"),
    ("2024-12-29", "2025-03-29", 906.627, "2025-05-08"),
    ("2023-12-31", "2024-06-29", 1918.472, "2025-08-07"),
    ("2024-12-29", "2025-06-28", 1884.486, "2025-08-07"),
    ("2023-12-31", "2024-09-28", 2861.281, "2025-11-06"),
    ("2024-12-29", "2025-09-27", 2866.617, "2025-11-06"),
    ("2023-12-31", "2024-12-28", 3150.239, "2026-03-04"),
    ("2024-12-29", "2026-01-03", 3201.202, "2026-03-04"),
    ("2024-12-29", "2025-03-29", 730.623, "2026-03-04"),
    ("2025-03-30", "2025-06-28", 796.799, "2026-03-04"),
    ("2025-06-29", "2025-09-27", 807.355, "2026-03-04"),
    ("2025-09-28", "2026-01-03", 866.425, "2026-03-04"),
    ("2024-12-29", "2025-03-29", 730.623, "2026-05-14"),
    ("2026-01-04", "2026-04-04", 839.908, "2026-05-14"),
    ("2024-12-29", "2025-06-28", 1527.422, "2026-08-13"),
    ("2026-01-04", "2026-07-04", 1715.457, "2026-08-13"),
    ("2024-12-29", "2025-09-27", 1749.323, "2026-11-12"),
    ("2026-01-04", "2026-10-03", 1898.724, "2026-11-12"),
)
_BAC: tuple[_Row, ...] = (
    ("2024-01-01", "2024-09-30", 76540.0, "2024-10-29"),
    ("2024-01-01", "2024-12-31", 101887.0, "2025-02-25"),
    ("2024-01-01", "2024-09-30", 76540.0, "2025-10-31"),
    ("2025-01-01", "2025-09-30", 81917.0, "2025-10-31"),
    ("2024-01-01", "2024-12-31", 105856.0, "2026-02-25"),
    ("2025-01-01", "2025-12-31", 113097.0, "2026-02-25"),
    ("2025-01-01", "2025-09-30", 84730.0, "2026-10-30"),
    ("2026-01-01", "2026-09-30", 91788.0, "2026-10-30"),
)
_TEN_K_FILED = {"2025-02-25", "2025-02-26", "2026-02-25", "2026-03-04"}


def _facts(rows: tuple[_Row, ...], revenue_tag: str = _REV) -> dict[str, list[SecFactEntry]]:
    def entry(start: str, end: str, val: float, filed: str) -> dict[str, object]:
        form = "10-K" if filed in _TEN_K_FILED else "10-Q"
        return {"start": start, "end": end, "val": val, "filed": filed, "form": form}

    period_ends = {filed: end for _, end, _, filed in sorted(rows, key=lambda r: r[1])}
    us_gaap = {
        revenue_tag: {"units": {"USD": [entry(*row) for row in rows]}},
        _SHARES: {
            "units": {
                "shares": [entry(end, end, 10.0, filed) for filed, end in period_ends.items()]
            }
        },
    }
    return job.filter_us_gaap_facts(cast(SecCompanyFacts, {"facts": {"us-gaap": us_gaap}}))


def _sales(rows: tuple[_Row, ...], period_end: str) -> float | None:
    record = job.build_period_record(_facts(rows), "X", period_end)
    assert record is not None
    return record.sales_ps


def _without(rows: tuple[_Row, ...], filed: str, *ends: str) -> tuple[_Row, ...]:
    return tuple(r for r in rows if not (r[3] == filed and r[1] in ends))


@pytest.mark.parametrize(
    ("period_end", "total"),
    (
        ("2026-04-04", 3201.202 + 839.908 - 730.623),
        ("2026-07-04", 3201.202 + 1715.457 - 1527.422),
    ),
)
def test_quarters_restated_in_the_10k_are_the_basis_of_the_next_year(
    period_end: str, total: float
) -> None:
    assert _sales(_MIDD, period_end) == pytest.approx(total / 10.0)


_MIDD_10K_QUARTERS = ("2025-03-29", "2025-06-28", "2025-09-27")


@pytest.mark.parametrize(
    "rows",
    (_MIDD, _without(_MIDD, "2026-03-04", *_MIDD_10K_QUARTERS)),
    ids=("with-10k-quarters", "without"),
)
def test_a_restatement_after_the_10k_stays_refused(rows: tuple[_Row, ...]) -> None:
    assert _sales(rows, "2026-10-03") is None


def test_a_comparative_moved_as_the_10k_restated_the_year_before_is_accepted() -> None:
    assert _sales(_BAC, "2026-09-30") == pytest.approx((113097.0 + 91788.0 - 84730.0) / 10.0)


@pytest.mark.parametrize(
    "rows",
    (
        # the 10-K never restated the year before
        _without(_BAC, "2026-02-25", "2024-12-31"),
        # the old 10-Q had already restated its own year-earlier figure
        (
            *_without(_BAC, "2025-10-31", "2024-09-30"),
            ("2024-01-01", "2024-09-30", 70000.0, "2025-10-31"),
        ),
        # the comparative moved further than the 10-K's restatement explains
        (
            *_without(_BAC, "2026-10-30", "2025-09-30"),
            ("2025-01-01", "2025-09-30", 62000.0, "2026-10-30"),
        ),
    ),
    ids=("year-not-restated", "old-10q-already-restated", "moved-differently"),
)
def test_without_that_proof_the_year_stays_refused(rows: tuple[_Row, ...]) -> None:
    assert _sales(rows, "2026-09-30") is None


@pytest.mark.parametrize(("rows", "period_end"), ((_MIDD, "2026-07-04"), (_BAC, "2026-09-30")))
def test_a_total_uses_nothing_filed_after_its_stamp(
    rows: tuple[_Row, ...], period_end: str
) -> None:
    record = job.build_period_record(_facts(rows), "X", period_end)
    assert record is not None and record.sales_ps is not None
    public = tuple(r for r in rows if date.fromisoformat(r[3]) <= record.filing_date)
    assert job.build_period_record(_facts(public), "X", period_end) == record
    day_before = record.filing_date - timedelta(days=1)
    earlier = tuple(r for r in rows if date.fromisoformat(r[3]) <= day_before)
    assert job.build_period_record(_facts(earlier), "X", period_end) is None


def test_restated_quarters_in_a_10k_are_never_periods_of_their_own() -> None:
    records = job._records_for_instrument(_facts(_MIDD), "X", date(2025, 1, 1), date(2026, 12, 31))
    stamped = {(r.fiscal_period_end.isoformat(), r.filing_date.isoformat()) for r in records}
    assert not {(end, "2026-03-04") for end in _MIDD_10K_QUARTERS} & stamped


def test_regulated_and_unregulated_operating_revenue_is_revenue() -> None:
    year = (("2025-01-01", "2025-12-31", 2478.3, "2026-02-25"),)
    facts = _facts(year, "RegulatedAndUnregulatedOperatingRevenue")
    record = job.build_period_record(facts, "X", "2025-12-31")
    assert record is not None
    assert record.sales_ps == pytest.approx(247.83)


def test_the_method_in_use_still_refuses_the_restated_year_the_next_one_accepts() -> None:
    new = _facts(_BAC)
    old = {tag: es for tag, es in new.items() if not tag.endswith(job._RESTATED_SUFFIX)}
    values = [
        None if r is None else r.sales_ps
        for r in (
            xbrl_job.build_period_record(old, "X", "2026-09-30"),
            job.build_period_record(new, "X", "2026-09-30"),
        )
    ]
    assert values == [None, pytest.approx((113097.0 + 91788.0 - 84730.0) / 10.0)]

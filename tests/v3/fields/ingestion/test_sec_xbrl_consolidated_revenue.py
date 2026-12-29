"""Sales per share comes only from the consolidated revenue a filing states for its own periods.

The facts are SEC companyfacts as recorded, trimmed to the tags the job reads and to the
filings of the one (EMR: two) years before each period's filing.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from rivus.adapters.sec import xbrl_job as job
from rivus.adapters.sec.types import SecCompanyFacts, SecFactEntry, SecTagFacts
from rivus.adapters.sec.xbrl_fundamentals import (
    extract_fundamental_periods,
    filter_fundamental_facts,
)
from rivus.core.market_data.fields.ingestion.sec.types import FundamentalPeriodType

_RECORDED = json.loads((Path(__file__).parent / "sec_companyfacts_revenue.json").read_text())


def _sales_ps(ticker: str, period_end: str, filed: str) -> float | None:
    facts = job.filter_us_gaap_facts(_RECORDED[ticker])
    end = date.fromisoformat(period_end)
    records = job._records_for_instrument(facts, ticker, end, end)
    (record,) = [r for r in records if r.filing_date == date.fromisoformat(filed)]
    return record.sales_ps


@pytest.mark.parametrize(
    ("ticker", "period_end", "filed", "revenue", "shares"),
    (
        # The 10-K also prints a joint-venture "Revenues" of 2,189.2M for the year.
        ("GIS", "2021-05-30", "2021-06-30", 18_127_000_000, 614_100_000),
        # A segment "Revenues" of 29,400M.
        ("PG", "2014-06-30", "2014-08-08", 83_062_000_000, 2_719_800_000),
        # A zero "Revenues" line.
        ("ETN", "2015-12-31", "2016-02-24", 20_855_000_000, 465_500_000),
    ),
)
def test_a_smaller_revenue_figure_in_the_same_filing_is_not_the_consolidated_one(
    ticker: str, period_end: str, filed: str, revenue: float, shares: float
) -> None:
    assert _sales_ps(ticker, period_end, filed) == pytest.approx(revenue / shares)


@pytest.mark.parametrize(
    ("ticker", "period_type", "period_end", "revenue"),
    (
        ("GIS", "annual", "2021-05-30", 18_127_000_000),  # beside a joint venture's 2,189.2M
        ("PG", "annual", "2014-06-30", 83_062_000_000),  # beside a segment's 29,400M
        ("ETN", "annual", "2015-12-31", 20_855_000_000),  # beside a zero line
        ("ETN", "quarterly", "2015-12-31", 5_057_000_000),  # year less nine months
        ("TAP", "annual", "2025-12-31", 11_140_800_000),  # not the larger gross sales
        ("PM", "annual", "2019-12-31", 29_805_000_000),  # not the larger gross sales
    ),
)
def test_fundamental_revenue_is_the_consolidated_net_total(
    ticker: str, period_type: str, period_end: str, revenue: float
) -> None:
    end = date.fromisoformat(period_end)
    periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(_RECORDED[ticker]), ticker, end, end
    )
    (period,) = [p for p in periods if p.period_type is FundamentalPeriodType(period_type)]
    assert period.revenue == pytest.approx(revenue)


def test_a_year_off_the_filing_calendar_is_never_the_trailing_year() -> None:
    # The Q3 FY2023 10-Q (to 2023-06-30) also prints an acquiree's calendar-2022 "Revenues"
    # of 1,660M; it is neither Emerson's year nor a period of that filing.
    assert _sales_ps("EMR", "2023-06-30", "2023-08-02") is None


@pytest.mark.parametrize(
    ("ticker", "period_end", "filed", "net_revenue", "shares"),
    (
        # Gross sales of 13,040.3M sit under the EXCLUDING-assessed-tax tag, net under INCLUDING.
        ("TAP", "2025-12-31", "2026-02-18", 11_140_800_000, 199_100_000),
        # The tags the right way round: 29,805M net, 77,921M with excise.
        ("PM", "2019-12-31", "2020-02-07", 29_805_000_000, 1_555_000_000),
    ),
)
def test_sales_are_net_of_excise_whichever_tag_the_filer_used(
    ticker: str, period_end: str, filed: str, net_revenue: float, shares: float
) -> None:
    assert _sales_ps(ticker, period_end, filed) == pytest.approx(net_revenue / shares)


_NET = "RevenueFromContractWithCustomerExcludingAssessedTax"
_GROSS = "RevenueFromContractWithCustomerIncludingAssessedTax"


def _filtered_year(reported: dict[str, tuple[float, ...]]) -> dict[str, list[float]]:
    def tag_facts(values: tuple[float, ...]) -> SecTagFacts:
        entries: list[SecFactEntry] = [
            {
                "start": "2022-01-01",
                "end": "2022-12-31",
                "val": val,
                "filed": "2023-02-10",
                "form": "10-K",
            }
            for val in values
        ]
        return {"units": {"USD": entries}}

    us_gaap = {tag: tag_facts(values) for tag, values in reported.items()}
    facts = job.filter_us_gaap_facts({"facts": {"us-gaap": us_gaap}})
    return {tag: [e["val"] for e in facts[tag]] for tag in reported}


@pytest.mark.parametrize(
    ("reported", "kept"),
    (
        ({_NET: (31.0,), _GROSS: (80.0,)}, {_NET: [31.0], _GROSS: [80.0]}),
        ({_GROSS: (30.0, 100.0)}, {_GROSS: [100.0]}),
    ),
)
def test_tax_inclusive_revenue_is_ranked_only_against_itself(
    reported: dict[str, tuple[float, ...]], kept: dict[str, list[float]]
) -> None:
    assert _filtered_year(reported) == kept


def test_a_revenue_fact_without_a_start_is_dropped_and_named_not_a_stop(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # ALNY's shape: one 10-K revenue entry carries only an ``end``, beside the filed year.
    year: SecFactEntry = {
        "start": "2023-01-01",
        "end": "2023-12-31",
        "val": 1_000.0,
        "filed": "2024-02-20",
        "form": "10-K",
    }
    pointlike: SecFactEntry = {
        "end": "2023-12-31",
        "val": 7.0,
        "filed": "2024-02-20",
        "form": "10-K",
    }
    companyfacts: SecCompanyFacts = {
        "facts": {"us-gaap": {_NET: {"units": {"USD": [year, pointlike]}}}}
    }
    with caplog.at_level("WARNING"):
        facts = job.filter_us_gaap_facts(companyfacts)
    assert [e["val"] for e in facts[_NET]] == [1_000.0]
    assert [r.getMessage() for r in caplog.records] == ["sec_xbrl_flow_fact_without_start_dropped"]

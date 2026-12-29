"""macro_release: publisher parsing, first-print rules, trend surprise and the job."""

from __future__ import annotations

import io
import socket
import ssl
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from http.client import HTTPResponse
from pathlib import Path
from typing import cast
from zipfile import ZipFile

import openpyxl
import pytest
import requests
from hypothesis import given
from hypothesis import strategies as st
from numpy.testing import assert_allclose
from urllib3.connectionpool import HTTPConnectionPool
from urllib3.exceptions import ReadTimeoutError

from rivus.adapters.macro import job
from rivus.adapters.macro.bea import fetch_pce, parse_gdp_release, parse_pce_release
from rivus.adapters.macro.bls import (
    fetch_cpi,
    parse_cpi_release,
    parse_payrolls_release,
    parse_ppi_release,
)
from rivus.adapters.macro.census import fetch_retail_sales, release_days
from rivus.adapters.macro.constant import (
    CENSUS_RELEASE_DATES_URL,
    MACRO_ACTUAL,
    MACRO_CPI_INSTRUMENT,
    MACRO_FOMC_INSTRUMENT,
    MACRO_GDP_INSTRUMENT,
    MACRO_IS_UNSCHEDULED,
    MACRO_PCE_INSTRUMENT,
)
from rivus.adapters.macro.fomc_calendar import fomc_meetings
from rivus.adapters.macro.http import publisher_get
from rivus.adapters.macro.job import MacroReleasePorts, run_bls_source, run_macro_release_job
from rivus.adapters.macro.releases import surprise_z
from rivus.adapters.macro.source import (
    BLS_SOURCE,
    SOURCE,
    macro_release_field_definitions,
)
from rivus.adapters.macro.types import FirstPrint, HttpGet, HttpPage
from rivus.core.infra.storage.store import StorageBackend
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import FieldSeriesWriteMode
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionPorts,
    IngestionRequest,
    SharedClientPool,
)
from rivus.core.market_data.fields.ingestion.source_registry import index_ingestion_sources
from rivus.core.market_data.fields.types import CarryRoute
from tests.v3.fields.ingestion.conftest import InMemoryCatalogBackend

UTC = timezone.utc


def _gdp_page(embargo: str, verb: str, quarter: str) -> str:
    return (
        f"<p>EMBARGOED UNTIL RELEASE AT {embargo}</p><p>Real gross domestic product (GDP) "
        f"{verb} at an annual rate of 1.4 percent in the {quarter} quarter</p>"
    )


@pytest.mark.parametrize(
    ("embargo", "quarter", "verb", "expected"),
    [
        (
            "8:30 a.m. EST, Friday, February 20, 2026",
            "fourth",
            "increased",
            FirstPrint(datetime(2026, 2, 20, 13, 30, tzinfo=UTC), date(2025, 10, 1), 1.4),
        ),
        (
            "8:30 A.M. EDT, THURSDAY, JULY 30, 2020",
            "second",
            "decreased",
            FirstPrint(datetime(2020, 7, 30, 12, 30, tzinfo=UTC), date(2020, 4, 1), -1.4),
        ),
    ],
)
def test_gdp_release_states_its_quarter_sign_and_embargo_instant(
    embargo: str, quarter: str, verb: str, expected: FirstPrint
) -> None:
    assert parse_gdp_release(_gdp_page(embargo, verb, quarter), "url") == expected


def _pce_page(title: str, sentence: str) -> str:
    return (
        f"<title>{title} | BEA</title>EMBARGOED UNTIL RELEASE AT 10:00 A.M. EST, "
        f"Friday, December 20, 2019 {sentence}"
    )


@pytest.mark.parametrize(
    ("sentence", "actual"),
    [
        ("The PCE price index increased 0.2 percent.", 0.2),
        ("The price index for PCE decreased 0.5 percent, compared", -0.5),
        ("The PCE price index increased less than 0.1 percent.", 0.0),
        ("The PCE price index was unchanged from June.", 0.0),
        (
            "PCE price index increased 1.3 percent from January a year ago. "
            "The PCE price index increased 0.4 percent.",
            0.4,
        ),
        ("From the preceding month, the PCE price index for May increased 0.1 percent", 0.1),
    ],
)
def test_pce_release_takes_the_month_on_month_change(sentence: str, actual: float) -> None:
    release = parse_pce_release(_pce_page("Personal Income and Outlays, May 2019", sentence), "u")
    assert release.actual == actual


@pytest.mark.parametrize(
    ("title", "ref"),
    [
        ("Personal Income and Outlays: June 2019", date(2019, 6, 1)),
        ("Personal Income and Outlays, October and November 2025", date(2025, 11, 1)),
        ("Personal Income, February 2019; Personal Outlays, January 2019", date(2019, 1, 1)),
    ],
)
def test_pce_release_describes_its_outlays_month(title: str, ref: date) -> None:
    page = _pce_page(title, "The PCE price index increased 0.2 percent.")
    assert parse_pce_release(page, "u").ref_period == ref


def test_unrecognised_release_wording_fails_with_its_url() -> None:
    with pytest.raises(ValueError, match="https://x"):
        parse_gdp_release("<p>Output rose.</p>", "https://x")


def test_bea_walk_reads_only_outlays_releases_from_the_requested_year_up_to_now() -> None:
    listing = "".join(
        f'<a href="/news/{year}/{slug}">'
        for year, slug in (
            (2019, "personal-income-and-outlays-may-2019"),
            (2019, "personal-income-and-outlays-data-update"),
            (2016, "personal-income-and-outlays-may-2016"),
        )
    )
    release = _pce_page("Personal Income and Outlays, May 2019", "PCE price index had no change")

    def get(url: str) -> HttpPage:
        assert "2016" not in url and "data-update" not in url
        return HttpPage((listing if "archive" in url else release).encode(), None)

    assert len(fetch_pce(date(2018, 1, 1), datetime(2020, 1, 1, tzinfo=UTC), get)) == 1
    assert fetch_pce(date(2018, 1, 1), datetime(2019, 12, 1, tzinfo=UTC), get) == ()


def _bls_page(body: str) -> str:
    return (
        "embargoed until USDL-26-0786 8:30 a.m. (ET) Friday, January 9, 2026 "
        f"THE EMPLOYMENT SITUATION -- DECEMBER 2025 {body}"
    )


@pytest.mark.parametrize(
    ("body", "thousands"),
    [
        ("Total nonfarm payroll employment rose by 217,000 in December,", 217.0),
        ("Total nonfarm payroll employment rose by 2.5 million in December,", 2500.0),
        ("Total nonfarm payroll employment fell by 701,000 in December,", -701.0),
        ("Total nonfarm payroll employment edged up in December (+75,000), and", 75.0),
        ("Both total nonfarm payroll employment (-6,000) and the rate changed", -6.0),
    ],
)
def test_payrolls_are_the_change_in_thousands_of_jobs(body: str, thousands: float) -> None:
    release = parse_payrolls_release(_bls_page(body), "u")
    assert release == FirstPrint(
        datetime(2026, 1, 9, 13, 30, tzinfo=UTC), date(2025, 12, 1), thousands
    )


@pytest.mark.parametrize(
    ("body", "actual"),
    [
        ("for final demand fell 0.2 percent in December, seasonally", -0.2),
        ("for final demand advanced 0.4 percent in December,", 0.4),
        ("for final demand was unchanged in December,", 0.0),
    ],
)
def test_ppi_takes_the_signed_one_month_change(body: str, actual: float) -> None:
    assert parse_ppi_release(_bls_page(body), "u").actual == actual


def test_cpi_release_covering_two_months_has_no_first_print() -> None:
    links = '<a href="/news.release/archives/cpi_12182025.htm">'
    two_months = _bls_page(
        "(CPI-U) increased 0.2 percent on a seasonally adjusted basis over the 2 months"
    )
    asked: list[str] = []

    def get(url: str) -> HttpPage:
        asked.append(url)
        return HttpPage((links if "news-release" in url else two_months).encode(), None)

    assert fetch_cpi(date(2025, 12, 1), datetime(2026, 1, 1, tzinfo=UTC), get) == ()
    assert len(asked) == 2


_CPI_10102024_SNIPPET = (
    '<!DOCTYPE HTML><html lang="en-us">'
    "<head><title> Consumer Price Index News Release - 2024 M09 Results </title></head>"
    "<body><h1>Consumer Price Index News Release</h1>"
    '<div class="normalnews"><PRE>\n'
    "Transmission of material in this release is embargoed until\n"
    "8:30 a.m. (ET) Thursday, October 10, 2024      USDL-24-2101\n\n"
    "Technical information: (202) 691-7000  *  cpi_info@bls.gov  *  www.bls.gov/cpi\n"
    "Media contact:         (202) 691-5902  *  PressOffice@bls.gov\n\n"
    "CONSUMER PRICE INDEX - SEPTEMBER 2024\n\n"
    "The Consumer Price Index for All Urban Consumers (CPI-U) increased 0.2 percent "
    "on a seasonally adjusted\n"
    "basis, the same increase as in August and July, the U.S. Bureau of Labor "
    "Statistics reported today. Over\n"
    "the last 12 months, the all items index increased 2.4 percent before seasonal "
    "adjustment.\n\n"
    "Not seasonally adjusted CPI measures\n\n"
    "The Consumer Price Index for All Urban Consumers (CPI-U) increased 2.4 percent "
    "over the last 12 months to\n"
    "an index level of 315.301 (1982-84=100). For the month, the index increased "
    "0.2 percent prior to seasonal\n"
    "adjustment.\n"
    "</PRE></div></body></html>"
)

_PPI_01132017_SNIPPET = (
    "<PRE>Transmission of material in this release is embargoed until USDL 17-0035 "
    "8:30 a.m. (EST), Friday, January, 13, 2017 "
    "PRODUCER PRICE INDEXES - DECEMBER 2016 "
    "The Producer Price Index for final demand increased 0.3 percent in December, "
    "seasonally adjusted, the U.S. Bureau of Labor Statistics reported today.</PRE>"
)

_PPI_02152022_SNIPPET = (
    "<PRE>Transmission of material in this release is embargoed until USDL 22-0262 "
    "8:30 a.m. (ET), Tuesday, February 15, 2022 "
    "PRODUCER PRICE INDEXES - JANUARY 2022 "
    "Note: The Producer Price Index news release for January 2022, initially issued on "
    "February 15, 2022, contained incorrect data in table 2 for residential natural gas "
    "for the months of September 2021 through November 2021. BLS reissued the news release "
    "on February 16, 2022, with a corrected table 2. "
    "The Producer Price Index for final demand increased 1.0 percent in January, "
    "seasonally adjusted, the U.S. Bureau of Labor Statistics reported today.</PRE>"
)

_PPI_03152023_SNIPPET = (
    "<PRE>Transmission of material in this release is embargoed until USDL 23-0486 "
    "8:30 a.m. (ET) Wednesday, March 15, 2023 "
    "PRODUCER PRICE INDEXES - FEBRUARY 2023 "
    "The Producer Price Index for Final Demand decreased 0.1 percent in February, "
    "seasonally adjusted, the U.S. Bureau of Labor Statistics reported today.</PRE>"
)

_EMPSIT_01092015_SNIPPET = (
    "<PRE>Transmission of material in this release is embargoed USDL-15-0001 "
    "until 8:30 a.m. (EST) Friday, January 9, 2015 "
    "THE EMPLOYMENT SITUATION -- DECEMBER 2014 "
    "Total nonfarm payroll employment rose by 252,000 in December, "
    "and the unemployment rate declined to 5.6 percent, the U.S. Bureau of Labor Statistics "
    "reported today.</PRE>"
)


def test_cpi_10102024_omitted_month_uses_header_not_prior_month() -> None:
    url = "https://www.bls.gov/news.release/archives/cpi_10102024.htm"
    assert parse_cpi_release(_CPI_10102024_SNIPPET, url) == FirstPrint(
        datetime(2024, 10, 10, 12, 30, tzinfo=UTC),
        date(2024, 9, 1),
        0.2,
    )


@pytest.mark.parametrize(
    ("parser", "page", "expected"),
    [
        (
            parse_cpi_release,
            "embargoed until 8:30 a.m. (ET) Thursday, July 11, 2024 USDL-24-1325 "
            "CONSUMER PRICE INDEX - JUNE 2024 "
            "The Consumer Price Index for All Urban Consumers (CPI-U) declined 0.1 percent "
            "on a seasonally adjusted basis, after being unchanged in May, the U.S. Bureau",
            FirstPrint(datetime(2024, 7, 11, 12, 30, tzinfo=UTC), date(2024, 6, 1), -0.1),
        ),
        (
            parse_cpi_release,
            "embargoed until 8:30 a.m. (ET) Wednesday, August 14, 2024 USDL-24-1662 "
            "CONSUMER PRICE INDEX - JULY 2024 "
            "The Consumer Price Index for All Urban Consumers (CPI-U) increased 0.2 percent "
            "on a seasonally adjusted basis, after declining 0.1 percent in June, the U.S. Bureau",
            FirstPrint(datetime(2024, 8, 14, 12, 30, tzinfo=UTC), date(2024, 7, 1), 0.2),
        ),
        (
            parse_cpi_release,
            "embargoed until 8:30 a.m. (ET) Thursday, October 10, 2024 "
            "Consumer Price Index - September 2024 "
            "The Consumer Price Index for All Urban Consumers (CPI-U) was unchanged from August "
            "on a seasonally adjusted basis, the U.S. Bureau of Labor Statistics reported today.",
            FirstPrint(datetime(2024, 10, 10, 12, 30, tzinfo=UTC), date(2024, 9, 1), 0.0),
        ),
        (
            parse_cpi_release,
            "embargoed until 8:30 a.m. (ET) Thursday, October 10, 2024 "
            "Consumer Price Index - September 2024 "
            "The Consumer Price Index for All Urban Consumers (CPI-U) remained flat, "
            "seasonally adjusted, after rising 0.2 percent in August.",
            FirstPrint(datetime(2024, 10, 10, 12, 30, tzinfo=UTC), date(2024, 9, 1), 0.0),
        ),
        (
            parse_cpi_release,
            "embargoed until 8:30 a.m. (EST) January 11, 2019 USDL-19-0018 "
            "CONSUMER PRICE INDEX \ufffdDECEMBER 2018 "
            "The Consumer Price Index for All Urban Consumers (CPI-U) declined 0.1 percent "
            "in December on a seasonally adjusted basis after being unchanged in November,",
            FirstPrint(datetime(2019, 1, 11, 13, 30, tzinfo=UTC), date(2018, 12, 1), -0.1),
        ),
        (
            parse_cpi_release,
            "embargoed until 8:30 a.m. (ET) Wednesday, November 13, 2024 USDL-24-2303 "
            "CONSUMER PRICE INDEX - OCTOBER 2024 "
            "The Consumer Price Index for All Urban Consumers (CPI-U) increased 0.2 percent "
            "on a seasonally adjusted basis in October, the same increase as in each of the "
            "previous 3 months,",
            FirstPrint(datetime(2024, 11, 13, 13, 30, tzinfo=UTC), date(2024, 10, 1), 0.2),
        ),
        (
            parse_ppi_release,
            _PPI_01132017_SNIPPET,
            FirstPrint(datetime(2017, 1, 13, 13, 30, tzinfo=UTC), date(2016, 12, 1), 0.3),
        ),
        (
            parse_ppi_release,
            _PPI_02152022_SNIPPET,
            FirstPrint(datetime(2022, 2, 15, 13, 30, tzinfo=UTC), date(2022, 1, 1), 1.0),
        ),
        (
            parse_ppi_release,
            _PPI_03152023_SNIPPET,
            FirstPrint(datetime(2023, 3, 15, 12, 30, tzinfo=UTC), date(2023, 2, 1), -0.1),
        ),
        (
            parse_cpi_release,
            "embargoed until 8:30 a.m. (ET) Wednesday, November 13, 2024 "
            "CONSUMER PRICE INDEX - OCTOBER 2024 "
            "The Consumer Price Index for All Urban Consumers (cpi-u) Increased 0.2 Percent "
            "on a Seasonally Adjusted Basis in October,",
            FirstPrint(datetime(2024, 11, 13, 13, 30, tzinfo=UTC), date(2024, 10, 1), 0.2),
        ),
        (
            parse_cpi_release,
            "embargoed until 8:30 a.m. (ET) Thursday, December 18, 2025 "
            "CONSUMER PRICE INDEX - NOVEMBER 2025 "
            "(CPI-U) Increased 0.2 Percent on a Seasonally Adjusted Basis Over the 2 Months",
            None,
        ),
        (
            parse_payrolls_release,
            "embargoed until 8:30 a.m. (ET) Friday, June 5, 2020 "
            "THE EMPLOYMENT SITUATION -- MAY 2020 "
            "Total Nonfarm Payroll Employment Rose by 2.5 Million in May,",
            FirstPrint(datetime(2020, 6, 5, 12, 30, tzinfo=UTC), date(2020, 5, 1), 2500.0),
        ),
        (
            parse_ppi_release,
            "embargoed until USDL 24-2103 8:30 a.m. (ET) Friday, October 11, 2024 "
            "PRODUCER PRICE INDEXES - SEPTEMBER 2024 "
            "The Producer Price Index for final demand was unchanged from August, "
            "seasonally adjusted, the U.S. Bureau of Labor Statistics reported today.",
            FirstPrint(datetime(2024, 10, 11, 12, 30, tzinfo=UTC), date(2024, 9, 1), 0.0),
        ),
        (
            parse_ppi_release,
            "embargoed until USDL 24-2103 8:30 a.m. (ET) Friday, October 11, 2024 "
            "PRODUCER PRICE INDEX - SEPTEMBER 2024 "
            "The Producer Price Index for final demand increased 0.2 percent, "
            "seasonally adjusted, the same increase as in August,",
            FirstPrint(datetime(2024, 10, 11, 12, 30, tzinfo=UTC), date(2024, 9, 1), 0.2),
        ),
        (
            parse_ppi_release,
            "embargoed until USDL 26-0044 8:30 a.m. (ET) Wednesday, January 14, 2026 "
            "PRODUCER PRICE INDEXES - NOVEMBER 2025 "
            "The Producer Price Index for final demand increased 0.2 percent in November, "
            "seasonally adjusted, the U.S. Bureau of Labor Statistics reported today.",
            FirstPrint(datetime(2026, 1, 14, 13, 30, tzinfo=UTC), date(2025, 11, 1), 0.2),
        ),
        (
            parse_payrolls_release,
            _EMPSIT_01092015_SNIPPET,
            FirstPrint(datetime(2015, 1, 9, 13, 30, tzinfo=UTC), date(2014, 12, 1), 252.0),
        ),
    ],
)
def test_bls_historical_wording_header_and_embargo_variations(
    parser: Callable[[str, str], FirstPrint | None],
    page: str,
    expected: FirstPrint | None,
) -> None:
    assert parser(page, "https://www.bls.gov/news.release/archives/sample.htm") == expected


@pytest.mark.parametrize(
    ("parser", "page"),
    [
        # Omitted inline month with no CPI header to supply the target month.
        (
            parse_cpi_release,
            "embargoed until 8:30 a.m. (ET) Thursday, October 10, 2024 "
            "The Consumer Price Index for All Urban Consumers (CPI-U) increased 0.2 percent "
            "on a seasonally adjusted basis, the same increase as in August and July,",
        ),
        # Omitted inline month with a wrong-series header.
        (
            parse_cpi_release,
            "embargoed until 8:30 a.m. (ET) Thursday, October 10, 2024 "
            "THE EMPLOYMENT SITUATION -- SEPTEMBER 2024 "
            "(CPI-U) increased 0.2 percent on a seasonally adjusted basis, the same as in August,",
        ),
        # Contradictory header month vs inline month.
        (
            parse_cpi_release,
            "embargoed until 8:30 a.m. (ET) Thursday, October 10, 2024 "
            "CONSUMER PRICE INDEX - SEPTEMBER 2024 "
            "(CPI-U) increased 0.2 percent on a seasonally adjusted basis in August,",
        ),
        # Contradictory header year vs embargo date.
        (
            parse_cpi_release,
            "embargoed until 8:30 a.m. (ET) Thursday, October 10, 2024 "
            "CONSUMER PRICE INDEX - SEPTEMBER 2023 "
            "(CPI-U) increased 0.2 percent on a seasonally adjusted basis,",
        ),
        # Singular PPI header month and year contradictions must still be caught.
        (
            parse_ppi_release,
            "embargoed until USDL 24-2103 8:30 a.m. (ET) Friday, October 11, 2024 "
            "PRODUCER PRICE INDEX - SEPTEMBER 2024 "
            "The Producer Price Index for final demand increased 0.2 percent in August, "
            "seasonally adjusted,",
        ),
        (
            parse_ppi_release,
            "embargoed until USDL 24-2103 8:30 a.m. (ET) Friday, October 11, 2024 "
            "PRODUCER PRICE INDEX - SEPTEMBER 2023 "
            "The Producer Price Index for final demand increased 0.2 percent in September, "
            "seasonally adjusted,",
        ),
        # Year-boundary header year mismatch (Dec release in Jan 2025 cannot be Dec 2025).
        (
            parse_cpi_release,
            "embargoed until 8:30 a.m. (ET) Wednesday, January 15, 2025 "
            "CONSUMER PRICE INDEX - DECEMBER 2025 "
            "(CPI-U) increased 0.4 percent on a seasonally adjusted basis in December,",
        ),
        # Only a 12-month unadjusted figure (no one-month seasonally adjusted print).
        (
            parse_cpi_release,
            "embargoed until 8:30 a.m. (ET) Thursday, October 10, 2024 "
            "CONSUMER PRICE INDEX - SEPTEMBER 2024 "
            "The Consumer Price Index for All Urban Consumers (CPI-U) increased 2.4 percent "
            "over the last 12 months to an index level of 315.301.",
        ),
        # Unrecognised multi-month clause must not be mistaken for a one-month print.
        (
            parse_cpi_release,
            "embargoed until 8:30 a.m. (ET) Thursday, December 18, 2025 "
            "CONSUMER PRICE INDEX - NOVEMBER 2025 "
            "(CPI-U) increased 0.2 percent on a seasonally adjusted basis over the 3-month period,",
        ),
        # Missing embargo timestamp must fail loud rather than fabricate release_ts.
        (
            parse_cpi_release,
            "CONSUMER PRICE INDEX - SEPTEMBER 2024 "
            "(CPI-U) increased 0.2 percent on a seasonally adjusted basis,",
        ),
        # Wrong series passed to each parser.
        (parse_cpi_release, _PPI_01132017_SNIPPET),
        (parse_ppi_release, _CPI_10102024_SNIPPET),
        (parse_payrolls_release, _CPI_10102024_SNIPPET),
        # Malformed HTML error page.
        (parse_cpi_release, "<html><body>Access Denied</body></html>"),
    ],
)
def test_bls_malformed_or_contradictory_pages_fail_loudly(
    parser: Callable[[str, str], FirstPrint | None],
    page: str,
) -> None:
    url = "https://www.bls.gov/news.release/archives/bad.htm"
    with pytest.raises(ValueError, match=url):
        parser(page, url)


def _cpi_archive(asked: list[str], months: int) -> HttpGet:
    """A monthly CPI archive from January 2016, released on the 12th of the following month."""
    released = [date(2016 + m // 12, m % 12 + 1, 12) for m in range(1, months + 1)]
    index = "".join(f'<a href="/news.release/archives/cpi_{d:%m%d%Y}.htm">' for d in released)

    def get(url: str) -> HttpPage:
        asked.append(url)
        if "news-release" in url:
            return HttpPage(index.encode(), None)
        day = datetime.strptime(url.rsplit("_", 1)[1][:8], "%m%d%Y").date()
        month = day.replace(day=1) - timedelta(days=1)
        page = (
            f"embargoed until 8:30 a.m. (ET) {day:%A}, {day:%B} {day.day}, {day.year} "
            f"(CPI-U) rose 0.1 percent in {month:%B}"
        )
        return HttpPage(page.encode(), None)

    return get


@pytest.mark.parametrize(
    ("start", "end", "releases"),
    [
        # one release in the window, and the 12 before it
        (date(2020, 5, 8), date(2020, 5, 14), 13),
        # a year in the middle of the archive: nothing after the window is read
        (date(2020, 1, 1), date(2020, 12, 31), 24),
        # no release in the window: only the index
        (date(2020, 5, 20), date(2020, 5, 26), 0),
    ],
)
def test_bls_is_asked_only_for_the_window_and_its_trend(
    tmp_path: Path, start: date, end: date, releases: int
) -> None:
    asked: list[str] = []
    ports = MacroReleasePorts(
        get=_cpi_archive(asked, 100), now=lambda: datetime(2026, 1, 1, tzinfo=UTC)
    )
    scope = _scope(tmp_path, [MACRO_CPI_INSTRUMENT], start, end)
    run_macro_release_job(scope=scope, source=BLS_SOURCE, ports=ports)
    assert len(asked) == 1 + releases
    assert len(_read(scope, MACRO_CPI_INSTRUMENT, MACRO_ACTUAL)) == max(releases - 12, 0)


def _ingestion_context(scope: FieldJobScope) -> IngestionContext:
    return IngestionContext(
        store=scope.store,
        catalog=scope.catalog,
        clients=SharedClientPool(),
        ports=cast(IngestionPorts, None),
    )


def _bls_request(start: date, end: date) -> IngestionRequest:
    return IngestionRequest(instruments=(MACRO_CPI_INSTRUMENT,), window=(start, end), as_of=None)


def test_a_history_run_fills_in_behind_the_daily_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(job, "build_ingestion_outcome", lambda *a, **k: None)
    monkeypatch.setattr(job, "publisher_get", _cpi_archive([], 100))
    scope = _scope(tmp_path, [MACRO_CPI_INSTRUMENT], date(2020, 5, 8), date(2020, 5, 14))
    ctx = _ingestion_context(scope)
    run_bls_source(_bls_request(scope.start, scope.end), ctx)
    run_bls_source(_bls_request(date(2020, 1, 1), scope.end), ctx)
    assert len(_read(scope, MACRO_CPI_INSTRUMENT, MACRO_ACTUAL)) == 5


@pytest.mark.parametrize(
    ("days_back", "cap"),
    [
        (7, 42),  # the window the daily plan sends
        (8, 440),  # anything longer is the history pass
    ],
)
def test_the_entries_of_a_run_share_one_request_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, days_back: int, cap: int
) -> None:
    asked: list[str] = []
    monkeypatch.setattr(job, "build_ingestion_outcome", lambda *a, **k: None)
    monkeypatch.setattr(job, "publisher_get", _cpi_archive(asked, 100))
    end = date(2020, 5, 14)
    scope = _scope(tmp_path, [MACRO_CPI_INSTRUMENT], end - timedelta(days=days_back), end)
    ctx = _ingestion_context(scope)
    with pytest.raises(ValueError, match=f"cap of {cap} "):
        for _ in range(cap):
            run_bls_source(_bls_request(scope.start, scope.end), ctx)
    assert len(asked) == cap


class _Wire:
    def __init__(self, head: str) -> None:
        self.raw = f"HTTP/1.1 {head}\r\nContent-Length: 0\r\n\r\n".encode()

    def makefile(self, mode: str) -> io.BytesIO:
        return io.BytesIO(self.raw)


def _answer(head: str) -> HTTPResponse:
    response = HTTPResponse(cast(socket.socket, _Wire(head)))
    response.begin()
    return response


def _unavailable(pool: HTTPConnectionPool) -> HTTPResponse:
    return _answer("503 Unavailable")


def _moved(pool: HTTPConnectionPool) -> HTTPResponse:
    return _answer("302 Found\r\nLocation: https://www.bls.gov/elsewhere")


def _timed_out(pool: HTTPConnectionPool) -> HTTPResponse:
    raise ReadTimeoutError(pool, "/x", "read timed out")


def _tls_broke(pool: HTTPConnectionPool) -> HTTPResponse:
    raise ssl.SSLError("bad record mac")


_CONTACT = "test-client/1.0 (https://example.org)"


@pytest.mark.parametrize("reply", [_unavailable, _moved, _timed_out, _tls_broke])
def test_a_bls_page_is_requested_once_whatever_it_answers(
    monkeypatch: pytest.MonkeyPatch, reply: Callable[[HTTPConnectionPool], HTTPResponse]
) -> None:
    sent: list[object] = []

    def make_request(pool: HTTPConnectionPool, *args: object, **kwargs: object) -> HTTPResponse:
        sent.append(args)
        # Past a few attempts, stop a client that would keep following or retrying.
        assert len(sent) < 10
        return reply(pool)

    monkeypatch.setenv("BLS_USER_AGENT", _CONTACT)
    monkeypatch.setattr(HTTPConnectionPool, "_make_request", make_request)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    try:
        publisher_get("https://www.bls.gov/x")
    except requests.RequestException:
        pass
    assert len(sent) == 1


def test_only_bls_is_sent_the_operators_contact(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, str] = {}

    def get(self: requests.Session, url: str, **kwargs: dict[str, str]) -> requests.Response:
        sent[url] = kwargs["headers"]["User-Agent"]
        response = requests.Response()
        response.status_code = 404
        return response

    monkeypatch.setenv("BLS_USER_AGENT", _CONTACT)
    monkeypatch.setattr(requests.Session, "get", get)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    assert publisher_get("https://www.bls.gov/x") is None
    assert publisher_get("https://www.bea.gov/x") is None
    assert sent["https://www.bls.gov/x"] == _CONTACT
    assert sent["https://www.bea.gov/x"] != _CONTACT


def _workbook(sheet: str, rows: list[list[object]]) -> bytes:
    book = openpyxl.Workbook()
    book.active.title = sheet
    for row in rows:
        book.active.append(row)
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def _strict(content: bytes) -> bytes:
    out = io.BytesIO()
    with ZipFile(io.BytesIO(content)) as source, ZipFile(out, "w") as target:
        for name in source.namelist():
            target.writestr(
                name,
                source.read(name)
                .replace(
                    b"http://schemas.openxmlformats.org/spreadsheetml/2006/main",
                    b"http://purl.oclc.org/ooxml/spreadsheetml/main",
                )
                .replace(
                    b"http://schemas.openxmlformats.org/officeDocument/2006/relationships",
                    b"http://purl.oclc.org/ooxml/officeDocument/relationships",
                ),
            )
    return out.getvalue()


# January 2014 releases December 2013; a two-day cell releases two months.
_CALENDAR = [[2014, "14", "13**", "3**,24**", "N/A", 13]]


def test_release_calendar_assigns_one_data_month_per_release_through_delays() -> None:
    assert release_days(_CALENDAR) == {
        date(2013, 12, 1): date(2014, 1, 14),
        date(2014, 1, 1): date(2014, 2, 13),
        date(2014, 2, 1): date(2014, 3, 3),
        date(2014, 3, 1): date(2014, 3, 24),
        date(2014, 4, 1): date(2014, 5, 13),
    }


def _census_table(month: str, current: int, prior: int) -> bytes:
    rows: list[list[object]] = [
        [None, None, "Adjusted2"],
        ["code", None, f"{month}.3", "Prior"],
        [None, "  total ...", current, prior],
    ]
    return _strict(_workbook("Table 1.", rows))


def test_retail_keeps_only_files_still_as_released_and_never_stamps_them_early() -> None:
    calendar = HttpPage(_workbook("Sheet1", _CALENDAR), None)
    files = {
        # As released, two minutes after the embargo.
        "rs1312.xls": ("Dec", datetime(2014, 1, 14, 13, 32, tzinfo=UTC)),
        # Rewritten the same afternoon: not available before the rewrite.
        "rs1401.xls": ("Jan", datetime(2014, 2, 13, 21, 10, tzinfo=UTC)),
        # Rewritten weeks later: no longer the first print.
        "rs1402.xls": ("Feb", datetime(2014, 4, 30, 14, 0, tzinfo=UTC)),
    }

    def get(url: str) -> HttpPage | None:
        if url == CENSUS_RELEASE_DATES_URL:
            return calendar
        entry = files.get(url.rsplit("/", 1)[1])
        return None if entry is None else HttpPage(_census_table(entry[0], 1010, 1000), entry[1])

    prints = fetch_retail_sales(date(2014, 1, 1), datetime(2014, 12, 31, tzinfo=UTC), get)
    assert [(p.ref_period, p.release_ts) for p in prints] == [
        (date(2013, 12, 1), datetime(2014, 1, 14, 13, 30, tzinfo=UTC)),
        (date(2014, 1, 1), datetime(2014, 2, 13, 21, 10, tzinfo=UTC)),
    ]
    assert_allclose([p.actual for p in prints], [1.0, 1.0])


def _with_broken_xml(content: bytes) -> bytes:
    out = io.BytesIO()
    with ZipFile(io.BytesIO(content)) as source, ZipFile(out, "w") as target:
        for name in source.namelist():
            part = source.read(name)
            target.writestr(name, b"<x" if name == "xl/workbook.xml" else part)
    return out.getvalue()


def _census_table_with_text_total() -> bytes:
    rows: list[list[object]] = [
        [None, None, "Adjusted2"],
        ["code", None, "Dec.3", "Prior"],
        [None, "  total ...", "(S)", 1000],
    ]
    return _workbook("Table 1.", rows)


@pytest.mark.parametrize(
    "content",
    [
        b"<html>Access Denied</html>",  # xlrd.XLRDError
        b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + bytes(100),  # xlrd CompDocError
        b"PK truncated",  # zipfile.BadZipFile
        _workbook("Cover", [["x"]]),  # no table sheet: StopIteration
        _workbook("Table 1.", [["x"]]),  # no adjusted column: StopIteration
        _census_table_with_text_total(),
        _with_broken_xml(_workbook("Table 1.", [["x"]])),
    ],
)
def test_an_unreadable_census_file_is_a_value_error(content: bytes) -> None:
    written = datetime(2014, 1, 14, 13, 30, tzinfo=UTC)

    def get(url: str) -> HttpPage:
        if url == CENSUS_RELEASE_DATES_URL:
            return HttpPage(_workbook("Sheet1", _CALENDAR), None)
        return HttpPage(content, written)

    with pytest.raises(ValueError, match="rs1312"):
        fetch_retail_sales(date(2014, 1, 1), datetime(2014, 1, 20, tzinfo=UTC), get)


def test_a_calendar_without_release_days_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="no release"):
        release_days([["2014", "14"]])


def _prints(actuals: list[float]) -> list[FirstPrint]:
    start = datetime(2016, 1, 1, tzinfo=UTC)
    return [FirstPrint(start + timedelta(days=31 * i), start.date(), a) for i, a in
            enumerate(actuals)]  # fmt: skip


@given(st.lists(st.floats(-10, 10), max_size=30), st.integers(0, 30))
def test_surprise_of_a_print_never_depends_on_later_prints(actuals: list[float], cut: int) -> None:
    assert surprise_z(_prints(actuals))[:cut] == surprise_z(_prints(actuals[:cut]))


def test_surprise_is_zscore_against_the_previous_twelve_prints() -> None:
    actuals = [float(i * i % 7) for i in range(20)]
    scores = surprise_z(_prints(actuals))
    window = actuals[3:15]
    mean = sum(window) / 12
    spread = (sum((x - mean) ** 2 for x in window) / 11) ** 0.5
    assert scores[15] is not None
    assert_allclose(scores[15], (actuals[15] - mean) / spread)
    assert scores[5] is None and scores[6] is not None


def test_fomc_calendar_flags_unscheduled_meetings_and_uses_et_statement_time() -> None:
    meetings = fomc_meetings()
    in_backfill = [
        m for m in meetings if date(2016, 1, 1) <= m.statement_ts.date() <= date(2025, 7, 31)
    ]
    assert sum(not m.unscheduled for m in in_backfill) == 76
    assert [m.statement_ts for m in in_backfill if m.unscheduled] == [
        datetime(2019, 10, 11, 15, 0, tzinfo=UTC),
        datetime(2020, 3, 3, 15, 0, tzinfo=UTC),
        datetime(2020, 3, 15, 21, 0, tzinfo=UTC),
        datetime(2020, 3, 23, 12, 0, tzinfo=UTC),
    ]
    assert datetime(2025, 1, 29, 19, 0, tzinfo=UTC) in {m.statement_ts for m in meetings}


def _scope(tmp_path: Path, instruments: list[str], start: date, end: date) -> FieldJobScope:
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    catalog.records_series_days = False
    return FieldJobScope(
        store=FieldStore(
            {d.name: d for d in macro_release_field_definitions()},
            location=FieldStoreLocation(root=tmp_path / "fields"),
            policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
        ),
        catalog=catalog,
        instruments=instruments,
        start=start,
        end=end,
        write_mode=FieldSeriesWriteMode.APPEND_NEWER,
    )


def _gdp_get(url: str) -> HttpPage:
    """Two advance estimates, released 30 January and 28 April 2025."""
    if "archive" in url:
        first_page = '<a href="/news/2025/q1-advance"><a href="/news/2025/q4-advance">'
        links = first_page if url.endswith("page=0") else ""
        return HttpPage(links.encode(), None)
    quarter, day = ("first", "April 28") if "q1" in url else ("fourth", "January 30")
    page = _gdp_page(f"8:30 a.m. EST, Monday, {day}, 2025", "increased", quarter)
    return HttpPage(page.encode(), None)


def _read(scope: FieldJobScope, instrument: str, field: str) -> list[tuple[datetime, float]]:
    if not scope.store.series_exists(field, instrument):
        return []
    return [(o.timestamp, o.value) for o in scope.store.read_stored(instrument, field)]


def test_job_writes_released_window_events_once(tmp_path: Path) -> None:
    scope = _scope(
        tmp_path,
        [MACRO_GDP_INSTRUMENT, MACRO_FOMC_INSTRUMENT],
        date(2025, 1, 1),
        date(2025, 12, 31),
    )
    ports = MacroReleasePorts(get=_gdp_get, now=lambda: datetime(2025, 2, 1, tzinfo=UTC))
    run_macro_release_job(scope=scope, ports=ports)
    run_macro_release_job(scope=scope, ports=ports)
    assert _read(scope, MACRO_GDP_INSTRUMENT, MACRO_ACTUAL) == [
        (datetime(2025, 1, 30, 13, 30, tzinfo=UTC), 1.4)
    ]
    fomc = _read(scope, MACRO_FOMC_INSTRUMENT, MACRO_IS_UNSCHEDULED)
    assert [(ts.date(), v) for ts, v in fomc] == [(date(2025, 1, 29), 0.0)]
    assert not _read(scope, MACRO_PCE_INSTRUMENT, MACRO_ACTUAL)


def test_dry_run_reads_but_writes_nothing(tmp_path: Path) -> None:
    scope = _scope(tmp_path, [MACRO_GDP_INSTRUMENT], date(2025, 1, 1), date(2025, 12, 31))
    ports = MacroReleasePorts(get=_gdp_get, now=lambda: datetime(2025, 12, 31, tzinfo=UTC))
    result = run_macro_release_job(scope=scope, dry_run=True, ports=ports)
    assert result.events_by_instrument[MACRO_GDP_INSTRUMENT] == 2
    assert not _read(scope, MACRO_GDP_INSTRUMENT, MACRO_ACTUAL)


def test_foreign_instrument_is_refused(tmp_path: Path) -> None:
    scope = _scope(tmp_path, ["us_equity:AAPL"], date(2016, 1, 1), date(2016, 2, 1))
    with pytest.raises(SourceCannotServeInstrumentError):
        run_macro_release_job(scope=scope)


def test_manifest_registers_keyless_with_a_refresh_policy() -> None:
    assert index_ingestion_sources((SOURCE,))[SOURCE.client] is SOURCE
    assert SOURCE.refresh is not None
    assert SOURCE.credentials == ()
    # A BLS series under the uncapped source would be requested past the cap.
    assert not set(BLS_SOURCE.owned_scope) & set(SOURCE.owned_scope)

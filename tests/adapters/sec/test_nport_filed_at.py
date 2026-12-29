"""N-PORT baskets are visible no earlier than the end of their EDGAR filing day (US-Eastern)."""

from __future__ import annotations

from datetime import date, datetime, timezone

from rivus.adapters.sec.edgar_client import parse_nport_primary_doc

_XML = """<edgarSubmission><formData><genInfo><repPdDate>2026-09-30</repPdDate></genInfo>
<invstOrSecs><invstOrSec><name>X</name><cusip>999993900</cusip><assetCat>EC</assetCat>
<pctVal>100</pctVal></invstOrSec></invstOrSecs></formData></edgarSubmission>"""


def test_filed_at_is_end_of_filing_day_eastern_not_utc_midnight() -> None:
    standard_time = parse_nport_primary_doc(
        _XML,
        etf_instrument_id="us_equity:SPY",
        filed_at_date=date(2026, 11, 25),
        accession_number="a",
        resolve_cusip=lambda cusip: "us_equity:AAPL",
    )
    assert standard_time.filed_at == datetime(2026, 11, 26, 4, 59, tzinfo=timezone.utc)
    daylight_time = parse_nport_primary_doc(
        _XML,
        etf_instrument_id="us_equity:SPY",
        filed_at_date=date(2026, 7, 29),
        accession_number="b",
        resolve_cusip=lambda cusip: "us_equity:AAPL",
    )
    assert daylight_time.filed_at == datetime(2026, 7, 30, 3, 59, tzinfo=timezone.utc)

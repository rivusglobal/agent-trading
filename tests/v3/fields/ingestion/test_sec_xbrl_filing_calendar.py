"""Which of a filing's flows are its own periods, and when a stale series may be rebuilt."""

from types import SimpleNamespace
from typing import cast

from rivus.adapters.sec import xbrl_job
from rivus.adapters.sec.constant import XBRL_ROE
from rivus.adapters.sec.types import SecCompanyFacts
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope

_CFO = "NetCashProvidedByUsedInOperatingActivities"


def _flow(start: str, end: str, val: float) -> dict[str, object]:
    return {"start": start, "end": end, "val": val, "filed": "2023-08-02", "form": "10-Q"}


def test_only_flows_on_the_filing_s_own_calendar_are_read() -> None:
    entries = [
        _flow("2022-10-01", "2023-06-30", 1.0),  # the filing's own year to date
        _flow("2021-10-01", "2022-07-02", 2.0),  # its comparative, a 52-week year earlier
        _flow("2022-05-01", "2023-04-30", 3.0),  # two months off: not a period of this filing
        _flow("2022-01-01", "2022-12-31", 4.0),  # half a year off, and listed last
    ]
    companyfacts = cast(
        SecCompanyFacts, {"facts": {"us-gaap": {_CFO: {"units": {"USD": entries}}}}}
    )

    facts = xbrl_job.filter_us_gaap_facts(companyfacts)

    assert [e["val"] for e in facts[_CFO]] == [1.0, 2.0]


def test_a_removed_series_is_rebuilt_although_its_catalog_row_names_the_old_method() -> None:
    old = SimpleNamespace(fetch_field_id="us-gaap:NetIncomeLoss/us-gaap:StockholdersEquity")
    scope = SimpleNamespace(
        catalog=SimpleNamespace(get_availability=lambda *_: old),
        store=SimpleNamespace(series_exists=lambda *_: False),
    )

    blocked = xbrl_job._stored_under_other_methodology(
        cast(FieldJobScope, scope), XBRL_ROE, "us_equity:XYZ"
    )

    assert blocked is False

"""Point-in-time SEC SIC header parsing, HTTP header fetch, and job timeline tests."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from types import MappingProxyType
from typing import cast
from unittest.mock import MagicMock

import pytest
import requests

from rivus.adapters.sec.constant import (
    SEC_SIC_FETCH_FIELD_ID,
    SEC_SIC_FIELD_NAMES,
    SIC_INDUSTRY,
    SIC_SECTOR,
    SIC_SUBINDUSTRY,
    XBRL_ROE,
)
from rivus.adapters.sec.sic_job import (
    SicHierarchy,
    parse_filer_sic_from_header,
    run_sec_sic_job,
)
from rivus.adapters.sec.sic_source import SOURCE as SEC_SIC_SOURCE
from rivus.adapters.sec.sic_source import sec_sic_field_definitions
from rivus.adapters.sec.symbol_ledger import FilerWindow
from rivus.adapters.sec.types import SecFilingArrays, SecSubmissions
from rivus.adapters.sec.xbrl_client import HttpSecXbrlClient
from rivus.adapters.sec.xbrl_source import xbrl_field_definitions
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.coverage_ledger_hook import override_coverage_ledger_factory
from rivus.core.market_data.fields.constant import (
    ANNUAL_FILING_FIELD_MAX_AGE_DAYS,
    DAILY_FIELD_MAX_AGE_DAYS,
    FIELD_MAX_AGE_DAYS_BY_NAME,
    QUARTERLY_FIELD_MAX_AGE_DAYS,
    UNBOUNDED_CARRY,
)
from rivus.core.market_data.fields.field.freshness_policy import (
    FieldFreshnessPolicy,
    freshness_policy_for,
)
from rivus.core.market_data.fields.field.store import FieldStore
from rivus.core.market_data.fields.field.types import FieldCadence, FieldObservation
from rivus.core.market_data.fields.ingestion.constant import CLIENT_SEC_SIC
from rivus.core.market_data.fields.ingestion.errors import (
    HttpStatusError,
    SourceCannotServeInstrumentError,
)
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import FieldSeriesWriteMode
from rivus.core.market_data.fields.types import AlignmentPolicy
from rivus.core.trading.engine.field.readiness import evaluate_field_readiness
from rivus.core.trading.engine.field.types import FieldReadinessStatus

_EVERGY_MULTI_FILER_HEADER = """<SEC-HEADER>0001711269-26-000017.hdr.sgml : 20260219
<ACCEPTANCE-DATETIME>20260218183624
<ACCESSION-NUMBER>0001711269-26-000017
<TYPE>10-K
<FILING-DATE>20260219
<FILER>
<COMPANY-DATA>
<CONFORMED-NAME>Evergy, Inc.
<CIK>0001711269
<ASSIGNED-SIC>4931
</COMPANY-DATA>
</FILER>
<FILER>
<COMPANY-DATA>
<CONFORMED-NAME>EVERGY METRO, INC.
<CIK>0000054476
<ASSIGNED-SIC>4911
</COMPANY-DATA>
</FILER>
<FILER>
<COMPANY-DATA>
<CONFORMED-NAME>EVERGY KANSAS CENTRAL, INC.
<CIK>0000054507
<ASSIGNED-SIC>4931
</COMPANY-DATA>
</FILER>
</SEC-HEADER>
"""

_LEGACY_1994_IMS_HEADER = """<IMS-HEADER>0000320193-94-000016.hdr.sgml : 19941213
<TYPE>10-K
<FILING-DATE>19941213
<FILER>
<COMPANY-DATA>
<CONFORMED-NAME>APPLE COMPUTER INC
<CIK>0000320193
<ASSIGNED-SIC>3571
</COMPANY-DATA>
</FILER>
</IMS-HEADER>
"""

_FOREIGN_20F_HEADER = """<SEC-HEADER>0001628280-26-025362.hdr.sgml : 20260416
<TYPE>20-F
<FILING-DATE>20260416
<FILER>
<COMPANY-DATA>
<CONFORMED-NAME>TAIWAN SEMICONDUCTOR MANUFACTURING CO LTD
<CIK>0001046179
<ASSIGNED-SIC>3674
</COMPANY-DATA>
</FILER>
</SEC-HEADER>
"""


def _sgml_header(cik: int, sic: str | None, accession: str = "0001507605-24-000001") -> str:
    sic_line = f"<ASSIGNED-SIC>{sic}\n" if sic is not None else ""
    return (
        f"<SEC-HEADER>{accession}.hdr.sgml\n"
        "<FILER>\n"
        "<COMPANY-DATA>\n"
        f"<CIK>{cik:010d}\n"
        f"{sic_line}"
        "</COMPANY-DATA>\n"
        "</FILER>\n"
        "</SEC-HEADER>\n"
    )


def _read_series(store: FieldStore, instrument_id: str, field_name: str) -> list[FieldObservation]:
    return store.read_stored(instrument_id, field_name)


def _filing_arrays(filings: list[tuple[str, str, str]]) -> SecFilingArrays:
    return {
        "form": [form for form, _, _ in filings],
        "filingDate": [day for _, day, _ in filings],
        "acceptanceDateTime": [f"{day}T20:00:00.000Z" for _, day, _ in filings],
        "items": ["" for _ in filings],
        "accessionNumber": [acc for _, _, acc in filings],
        "primaryDocument": ["doc.htm" for _ in filings],
    }


def _submissions_doc(
    sic: str | None,
    filings: list[tuple[str, str, str]],
    overflow_files: list[dict[str, str]] | None = None,
) -> SecSubmissions:
    return cast(
        SecSubmissions,
        {
            "sic": sic,
            "filings": {
                "recent": _filing_arrays(filings),
                "files": overflow_files or [],
            },
        },
    )


class _NoopCoverageLedger:
    def record(self, *_args: object, **_kwargs: object) -> None:
        return None

    def series(self, *_args: object, **_kwargs: object) -> None:
        return None


class _FakeSicClient:
    def __init__(
        self,
        windows: dict[str, tuple[FilerWindow, ...]],
        docs: dict[int, SecSubmissions],
        headers: dict[tuple[int, str], str | None],
        pages: dict[str, SecFilingArrays] | None = None,
    ) -> None:
        self._windows = windows
        self._docs = docs
        self._headers = headers
        self._pages = pages or {}
        self.header_requests: list[tuple[int, str]] = []

    def filers(self, symbol: str) -> tuple[FilerWindow, ...]:
        if symbol not in self._windows:
            raise KeyError(symbol)
        return self._windows[symbol]

    def fetch_submissions(self, cik: int) -> SecSubmissions:
        return self._docs[cik]

    def fetch_submissions_page(self, document_name: str) -> SecFilingArrays:
        return self._pages[document_name]

    def fetch_filing_header(self, cik: int, accession: str) -> str | None:
        self.header_requests.append((cik, accession))
        return self._headers.get((cik, accession))


def test_parse_filer_sic_multi_filer_isolates_each_cik_without_bleed() -> None:
    assert parse_filer_sic_from_header(_EVERGY_MULTI_FILER_HEADER, 1711269) == SicHierarchy(
        sector=49, industry=493, subindustry=4931
    )
    assert parse_filer_sic_from_header(_EVERGY_MULTI_FILER_HEADER, 54476) == SicHierarchy(
        sector=49, industry=491, subindustry=4911
    )
    assert parse_filer_sic_from_header(_EVERGY_MULTI_FILER_HEADER, 54507) == SicHierarchy(
        sector=49, industry=493, subindustry=4931
    )
    assert parse_filer_sic_from_header(_EVERGY_MULTI_FILER_HEADER, 999999) is None

    # Matching filer missing ASSIGNED-SIC must never bleed into a sibling FILER block.
    missing_primary = """<SEC-HEADER>
<FILER>
<COMPANY-DATA>
<CIK>0001711269
</COMPANY-DATA>
</FILER>
<FILER>
<COMPANY-DATA>
<CIK>0000054476
<ASSIGNED-SIC>4911
</COMPANY-DATA>
</FILER>
</SEC-HEADER>
"""
    assert parse_filer_sic_from_header(missing_primary, 1711269) is None
    assert parse_filer_sic_from_header(missing_primary, 54476) == SicHierarchy(
        sector=49, industry=491, subindustry=4911
    )


def test_parse_filer_sic_supports_legacy_ims_header_20f_and_company_data_scoping() -> None:
    assert parse_filer_sic_from_header(_LEGACY_1994_IMS_HEADER, 320193) == SicHierarchy(
        sector=35, industry=357, subindustry=3571
    )
    assert parse_filer_sic_from_header(_FOREIGN_20F_HEADER, 1046179) == SicHierarchy(
        sector=36, industry=367, subindustry=3674
    )

    # Lowercase tags and explicit COMPANY-DATA scope (tag outside COMPANY-DATA ignored).
    scoped_header = (
        "<sec-header><filer><company-data><cik>0000100001\n</company-data>"
        "<assigned-sic>3571\n</filer></sec-header>"
    )
    assert parse_filer_sic_from_header(scoped_header, 100001) is None

    # Leading-zero SIC parsed cleanly when COMPANY-DATA is absent.
    no_company_data = "<filer><cik>0000100001\n<assigned-sic>0100\n</filer>"
    assert parse_filer_sic_from_header(no_company_data, 100001) == SicHierarchy(
        sector=1, industry=10, subindustry=100
    )
    assert parse_filer_sic_from_header(no_company_data, 0) is None
    assert parse_filer_sic_from_header(no_company_data, True) is None


def test_parse_filer_sic_handles_unclosed_repeated_tags_in_linear_time() -> None:
    assert parse_filer_sic_from_header("<FILER>" * 10_000, 320193) is None
    assert (
        parse_filer_sic_from_header("<FILER>" + "<COMPANY-DATA>" * 10_000 + "</FILER>", 320193)
        is None
    )
    # Non-ASCII latin-1 character (ß expands under upper()) must not shift slice offsets.
    latin1_header = (
        "<SEC-HEADER><CONFORMED-NAME>Straßen AG\n"
        "<FILER><COMPANY-DATA><CIK>0000320193\n<ASSIGNED-SIC>3571\n</COMPANY-DATA></FILER>"
        "</SEC-HEADER>"
    )
    assert parse_filer_sic_from_header(latin1_header, 320193) == SicHierarchy(
        sector=35, industry=357, subindustry=3571
    )


def test_sec_sic_job_captures_historical_transitions_and_dedupes_overflow_pages(
    catalog, field_store_factory
) -> None:
    store = field_store_factory(*sec_sic_field_definitions())
    mara_cik = 1507605
    acc_2020 = "0001493152-20-004558"
    acc_2024_q1 = "0001628280-24-022243"
    acc_2024_q2 = "0001628280-24-034196"
    acc_2025_k = "0001507605-25-000007"

    # submissions["sic"] is today's mutable "6199"; historical headers changed 6794->7374->6199.
    client = _FakeSicClient(
        windows={
            "MARA": (
                FilerWindow(cik=mara_cik, predecessors=(), filed_from=None, filed_before=None),
            )
        },
        docs={
            mara_cik: _submissions_doc(
                "6199",
                [
                    ("10-Q", "2024-05-09", acc_2024_q1),
                    ("10-Q", "2024-08-01", acc_2024_q2),
                    ("10-K", "2025-03-02", acc_2025_k),
                ],
                overflow_files=[
                    {
                        "name": "CIK0001507605-submissions-001.json",
                        "filingFrom": "2019-01-01",
                        "filingTo": "2024-06-01",
                    }
                ],
            )
        },
        pages={
            # Overlaps recent on acc_2024_q1 to verify per-accession deduplication.
            "CIK0001507605-submissions-001.json": _filing_arrays(
                [
                    ("10-K", "2020-03-24", acc_2020),
                    ("10-Q", "2024-05-09", acc_2024_q1),
                ]
            )
        },
        headers={
            (mara_cik, acc_2020): _sgml_header(mara_cik, "6794", acc_2020),
            (mara_cik, acc_2024_q1): _sgml_header(mara_cik, "7374", acc_2024_q1),
            (mara_cik, acc_2024_q2): _sgml_header(mara_cik, "6199", acc_2024_q2),
            (mara_cik, acc_2025_k): _sgml_header(mara_cik, "6199", acc_2025_k),
        },
    )

    with override_coverage_ledger_factory(_NoopCoverageLedger):
        run_sec_sic_job(
            client=client,
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["MARA"],
                start=date(2020, 1, 1),
                end=date(2025, 12, 31),
                write_mode=FieldSeriesWriteMode.INSERT_MISSING,
            ),
        )

    assert [
        (obs.timestamp.date(), obs.value) for obs in _read_series(store, "MARA", SIC_SUBINDUSTRY)
    ] == [
        (date(2020, 3, 24), 6794.0),
        (date(2024, 5, 9), 7374.0),
        (date(2024, 8, 1), 6199.0),
        (date(2025, 3, 2), 6199.0),
    ]
    assert [obs.value for obs in _read_series(store, "MARA", SIC_INDUSTRY)] == [
        679.0,
        737.0,
        619.0,
        619.0,
    ]
    assert [obs.value for obs in _read_series(store, "MARA", SIC_SECTOR)] == [
        67.0,
        73.0,
        61.0,
        61.0,
    ]
    assert client.header_requests.count((mara_cik, acc_2024_q1)) == 1
    avail = catalog.get_availability(SIC_SUBINDUSTRY, "MARA", CLIENT_SEC_SIC)
    assert avail is not None
    assert avail.status is AvailabilityStatus.CACHED
    assert avail.fetch_field_id == SEC_SIC_FETCH_FIELD_ID[SIC_SUBINDUSTRY]


def test_missing_header_or_sic_never_falls_back_to_submissions_sic_or_cofiler(
    catalog, field_store_factory, caplog: pytest.LogCaptureFixture
) -> None:
    store = field_store_factory(*sec_sic_field_definitions())
    client = _FakeSicClient(
        windows={
            "MISSING_HDR": (FilerWindow(10, (), None, None),),
            "ETF_NO_FORMS": (FilerWindow(11, (), None, None),),
            "PARTIAL": (FilerWindow(20, (), None, None),),
        },
        docs={
            # Top-level submissions["sic"] is populated ("6199"), yet header is 404 (None).
            10: _submissions_doc("6199", [("10-K", "2024-02-01", "0000000010-24-000001")]),
            # ETF with no periodic 10-Q/10-K/20-F filings.
            11: _submissions_doc("", [("N-CSR", "2024-02-01", "0000000011-24-000001")]),
            # Two filings: first lacks ASSIGNED-SIC (co-filer has one), second has valid 3571.
            20: _submissions_doc(
                "9999",
                [
                    ("10-Q", "2024-05-01", "0000000020-24-000001"),
                    ("10-K", "2024-11-01", "0000000020-24-000002"),
                ],
            ),
        },
        headers={
            (10, "0000000010-24-000001"): None,
            (20, "0000000020-24-000001"): (
                "<SEC-HEADER>"
                "<FILER><COMPANY-DATA><CIK>0000000020\n</COMPANY-DATA></FILER>"
                "<FILER><COMPANY-DATA><CIK>0000099999\n<ASSIGNED-SIC>4911\n</COMPANY-DATA></FILER>"
                "</SEC-HEADER>"
            ),
            (20, "0000000020-24-000002"): _sgml_header(20, "3571", "0000000020-24-000002"),
        },
    )

    with override_coverage_ledger_factory(_NoopCoverageLedger):
        for unservable in ("MISSING_HDR", "ETF_NO_FORMS"):
            with pytest.raises(SourceCannotServeInstrumentError):
                run_sec_sic_job(
                    client=client,
                    scope=FieldJobScope(
                        store=store,
                        catalog=catalog,
                        instruments=[unservable],
                        start=date(2024, 1, 1),
                        end=date(2024, 12, 31),
                    ),
                )

        with caplog.at_level("INFO"):
            run_sec_sic_job(
                client=client,
                scope=FieldJobScope(
                    store=store,
                    catalog=catalog,
                    instruments=["MISSING_HDR", "ETF_NO_FORMS", "PARTIAL"],
                    start=date(2024, 1, 1),
                    end=date(2024, 12, 31),
                ),
            )

    assert [
        (obs.timestamp.date(), obs.value) for obs in _read_series(store, "PARTIAL", SIC_SUBINDUSTRY)
    ] == [(date(2024, 11, 1), 3571.0)]
    assert any(r.message == "sec_sic_header_missing_or_no_sic" for r in caplog.records)


def test_quiet_window_preserves_existing_series_for_operating_company(
    catalog, field_store_factory
) -> None:
    store = field_store_factory(*sec_sic_field_definitions())
    client = _FakeSicClient(
        windows={"AAPL": (FilerWindow(320193, (), None, None),)},
        docs={320193: _submissions_doc("3571", [("10-K", "2024-11-01", "0000320193-24-000123")])},
        headers={
            (320193, "0000320193-24-000123"): _sgml_header(320193, "3571", "0000320193-24-000123")
        },
    )
    with override_coverage_ledger_factory(_NoopCoverageLedger):
        run_sec_sic_job(
            client=client,
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["AAPL"],
                start=date(2024, 1, 1),
                end=date(2024, 12, 31),
                write_mode=FieldSeriesWriteMode.APPEND_NEWER,
            ),
        )
        # Subsequent daily window between filings has no in-window periodic filings.
        run_sec_sic_job(
            client=client,
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["AAPL"],
                start=date(2025, 1, 1),
                end=date(2025, 1, 15),
                write_mode=FieldSeriesWriteMode.APPEND_NEWER,
            ),
        )
    assert [(obs.timestamp, obs.value) for obs in _read_series(store, "AAPL", SIC_SUBINDUSTRY)] == [
        (datetime(2024, 11, 1, 20, 0, tzinfo=timezone.utc), 3571.0)
    ]


def test_quiet_window_preserves_mega_filer_when_recent_has_only_structured_notes(
    catalog, field_store_factory
) -> None:
    store = field_store_factory(*sec_sic_field_definitions())
    jpm_cik = 19617
    acc_10q = "0000019617-24-000500"
    client = _FakeSicClient(
        windows={"JPM": (FilerWindow(jpm_cik, (), None, None),)},
        docs={
            jpm_cik: _submissions_doc(
                "6021",
                [("424B2", "2025-01-10", "0000019617-25-000001")],
                overflow_files=[
                    {
                        "name": "CIK0000019617-submissions-001.json",
                        "filingFrom": "2024-08-01",
                        "filingTo": "2024-12-31",
                    }
                ],
            )
        },
        pages={
            "CIK0000019617-submissions-001.json": _filing_arrays([("10-Q", "2024-11-01", acc_10q)])
        },
        headers={(jpm_cik, acc_10q): _sgml_header(jpm_cik, "6021", acc_10q)},
    )
    with override_coverage_ledger_factory(_NoopCoverageLedger):
        run_sec_sic_job(
            client=client,
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["JPM"],
                start=date(2024, 1, 1),
                end=date(2024, 12, 31),
                write_mode=FieldSeriesWriteMode.APPEND_NEWER,
            ),
        )
        # Quiet daily window where filings.recent contains only 424B2 structured-note rows.
        run_sec_sic_job(
            client=client,
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=["JPM"],
                start=date(2025, 1, 1),
                end=date(2025, 1, 15),
                write_mode=FieldSeriesWriteMode.APPEND_NEWER,
            ),
        )
    assert [(obs.timestamp, obs.value) for obs in _read_series(store, "JPM", SIC_SUBINDUSTRY)] == [
        (datetime(2024, 11, 1, 20, 0, tzinfo=timezone.utc), 6021.0)
    ]


def _mock_response(status_code: int, content: bytes) -> requests.Response:
    response = requests.Response()
    response.status_code = status_code
    response._content = content
    return response


def test_http_client_fetch_filing_header_url_latin1_missing_and_errors() -> None:
    session = MagicMock(spec=requests.Session)
    limiter = MagicMock()
    contact = "RivusResearch research@rivus.global"
    client = HttpSecXbrlClient(
        user_agent=contact,
        session=session,
        sleep=lambda _: None,
        limiter=limiter,
    )

    # 200 OK decoded as latin-1 (non-UTF-8 byte 0xe9 must decode cleanly).
    latin1_body = b"<SEC-HEADER><CONFORMED-NAME>Caf\xe9 Corp\n<ASSIGNED-SIC>5812\n</SEC-HEADER>"
    session.get.return_value = _mock_response(200, latin1_body)
    text = client.fetch_filing_header(320193, "0000320193-26-000026")
    assert text == latin1_body.decode("latin-1")
    assert "Café Corp" in text
    assert limiter.wait.call_count == 1
    called_url = session.get.call_args.args[0]
    assert called_url == (
        "https://www.sec.gov/Archives/edgar/data/320193/"
        "000032019326000026/0000320193-26-000026.hdr.sgml"
    )
    assert session.get.call_args.kwargs["headers"] == {"User-Agent": contact}

    # HTTP 404 -> None.
    session.get.return_value = _mock_response(404, b"Not Found")
    assert client.fetch_filing_header(320193, "0000320193-26-000026") is None

    # S3 403 AccessDenied -> None.
    session.get.return_value = _mock_response(403, b"<Error><Code>AccessDenied</Code></Error>")
    assert client.fetch_filing_header(320193, "0000320193-26-000026") is None

    # Non-S3 403 (e.g. WAF/rate-limit block) -> raises HttpStatusError.
    session.get.return_value = _mock_response(403, b"Request blocked by policy")
    with pytest.raises(HttpStatusError) as exc_info:
        client.fetch_filing_header(320193, "0000320193-26-000026")
    assert exc_info.value.http_status == 403

    # Transient 503 exhausted -> raises HttpStatusError.
    session.get.return_value = _mock_response(503, b"Service Unavailable")
    with pytest.raises(HttpStatusError) as exc_info:
        client.fetch_filing_header(320193, "0000320193-26-000026")
    assert exc_info.value.http_status == 503

    # Path traversal / invalid CIK (including bool) rejected before HTTP call.
    with pytest.raises(ValueError):
        client.fetch_filing_header(320193, "../etc/passwd")
    with pytest.raises(ValueError):
        client.fetch_filing_header(0, "0000320193-26-000026")
    with pytest.raises(ValueError):
        client.fetch_filing_header(True, "0000320193-26-000026")


def test_sec_sic_source_provenance_ids_and_non_blocking_cutover() -> None:
    assert SEC_SIC_SOURCE.current_fetch_field_ids == ()
    assert set(SEC_SIC_FETCH_FIELD_ID) == set(SEC_SIC_FIELD_NAMES)
    for field_name in SEC_SIC_FIELD_NAMES:
        fetch_id = SEC_SIC_FETCH_FIELD_ID[field_name]
        assert fetch_id.startswith("hdr.sgml:ASSIGNED-SIC")
        assert "submissions.sic" not in fetch_id


def test_sec_sic_field_descriptions_omit_raw_header_extension() -> None:
    defs = sec_sic_field_definitions()
    assert {defn.name for defn in defs} == set(SEC_SIC_FIELD_NAMES)
    for defn in defs:
        assert "hdr.sgml" not in defn.description.lower()
        assert "from SEC EDGAR periodic filing headers" in defn.description


def test_sec_sic_annual_20f_freshness_policy_and_readiness() -> None:
    assert isinstance(FIELD_MAX_AGE_DAYS_BY_NAME, MappingProxyType)
    assert set(FIELD_MAX_AGE_DAYS_BY_NAME) == set(SEC_SIC_FIELD_NAMES)

    sic_defs = {defn.name: defn for defn in sec_sic_field_definitions()}
    assert set(sic_defs) == set(SEC_SIC_FIELD_NAMES)
    for defn in sic_defs.values():
        assert defn.cadence is FieldCadence.QUARTERLY
        assert freshness_policy_for(defn) == FieldFreshnessPolicy(
            live_capable=True,
            max_age_days=ANNUAL_FILING_FIELD_MAX_AGE_DAYS,
        )

    # Override applies only to QUARTERLY fields; BAR, EVENT, and DAILY keep their own rules.
    assert freshness_policy_for(
        FieldDefinition(
            name=SIC_SECTOR,
            cadence=FieldCadence.BAR,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description="bar precedence check",
        )
    ) == FieldFreshnessPolicy(live_capable=False, max_age_days=None)
    assert freshness_policy_for(
        FieldDefinition(
            name=SIC_SECTOR,
            cadence=FieldCadence.DAILY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description="daily precedence check",
        )
    ) == FieldFreshnessPolicy(live_capable=True, max_age_days=DAILY_FIELD_MAX_AGE_DAYS)
    with pytest.raises(KeyError, match=SIC_SECTOR):
        freshness_policy_for(
            FieldDefinition(
                name=SIC_SECTOR,
                cadence=FieldCadence.EVENT,
                alignment_policy=AlignmentPolicy.FFILL,
                carry=UNBOUNDED_CARRY,
                description="event precedence check",
            )
        )

    today_utc = date(2027, 1, 1)

    def _stamp(age_days: int) -> datetime:
        return datetime(
            *(today_utc - timedelta(days=age_days)).timetuple()[:3],
            20,
            0,
            tzinfo=timezone.utc,
        )

    obs_by_inst = {
        "ANNUAL_221D": _stamp(221),
        "ANNUAL_303D": _stamp(303),
        "BOUNDARY_400D": _stamp(400),
        "STALE_401D": _stamp(401),
        "NULL_SERIES": None,
    }
    instruments = (*obs_by_inst.keys(), "UNCOVERED")
    covered = frozenset(
        (field_name, inst) for field_name in SEC_SIC_FIELD_NAMES for inst in obs_by_inst
    )

    findings = evaluate_field_readiness(
        sic_defs,
        covered,
        instruments,
        lambda _, inst: obs_by_inst[inst],
        today_utc,
    )
    by_key = {(f.field_name, f.instrument_id): f for f in findings}
    for field_name in SEC_SIC_FIELD_NAMES:
        for fresh_inst, expected_age in (
            ("ANNUAL_221D", 221),
            ("ANNUAL_303D", 303),
            ("BOUNDARY_400D", 400),
        ):
            finding = by_key[(field_name, fresh_inst)]
            assert finding.status is FieldReadinessStatus.FRESH
            assert finding.age_days == expected_age
            assert finding.max_age_days == ANNUAL_FILING_FIELD_MAX_AGE_DAYS

        stale = by_key[(field_name, "STALE_401D")]
        assert stale.status is FieldReadinessStatus.STALE
        assert stale.age_days == 401
        assert stale.max_age_days == ANNUAL_FILING_FIELD_MAX_AGE_DAYS

        for missing_inst in ("NULL_SERIES", "UNCOVERED"):
            assert by_key[(field_name, missing_inst)].status is FieldReadinessStatus.MISSING

    # Non-overridden QUARTERLY fields retain the 135-day bound.
    roe_def = {defn.name: defn for defn in xbrl_field_definitions()}[XBRL_ROE]
    assert freshness_policy_for(roe_def) == FieldFreshnessPolicy(
        live_capable=True,
        max_age_days=QUARTERLY_FIELD_MAX_AGE_DAYS,
    )
    roe_findings = evaluate_field_readiness(
        {XBRL_ROE: roe_def},
        frozenset({(XBRL_ROE, "Q_135D"), (XBRL_ROE, "Q_136D")}),
        ("Q_135D", "Q_136D"),
        lambda _, inst: _stamp(135 if inst == "Q_135D" else 136),
        today_utc,
    )
    roe_by_inst = {f.instrument_id: f for f in roe_findings}
    assert roe_by_inst["Q_135D"].status is FieldReadinessStatus.FRESH
    assert roe_by_inst["Q_136D"].status is FieldReadinessStatus.STALE

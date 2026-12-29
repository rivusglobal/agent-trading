"""Unit tests for SEC Form 13F stock-only v2 provenance stamp."""

from __future__ import annotations

import io
import zipfile
from datetime import date, timedelta
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.sec import sec_13f_job
from rivus.adapters.sec.constant import (
    SEC_13F_FIELD_NAMES,
    SEC_13F_INSTITUTIONAL_HOLDER_COUNT,
    SEC_13F_INSTITUTIONAL_SHARES_HELD,
    SEC_13F_SHARES_FETCH_FIELD_ID,
)
from rivus.adapters.sec.crosswalk_overlay_store import OVERLAY_KEY
from rivus.adapters.sec.cusip_crosswalk import load_cusip_crosswalk
from rivus.adapters.sec.sec_13f_source import SOURCE as SEC_13F_SOURCE
from rivus.adapters.sec.sec_13f_source import sec_13f_field_definitions
from rivus.core.infra.storage.store import StorageBackend
from rivus.core.market_data.catalog.field_store import (
    FieldCatalogStore,
    builtin_bar_field_definitions,
)
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.store import FieldStore, FieldStoreLocation
from rivus.core.market_data.fields.ingestion.constant import CLIENT_SEC_13F
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import read_full_series
from rivus.core.market_data.fields.ingestion.source_manifest import (
    ClientKey,
    IngestionContext,
    IngestionRequest,
    SharedClientPool,
)
from tests.v3.fields.ingestion.conftest import InMemoryCatalogBackend


class _NoopCoverageLedger:
    def record(self, *_args: object, **_kwargs: object) -> None:
        return None

    def record_content(self, *_args: object, **_kwargs: object) -> None:
        return None

    def swap_content(self, *_args: object, **_kwargs: object) -> bool:
        return True

    def content_of(self, *_args: object, **_kwargs: object) -> dict[str, object]:
        return {}

    def coverage_of(self, *_args: object, **_kwargs: object) -> dict[str, tuple[object, ...]]:
        return {}


def _make_field_store(tmp_path: Path) -> FieldStore:
    definitions = {defn.name: defn for defn in builtin_bar_field_definitions()}
    for defn in sec_13f_field_definitions():
        definitions[defn.name] = defn
    return FieldStore(definitions, location=FieldStoreLocation(root=tmp_path / "fields"))


def _make_13f_zip(quarter_end: date, cusip: str) -> bytes:
    filed = f"{quarter_end + timedelta(days=41):%d-%b-%Y}".upper()
    period = f"{quarter_end:%d-%b-%Y}".upper()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr(
            "SUBMISSION.tsv",
            "ACCESSION_NUMBER\tFILING_DATE\tSUBMISSIONTYPE\tCIK\tPERIODOFREPORT\n"
            f"a1\t{filed}\t13F-HR\t1001\t{period}\n"
            f"a2\t{filed}\t13F-HR\t1002\t{period}\n"
            f"a3\t{filed}\t13F-HR\t1003\t{period}\n",
        )
        archive.writestr("COVERPAGE.tsv", "ACCESSION_NUMBER\tAMENDMENTTYPE\na1\t\na2\t\na3\t\n")
        archive.writestr(
            "INFOTABLE.tsv",
            "ACCESSION_NUMBER\tCUSIP\tSSHPRNAMT\tSSHPRNAMTTYPE\tPUTCALL\n"
            f"a1\t{cusip}\t1200\tSH\t\n"
            f"a2\t{cusip}\t300\tSH\t\n"
            f"a2\t{cusip}\t500\tSH\tCall\n"
            f"a3\t{cusip}\t900\tPRN\t\n",
        )
    return buf.getvalue()


def test_sec_13f_fetch_field_id_constant_is_stock_only_v2() -> None:
    assert SEC_13F_SHARES_FETCH_FIELD_ID == "SSHPRNAMT:stock_only_v2"
    assert tuple(defn.name for defn in SEC_13F_SOURCE.field_definitions) == SEC_13F_FIELD_NAMES


def test_sec_13f_run_source_stamps_stock_only_v2_availability_and_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "rivus.core.market_data.coverage_ledger_hook._factory", lambda: _NoopCoverageLedger()
    )
    quarter_end = date(2026, 3, 31)
    cusip = "999990906"
    backend = LocalStorageBackend(tmp_path / "cold")
    backend.write_bytes(
        OVERLAY_KEY,
        (
            "cusip,ticker,issuer_name,provenance,date_resolved,verified_via\r\n"
            f"{cusip},TSLA,Tesla Inc,openfigi,2026-06-01,\r\n"
        ).encode("utf-8"),
    )
    crosswalk = load_cusip_crosswalk(backend)
    store = _make_field_store(tmp_path)
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))

    clients = SharedClientPool()
    clients.get(ClientKey.SEC_CUSIP_CROSSWALK, lambda: crosswalk)
    clients.get(ClientKey.SEC_13F_ZIPS, lambda: lambda _token: _make_13f_zip(quarter_end, cusip))

    ctx = IngestionContext(
        store=store,
        catalog=catalog,
        clients=clients,
        ports=MagicMock(),
    )
    outcome = sec_13f_job.run_source(
        IngestionRequest(
            instruments=("TSLA",),
            window=(quarter_end, quarter_end),
            as_of=None,
        ),
        ctx,
    )

    assert outcome.client == CLIENT_SEC_13F
    assert outcome.field_names == SEC_13F_FIELD_NAMES
    shares = read_full_series(store, "TSLA", SEC_13F_INSTITUTIONAL_SHARES_HELD)
    holders = read_full_series(store, "TSLA", SEC_13F_INSTITUTIONAL_HOLDER_COUNT)
    assert [obs.value for obs in shares] == [1500.0]
    assert [obs.value for obs in holders] == [2.0]

    for field_name in SEC_13F_FIELD_NAMES:
        row = catalog.get_availability(field_name, "TSLA", CLIENT_SEC_13F)
        assert row is not None
        assert row.status is AvailabilityStatus.CACHED
        assert row.fetch_field_id == "SSHPRNAMT:stock_only_v2"


def test_run_sec_13f_job_direct_stamps_stock_only_v2_fetch_field_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "rivus.core.market_data.coverage_ledger_hook._factory", lambda: _NoopCoverageLedger()
    )
    quarter_end = date(2026, 3, 31)
    cusip = "999991904"
    backend = LocalStorageBackend(tmp_path / "cold")
    backend.write_bytes(
        OVERLAY_KEY,
        (
            "cusip,ticker,issuer_name,provenance,date_resolved,verified_via\r\n"
            f"{cusip},BRK.B,Berkshire Hathaway Inc,openfigi,2026-06-01,\r\n"
        ).encode("utf-8"),
    )
    crosswalk = load_cusip_crosswalk(backend)
    store = _make_field_store(tmp_path)
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))

    sec_13f_job.run_sec_13f_job(
        fetch_zip=lambda _token: _make_13f_zip(quarter_end, cusip),
        scope=FieldJobScope(
            store=store,
            catalog=catalog,
            instruments=["BRK-B"],
            start=quarter_end,
            end=quarter_end,
        ),
        as_of=date(2026, 7, 1),
        crosswalk=crosswalk,
    )

    for field_name in SEC_13F_FIELD_NAMES:
        row = catalog.get_availability(field_name, "BRK-B", CLIENT_SEC_13F)
        assert row is not None
        assert row.fetch_field_id == SEC_13F_SHARES_FETCH_FIELD_ID == "SSHPRNAMT:stock_only_v2"

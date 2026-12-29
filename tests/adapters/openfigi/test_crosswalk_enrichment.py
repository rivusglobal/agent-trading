"""Unit tests for OpenFIGI CUSIP crosswalk batch enrichment and CLI."""

from __future__ import annotations

import csv
import io
import logging
import traceback
import zipfile
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import cast

import pytest
import requests

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.openfigi.client import OpenFigiCusipClient
from rivus.adapters.openfigi.constant import (
    OPENFIGI_API_KEY_ENV,
    OPENFIGI_API_KEY_JOBS_PER_REQUEST,
    OPENFIGI_MIN_REQUEST_INTERVAL_SECONDS,
)
from rivus.adapters.openfigi.crosswalk_enrichment import (
    OpenFigiOverlayEnrichmentConfig,
    enrich_cusip_overlay_with_openfigi,
    extract_13f_stock_cusips,
    is_valid_cusip,
    normalize_cusip,
)
from rivus.adapters.sec.crosswalk_overlay_store import OVERLAY_KEY, OverlayCusipCrosswalkStore
from rivus.core.market_data.fields.ingestion.constant import (
    CROSSWALK_PROVENANCE_OPENFIGI,
    OPENFIGI_JOBS_PER_REQUEST,
)
from scripts.build_openfigi_cusip_overlay import run_cli

_TEST_TODAY = date(2026, 12, 28)
_SECRET_KEY = "openfigi-super-secret-key-987654321"


class _FakeResponse:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> object:
        return self._payload


class _FakePostSession:
    def __init__(self, handler: Callable[[list[dict[str, object]]], _FakeResponse]) -> None:
        self._handler = handler
        self.posts: list[list[dict[str, object]]] = []
        self.headers_seen: list[dict[str, str]] = []

    def post(
        self,
        _url: str,
        *,
        json: list[dict[str, object]],
        headers: dict[str, str],
        timeout: float,
    ) -> _FakeResponse:
        del timeout
        self.posts.append(list(json))
        self.headers_seen.append(dict(headers))
        return self._handler(json)


def _write_packaged_csv(path: Path, rows: list[tuple[str, str, str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\r\n")
        writer.writerow(
            ("cusip", "ticker", "issuer_name", "provenance", "date_resolved", "verified_via")
        )
        for cusip, ticker, issuer, provenance in rows:
            writer.writerow((cusip, ticker, issuer, provenance, "", "unit-test"))
    return path


def _read_overlay_rows(backend: LocalStorageBackend) -> dict[str, dict[str, str]]:
    if not backend.exists(OVERLAY_KEY):
        return {}
    text = backend.read_bytes(OVERLAY_KEY).decode("utf-8")
    return {row["cusip"]: row for row in csv.DictReader(io.StringIO(text, newline=""))}


def test_openfigi_client_chunks_at_100_with_api_key_and_10_keyless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def ok_handler(jobs: list[dict[str, object]]) -> _FakeResponse:
        return _FakeResponse(
            200,
            [
                {"data": [{"ticker": f"T{idx}", "securityType2": "Common Stock"}]}
                for idx, _ in enumerate(jobs)
            ],
        )

    monkeypatch.delenv(OPENFIGI_API_KEY_ENV, raising=False)
    keyless_session = _FakePostSession(ok_handler)
    keyless_sleeps: list[float] = []
    keyless_client = OpenFigiCusipClient(
        session=cast(requests.Session, keyless_session),
        sleep=keyless_sleeps.append,
        monotonic=lambda: 0.0,
    )
    assert keyless_client.has_api_key is False
    assert keyless_client.batch_size == OPENFIGI_JOBS_PER_REQUEST == 10

    keyless_cusips = [f"1000000{idx:02d}" for idx in range(25)]
    keyless_mapped = keyless_client.map_cusips(keyless_cusips)
    assert len(keyless_mapped) == 25
    assert [len(batch) for batch in keyless_session.posts] == [10, 10, 5]
    assert all("X-OPENFIGI-APIKEY" not in hdr for hdr in keyless_session.headers_seen)
    assert keyless_sleeps == [OPENFIGI_MIN_REQUEST_INTERVAL_SECONDS] * 2

    monkeypatch.setenv(OPENFIGI_API_KEY_ENV, _SECRET_KEY)
    keyed_session = _FakePostSession(ok_handler)
    keyed_sleeps: list[float] = []
    keyed_client = OpenFigiCusipClient(
        session=cast(requests.Session, keyed_session),
        sleep=keyed_sleeps.append,
        monotonic=lambda: 0.0,
    )
    assert keyed_client.has_api_key is True
    assert keyed_client.batch_size == OPENFIGI_API_KEY_JOBS_PER_REQUEST == 100
    assert _SECRET_KEY not in repr(keyed_client)

    keyed_cusips = [f"200000{idx:03d}" for idx in range(125)]
    keyed_mapped = keyed_client.map_cusips(keyed_cusips)
    assert len(keyed_mapped) == 125
    assert [len(batch) for batch in keyed_session.posts] == [100, 25]
    assert all(hdr.get("X-OPENFIGI-APIKEY") == _SECRET_KEY for hdr in keyed_session.headers_seen)
    assert keyed_sleeps == [OPENFIGI_MIN_REQUEST_INTERVAL_SECONDS]


def test_enrich_skips_packaged_and_overlay_tickers_and_preserves_existing_rows(
    tmp_path: Path,
) -> None:
    packaged = _write_packaged_csv(
        tmp_path / "packaged.csv",
        [("037833100", "AAPL", "Apple Inc", "hand_verified")],
    )
    backend = LocalStorageBackend(tmp_path / "cold")
    backend.write_bytes(
        OVERLAY_KEY,
        (
            "cusip,ticker,issuer_name,provenance,date_resolved,verified_via\r\n"
            "594918104,MSFT,Microsoft Corp,polygon,2026-12-13,existing-proof\r\n"
        ).encode("utf-8"),
    )
    store = OverlayCusipCrosswalkStore(backend, packaged_path=packaged)

    responses: dict[str, str] = {
        "111111111": "AAPL",
        "88160R101": "TSLA",
        "084670702": "BRK/B",
        "999999991": "OTHER",
    }

    def handler(jobs: list[dict[str, object]]) -> _FakeResponse:
        out: list[dict[str, object]] = []
        for job in jobs:
            ticker = responses.get(str(job["idValue"]))
            if ticker is None:
                out.append({"warning": "No identifier found."})
            else:
                out.append({"data": [{"ticker": ticker, "securityType2": "Common Stock"}]})
        return _FakeResponse(200, out)

    session = _FakePostSession(handler)
    client = OpenFigiCusipClient(
        api_key="",
        session=cast(requests.Session, session),
        sleep=lambda _: None,
        monotonic=lambda: 0.0,
    )
    result = enrich_cusip_overlay_with_openfigi(
        client=client,
        store=store,
        cusips=["037833100", "594918104", "111111111", "88160R101", "084670702", "999999991"],
        config=OpenFigiOverlayEnrichmentConfig(
            today=_TEST_TODAY,
            target_tickers=frozenset({"AAPL", "MSFT", "TSLA", "BRK.B"}),
        ),
    )

    assert result.skipped_existing_cusips == 2
    assert result.skipped_existing_tickers == 2
    assert result.skipped_out_of_scope == 1
    assert result.queried_cusips == 4
    assert result.written_rows == 2
    assert dict(result.mapped) == {"88160R101": "TSLA", "084670702": "BRK-B"}

    # Existing packaged and overlay CUSIPs were never sent to OpenFIGI.
    queried_ids = [str(job["idValue"]) for batch in session.posts for job in batch]
    assert "037833100" not in queried_ids
    assert "594918104" not in queried_ids

    overlay = _read_overlay_rows(backend)
    assert set(overlay) == {"594918104", "88160R101", "084670702"}
    assert overlay["594918104"] == {
        "cusip": "594918104",
        "ticker": "MSFT",
        "issuer_name": "Microsoft Corp",
        "provenance": "polygon",
        "date_resolved": "2026-12-13",
        "verified_via": "existing-proof",
    }
    assert overlay["88160R101"]["ticker"] == "TSLA"
    assert overlay["88160R101"]["provenance"] == CROSSWALK_PROVENANCE_OPENFIGI
    assert overlay["88160R101"]["date_resolved"] == _TEST_TODAY.isoformat()
    assert overlay["084670702"]["ticker"] == "BRK-B"
    assert "037833100" not in overlay
    assert "111111111" not in overlay

    # Re-running with the same target set short-circuits with zero OpenFIGI calls.
    calls_before = len(session.posts)
    rerun = enrich_cusip_overlay_with_openfigi(
        client=client,
        store=OverlayCusipCrosswalkStore(backend, packaged_path=packaged),
        cusips=["88160R101", "084670702", "999999991"],
        config=OpenFigiOverlayEnrichmentConfig(
            today=_TEST_TODAY,
            target_tickers=frozenset({"AAPL", "MSFT", "TSLA", "BRK-B"}),
        ),
    )
    assert len(session.posts) == calls_before
    assert rerun.queried_cusips == 0
    assert rerun.written_rows == 0
    assert rerun.skipped_existing_tickers == 4


def test_enrich_dry_run_performs_zero_writes(tmp_path: Path) -> None:
    packaged = _write_packaged_csv(tmp_path / "packaged.csv", [])
    backend = LocalStorageBackend(tmp_path / "cold")
    store = OverlayCusipCrosswalkStore(backend, packaged_path=packaged)

    session = _FakePostSession(
        lambda jobs: _FakeResponse(
            200,
            [{"data": [{"ticker": "TSLA", "securityType2": "Common Stock"}]} for _ in jobs],
        )
    )
    client = OpenFigiCusipClient(
        api_key="",
        session=cast(requests.Session, session),
        sleep=lambda _: None,
        monotonic=lambda: 0.0,
    )

    result = enrich_cusip_overlay_with_openfigi(
        client=client,
        store=store,
        cusips=["88160R101"],
        config=OpenFigiOverlayEnrichmentConfig(
            today=_TEST_TODAY,
            target_tickers=frozenset({"TSLA"}),
            dry_run=True,
        ),
    )

    assert result.dry_run is True
    assert dict(result.mapped) == {"88160R101": "TSLA"}
    assert result.written_rows == 0
    assert backend.exists(OVERLAY_KEY) is False


def test_enrich_handles_unmapped_partial_and_malformed_cusips(tmp_path: Path) -> None:
    assert is_valid_cusip("88160R101") is True
    assert is_valid_cusip("IE00BZ12WP82") is True
    assert normalize_cusip(" 88160r101 ") == "88160R101"
    assert is_valid_cusip("000000000") is False
    assert is_valid_cusip("BAD") is False
    assert is_valid_cusip("") is False

    packaged = _write_packaged_csv(tmp_path / "packaged.csv", [])
    backend = LocalStorageBackend(tmp_path / "cold")
    store = OverlayCusipCrosswalkStore(backend, packaged_path=packaged)

    def partial_handler(jobs: list[dict[str, object]]) -> _FakeResponse:
        out: list[dict[str, object]] = []
        for job in jobs:
            cusip = str(job["idValue"])
            if cusip == "88160R101":
                out.append({"data": [{"ticker": "TSLA", "securityType2": "Common Stock"}]})
            elif cusip == "78409V104":
                out.append({"data": [{"ticker": "SPG", "securityType2": "REIT"}]})
            elif cusip == "123456789":
                out.append(
                    {
                        "data": [
                            {"ticker": "AAA", "securityType2": "Common Stock"},
                            {"ticker": "BBB", "securityType2": "Common Stock"},
                        ]
                    }
                )
            else:
                out.append({"warning": "No identifier found."})
        return _FakeResponse(200, out)

    session = _FakePostSession(partial_handler)
    client = OpenFigiCusipClient(
        api_key="",
        session=cast(requests.Session, session),
        sleep=lambda _: None,
        monotonic=lambda: 0.0,
    )

    result = enrich_cusip_overlay_with_openfigi(
        client=client,
        store=store,
        cusips=["", "TOO-SHORT", "000000000", "88160r101", "78409V104", "123456789", "987654321"],
        config=OpenFigiOverlayEnrichmentConfig(today=_TEST_TODAY, target_tickers=None),
    )

    assert result.malformed_cusips == 3
    assert result.queried_cusips == 4
    assert result.unmapped_cusips == 2
    assert result.written_rows == 2
    assert dict(result.mapped) == {"88160R101": "TSLA", "78409V104": "SPG"}

    overlay = _read_overlay_rows(backend)
    assert set(overlay) == {"88160R101", "78409V104"}
    assert all(is_valid_cusip(cusip) for cusip in overlay)


def test_enrich_fails_loud_on_rate_limit_without_leaking_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv(OPENFIGI_API_KEY_ENV, _SECRET_KEY)
    packaged = _write_packaged_csv(tmp_path / "packaged.csv", [])
    backend = LocalStorageBackend(tmp_path / "cold")
    store = OverlayCusipCrosswalkStore(backend, packaged_path=packaged)

    post_count = 0

    def rate_limit_second_chunk(jobs: list[dict[str, object]]) -> _FakeResponse:
        nonlocal post_count
        post_count += 1
        if post_count == 1:
            return _FakeResponse(
                200,
                [
                    {"data": [{"ticker": f"SYM{i}", "securityType2": "Common Stock"}]}
                    for i, _ in enumerate(jobs)
                ],
            )
        return _FakeResponse(429, {"error": f"Rate limit exceeded for {_SECRET_KEY}"})

    session = _FakePostSession(rate_limit_second_chunk)
    client = OpenFigiCusipClient(
        session=cast(requests.Session, session),
        sleep=lambda _: None,
        monotonic=lambda: 0.0,
    )
    cusips = [f"300000{idx:03d}" for idx in range(105)]

    with caplog.at_level(logging.INFO):
        with pytest.raises(ConnectionError, match="HTTP 429") as caught:
            enrich_cusip_overlay_with_openfigi(
                client=client,
                store=store,
                cusips=cusips,
                config=OpenFigiOverlayEnrichmentConfig(today=_TEST_TODAY, target_tickers=None),
            )

    assert _SECRET_KEY not in str(caught.value)
    assert _SECRET_KEY not in "".join(traceback.format_exception(caught.value))
    assert _SECRET_KEY not in caplog.text
    assert _SECRET_KEY not in repr(client)
    # Chunk 1 (100 rows) persisted atomically before chunk 2 failed, so re-running resumes cleanly.
    assert len(_read_overlay_rows(backend)) == 100


def test_extract_13f_stock_cusips_and_cli_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(OPENFIGI_API_KEY_ENV, _SECRET_KEY)
    zip_path = tmp_path / "01sep2026-30nov2026_form13f.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(
            "nested/INFOTABLE.tsv",
            "ACCESSION_NUMBER\tCUSIP\tSSHPRNAMT\tSSHPRNAMTTYPE\tPUTCALL\n"
            "a1\t88160R101\t1000\tSH\t\n"
            "a2\t084670702\t500\tSH\t\n"
            "a3\t555555555\t200\tSH\tCall\n"
            "a4\t666666666\t300\tPRN\t\n"
            "a5\t000000000\t100\tSH\t\n",
        )

    assert extract_13f_stock_cusips(zip_path.read_bytes()) == ("084670702", "88160R101")

    packaged = _write_packaged_csv(tmp_path / "packaged.csv", [])
    backend = LocalStorageBackend(tmp_path / "cold")
    store = OverlayCusipCrosswalkStore(backend, packaged_path=packaged)

    mapping = {"88160R101": "TSLA", "084670702": "BRK/B"}
    session = _FakePostSession(
        lambda jobs: _FakeResponse(
            200,
            [
                {
                    "data": [
                        {"ticker": mapping[str(job["idValue"])], "securityType2": "Common Stock"}
                    ]
                }
                for job in jobs
            ],
        )
    )
    client = OpenFigiCusipClient(
        session=cast(requests.Session, session),
        sleep=lambda _: None,
        monotonic=lambda: 0.0,
    )

    with caplog.at_level(logging.INFO):
        dry = run_cli(
            [
                "--13f-zip",
                str(zip_path),
                "--symbols",
                "TSLA",
                "BRK-B",
                "--limit",
                "1",
                "--dry-run",
                "--date",
                _TEST_TODAY.isoformat(),
            ],
            client=client,
            store=store,
        )
        assert dry.dry_run is True
        assert dry.queried_cusips == 1
        assert dry.written_rows == 0
        assert backend.exists(OVERLAY_KEY) is False

        applied = run_cli(
            [
                "--13f-zip",
                str(zip_path),
                "--symbols",
                "TSLA",
                "BRK-B",
                "--date",
                _TEST_TODAY.isoformat(),
            ],
            client=client,
            store=store,
        )
        assert applied.dry_run is False
        assert applied.written_rows == 2
        assert dict(applied.mapped) == {"084670702": "BRK-B", "88160R101": "TSLA"}

    captured = capsys.readouterr()
    assert _SECRET_KEY not in caplog.text
    assert _SECRET_KEY not in captured.out
    assert _SECRET_KEY not in captured.err
    assert set(_read_overlay_rows(backend)) == {"084670702", "88160R101"}


@pytest.mark.parametrize(
    ("filename", "content", "expected_cusips"),
    [
        (
            "uppercase.csv",
            "CUSIP,TICKER\n88160R101,TSLA\n\n,EMPTY\n084670702,BRK-B\n",
            {"88160R101", "084670702"},
        ),
        (
            "padded.csv",
            " cusip , name \n 88160R101 , Tesla Inc \n , \n 084670702 , Berkshire \n",
            {"88160R101", "084670702"},
        ),
        (
            "quoted.csv",
            '"NAME","CUSIP"\n"Tesla, Inc.","88160R101"\n"Berkshire Hathaway, Inc.", "084670702"\n',
            {"88160R101", "084670702"},
        ),
        (
            "plain.txt",
            "88160R101\n\n  084670702  \n",
            {"88160R101", "084670702"},
        ),
    ],
)
def test_cli_cusips_file_formats(
    tmp_path: Path,
    filename: str,
    content: str,
    expected_cusips: set[str],
) -> None:
    cusips_file = tmp_path / filename
    cusips_file.write_text(content, encoding="utf-8")

    packaged = _write_packaged_csv(tmp_path / "packaged.csv", [])
    backend = LocalStorageBackend(tmp_path / "cold")
    store = OverlayCusipCrosswalkStore(backend, packaged_path=packaged)

    mapping = {"88160R101": "TSLA", "084670702": "BRK/B"}
    session = _FakePostSession(
        lambda jobs: _FakeResponse(
            200,
            [
                {
                    "data": [
                        {"ticker": mapping[str(job["idValue"])], "securityType2": "Common Stock"}
                    ]
                }
                for job in jobs
            ],
        )
    )
    client = OpenFigiCusipClient(
        api_key="",
        session=cast(requests.Session, session),
        sleep=lambda _: None,
        monotonic=lambda: 0.0,
    )

    result = run_cli(
        [
            "--cusips-file",
            str(cusips_file),
            "--symbols",
            "TSLA",
            "BRK-B",
            "--date",
            _TEST_TODAY.isoformat(),
        ],
        client=client,
        store=store,
    )

    assert result.malformed_cusips == 0
    assert result.written_rows == len(expected_cusips)
    assert set(result.mapped) == expected_cusips
    assert set(_read_overlay_rows(backend)) == expected_cusips


def test_enrich_multi_chunk_stops_early_and_avoids_duplicate_tickers(tmp_path: Path) -> None:
    packaged = _write_packaged_csv(tmp_path / "packaged.csv", [])
    backend = LocalStorageBackend(tmp_path / "cold")
    store = OverlayCusipCrosswalkStore(backend, packaged_path=packaged)

    chunk1 = [f"1000000{idx:02d}" for idx in range(10)]
    chunk2 = [f"2000000{idx:02d}" for idx in range(10)]
    chunk3 = [f"3000000{idx:02d}" for idx in range(5)]

    responses: dict[str, str] = {
        chunk1[0]: "TSLA",
        chunk2[0]: "TSLA",
        chunk2[1]: "NVDA",
        chunk3[0]: "META",
    }

    def handler(jobs: list[dict[str, object]]) -> _FakeResponse:
        out: list[dict[str, object]] = []
        for job in jobs:
            ticker = responses.get(str(job["idValue"]))
            if ticker is None:
                out.append({"warning": "No identifier found."})
            else:
                out.append({"data": [{"ticker": ticker, "securityType2": "Common Stock"}]})
        return _FakeResponse(200, out)

    session = _FakePostSession(handler)
    client = OpenFigiCusipClient(
        api_key="",
        session=cast(requests.Session, session),
        sleep=lambda _: None,
        monotonic=lambda: 0.0,
    )

    result = enrich_cusip_overlay_with_openfigi(
        client=client,
        store=store,
        cusips=[*chunk1, *chunk2, *chunk3],
        config=OpenFigiOverlayEnrichmentConfig(
            today=_TEST_TODAY,
            target_tickers=frozenset({"TSLA", "NVDA"}),
        ),
    )

    assert result.queried_cusips == 20
    assert result.written_rows == 2
    assert dict(result.mapped) == {chunk1[0]: "TSLA", chunk2[1]: "NVDA"}
    overlay = _read_overlay_rows(backend)
    assert set(overlay) == {chunk1[0], chunk2[1]}
    assert chunk2[0] not in overlay
    queried_ids = {str(job["idValue"]) for batch in session.posts for job in batch}
    assert queried_ids == set(chunk1) | set(chunk2)
    assert not (queried_ids & set(chunk3))

    unscoped_backend = LocalStorageBackend(tmp_path / "cold-unscoped")
    unscoped_store = OverlayCusipCrosswalkStore(unscoped_backend, packaged_path=packaged)
    unscoped_session = _FakePostSession(handler)
    unscoped_client = OpenFigiCusipClient(
        api_key="",
        session=cast(requests.Session, unscoped_session),
        sleep=lambda _: None,
        monotonic=lambda: 0.0,
    )
    unscoped = enrich_cusip_overlay_with_openfigi(
        client=unscoped_client,
        store=unscoped_store,
        cusips=[*chunk1, *chunk2],
        config=OpenFigiOverlayEnrichmentConfig(today=_TEST_TODAY, target_tickers=None),
    )
    assert unscoped.written_rows == 2
    assert dict(unscoped.mapped) == {chunk1[0]: "TSLA", chunk2[1]: "NVDA"}
    assert set(_read_overlay_rows(unscoped_backend)) == {chunk1[0], chunk2[1]}


def test_enrich_hand_verified_empty_ticker_reports_zero_written_rows(tmp_path: Path) -> None:
    packaged = _write_packaged_csv(
        tmp_path / "packaged.csv",
        [("123456789", "", "Delisted Corp", "hand_verified")],
    )
    backend = LocalStorageBackend(tmp_path / "cold")
    store = OverlayCusipCrosswalkStore(backend, packaged_path=packaged)

    session = _FakePostSession(
        lambda jobs: _FakeResponse(
            200,
            [{"data": [{"ticker": "TSLA", "securityType2": "Common Stock"}]} for _ in jobs],
        )
    )
    client = OpenFigiCusipClient(
        api_key="",
        session=cast(requests.Session, session),
        sleep=lambda _: None,
        monotonic=lambda: 0.0,
    )

    result = enrich_cusip_overlay_with_openfigi(
        client=client,
        store=store,
        cusips=["123456789"],
        config=OpenFigiOverlayEnrichmentConfig(
            today=_TEST_TODAY,
            target_tickers=frozenset({"TSLA"}),
            dry_run=False,
        ),
    )

    assert result.written_rows == 0
    assert backend.exists(OVERLAY_KEY) is False
    assert store.resolve("123456789") is None

    dry_result = enrich_cusip_overlay_with_openfigi(
        client=client,
        store=store,
        cusips=["123456789"],
        config=OpenFigiOverlayEnrichmentConfig(
            today=_TEST_TODAY,
            target_tickers=frozenset({"TSLA"}),
            dry_run=True,
        ),
    )
    assert dry_result.written_rows == 0
    assert backend.exists(OVERLAY_KEY) is False


def test_extract_13f_stock_cusips_skips_dir_entries_and_handles_latin1_bytes(
    tmp_path: Path,
) -> None:
    zip_path = tmp_path / "mixed_13f.zip"
    tsv_bytes = (
        b"ACCESSION_NUMBER\tNAMEOFISSUER\tCUSIP\tSSHPRNAMT\tSSHPRNAMTTYPE\tPUTCALL\n"
        b"a1\tSoci\xe9t\xe9 G\xe9n\xe9rale\t88160R101\t1000\tSH\t\n"
        b"a2\tCaf\xe9 Holdings\t084670702\t500\tSH\t\n"
    )
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("nested/", b"")
        archive.writestr("nested/INFOTABLE.tsv", tsv_bytes)
        archive.writestr("INFOTABLE.tsv/", b"")

    assert extract_13f_stock_cusips(zip_path.read_bytes()) == ("084670702", "88160R101")

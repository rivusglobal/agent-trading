"""Catalog seed integrity and Polygon/13F/ETF-premium onboarding regression tests."""

from __future__ import annotations

import datetime as dt
import io
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from rivus.adapters.gate.catalog_seed import load_gate_tokenized_equity_seed
from rivus.adapters.hyperliquid.catalog_seed import (
    load_hyperliquid_crypto_perp_seed,
    load_hyperliquid_tokenized_equity_seed,
)
from rivus.adapters.lighter.catalog_seed import load_lighter_tokenized_equity_seed
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.okx.catalog_seed import (
    load_okx_broad_crypto_seed,
    load_okx_commodity_seed,
    load_okx_crypto_spot_seed,
    load_okx_seed,
    load_okx_tokenized_equity_seed,
    okx_catalog_symbol,
)
from rivus.adapters.polygon.fundamentals_source import SOURCE as POLYGON_FUNDAMENTALS_SOURCE
from rivus.adapters.polygon.outstanding_source import SOURCE as SHARES_OUTSTANDING_SOURCE
from rivus.adapters.polygon.reference_client import polygon_ticker_of
from rivus.adapters.polymarket.descriptor import POLYMARKET_DESCRIPTOR
from rivus.adapters.polymarket.game_markets.nba_game_denylist import load_system_denylist
from rivus.adapters.sec import sec_13f_job
from rivus.adapters.sec.constant import (
    SEC_13F_INSTITUTIONAL_HOLDER_COUNT,
    SEC_13F_INSTITUTIONAL_SHARES_HELD,
)
from rivus.adapters.sec.crosswalk_overlay_store import OVERLAY_KEY
from rivus.adapters.sec.cusip_crosswalk import CusipCrosswalk, load_cusip_crosswalk
from rivus.adapters.sec.nport_basket_source import SOURCE as NPORT_BASKET_SOURCE
from rivus.adapters.sec.sec_13f_source import SOURCE as SEC_13F_SOURCE
from rivus.core.market_data.catalog import seed_data
from rivus.core.market_data.catalog.canonical import (
    canonical_symbol,
    us_equity_ticker_from_canonical,
)
from rivus.core.market_data.catalog.seed_data import load_a_share_seed, load_us_equity_seed
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.constant import (
    POLYGON_API_KEY_ENV,
    POLYGON_ONBOARDING_REMEASURE_AFTER,
)
from rivus.core.market_data.fields.ingestion.etf_premium_source import SOURCE as ETF_PREMIUM_SOURCE
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionRequest,
    SharedClientPool,
)

needs_a_share_seed = pytest.mark.skipif(
    not seed_data._A_SHARE_SEED_CSV.is_file(), reason="data file not distributed in the public copy"
)

needs_crosswalk = pytest.mark.skipif(
    not load_cusip_crosswalk().cusip_to_ticker, reason="the public copy ships no CUSIP rows"
)


@dataclass(frozen=True)
class _CheckedSeedRow:
    symbol: str
    exchange: str
    listing_date: str | None
    delisting_date: str | None


def _assert_unique_and_well_formed(
    rows: list[_CheckedSeedRow], *, allow_blank_listing: bool
) -> None:
    assert rows
    counts = Counter(row.symbol for row in rows)
    assert [sym for sym, n in counts.items() if n > 1] == []
    for row in rows:
        assert row.symbol and row.symbol == row.symbol.strip()
        assert ":" not in row.symbol and "." not in row.symbol
        assert row.exchange and row.exchange == row.exchange.strip()
        if not allow_blank_listing:
            assert row.listing_date is not None
        if row.listing_date is not None:
            listed = dt.date.fromisoformat(row.listing_date)
            if row.delisting_date is not None:
                delisted = dt.date.fromisoformat(row.delisting_date)
                assert delisted >= listed


@needs_a_share_seed
def test_all_catalog_seeds_have_valid_dates_exchanges_prefixes_and_no_duplicates() -> None:
    us_rows = [
        _CheckedSeedRow(e.symbol, e.exchange, e.listing_date, e.delisting_date)
        for e in load_us_equity_seed()
    ]
    _assert_unique_and_well_formed(us_rows, allow_blank_listing=True)

    ashare_rows = [
        _CheckedSeedRow(e.symbol, e.exchange, e.listing_date, e.delisting_date)
        for e in load_a_share_seed()
    ]
    _assert_unique_and_well_formed(ashare_rows, allow_blank_listing=False)

    curated_crypto = load_okx_seed()
    broad_crypto = load_okx_broad_crypto_seed()
    crypto_spot = load_okx_crypto_spot_seed()
    commodity = load_okx_commodity_seed()
    okx_tokenized = load_okx_tokenized_equity_seed()

    crypto_rows = [_CheckedSeedRow(e.symbol, "OKX", e.hint_start, None) for e in curated_crypto] + [
        _CheckedSeedRow(okx_catalog_symbol(e.symbol), "OKX", e.hint_start, None)
        for e in broad_crypto
    ]
    _assert_unique_and_well_formed(crypto_rows, allow_blank_listing=False)

    spot_rows = [_CheckedSeedRow(e.symbol, "OKX", e.hint_start, None) for e in crypto_spot]
    _assert_unique_and_well_formed(spot_rows, allow_blank_listing=False)
    assert all(
        e.symbol.endswith("-SPOT") and e.inst_id == f"{e.symbol.removesuffix('-SPOT')}-USDT"
        for e in crypto_spot
    )

    commodity_rows = [
        _CheckedSeedRow(okx_catalog_symbol(e.symbol), "OKX", e.hint_start, None) for e in commodity
    ]
    _assert_unique_and_well_formed(commodity_rows, allow_blank_listing=False)
    assert all(e.inst_id == f"{e.symbol}-USDT-SWAP" for e in commodity)

    okx_tok_rows = [
        _CheckedSeedRow(okx_catalog_symbol(e.symbol), "OKX", e.hint_start, None)
        for e in okx_tokenized
    ]
    _assert_unique_and_well_formed(okx_tok_rows, allow_blank_listing=False)
    for tok in okx_tokenized:
        assert tok.inst_type in {"SPOT", "SWAP"}
        expected_suffix = "-USDT" if tok.inst_type == "SPOT" else "-USDT-SWAP"
        assert tok.inst_id.endswith(expected_suffix)

    for gate_entry in load_gate_tokenized_equity_seed():
        assert (
            gate_entry.symbol
            and gate_entry.contract
            and dt.date.fromisoformat(gate_entry.hint_start)
        )
    for hl_entry in load_hyperliquid_tokenized_equity_seed():
        assert hl_entry.symbol and hl_entry.coin and dt.date.fromisoformat(hl_entry.hint_start)
    hl_crypto_rows = [
        _CheckedSeedRow(e.symbol, "HYPERLIQUID", e.hint_start, None)
        for e in load_hyperliquid_crypto_perp_seed()
    ]
    _assert_unique_and_well_formed(hl_crypto_rows, allow_blank_listing=False)
    assert len(hl_crypto_rows) == 30
    assert {r.symbol for r in hl_crypto_rows}.isdisjoint({r.symbol for r in crypto_rows})
    assert {r.symbol for r in hl_crypto_rows}.isdisjoint({r.symbol for r in us_rows})
    for lighter_entry in load_lighter_tokenized_equity_seed():
        assert (
            lighter_entry.symbol
            and lighter_entry.market_symbol
            and dt.date.fromisoformat(lighter_entry.hint_start)
        )

    assert {"polymarket", "polymarket_nba"}.issubset(POLYMARKET_DESCRIPTOR.instrument_prefixes)
    denylist = load_system_denylist()
    assert len(denylist) > 0


@needs_crosswalk
def test_sec_13f_resolves_cold_store_overlay_cusips_and_preserves_hand_verified(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (aapl,) = load_cusip_crosswalk().resolve_ticker_to_cusips("AAPL")
    overlay_csv = (
        "cusip,ticker,issuer_name,provenance,date_resolved,verified_via\r\n"
        "999990906,TSLA,Tesla Inc,polygon,2026-12-13,\r\n"
        "999991904,BRK.B,Berkshire Hathaway Inc,polygon,2026-12-13,\r\n"
        f"{aapl},WRONG,Conflict Attempt,polygon,2026-12-13,\r\n"
    ).encode("utf-8")
    backend = LocalStorageBackend(tmp_path)
    backend.write_bytes(OVERLAY_KEY, overlay_csv)
    crosswalk = load_cusip_crosswalk(backend)

    assert crosswalk.resolve_ticker_to_cusips("TSLA") == frozenset({"999990906"})
    assert crosswalk.resolve_cusip_to_instrument_id("999990906") == "us_equity:TSLA"
    assert crosswalk.resolve_ticker_to_cusips("BRK-B") == frozenset({"999991904"})
    assert crosswalk.resolve_cusip_to_instrument_id("999991904") == "us_equity:BRK-B"
    assert crosswalk.resolve_cusip_to_instrument_id(aapl) == "us_equity:AAPL"

    quarter_end = date(2026, 9, 30)
    filed = f"{quarter_end + timedelta(days=41):%d-%b-%Y}".upper()
    period = f"{quarter_end:%d-%b-%Y}".upper()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr(
            "SUBMISSION.tsv",
            "ACCESSION_NUMBER\tFILING_DATE\tSUBMISSIONTYPE\tCIK\tPERIODOFREPORT\n"
            f"a1\t{filed}\t13F-HR\t1001\t{period}\n"
            f"a2\t{filed}\t13F-HR\t1002\t{period}\n",
        )
        archive.writestr("COVERPAGE.tsv", "ACCESSION_NUMBER\tAMENDMENTTYPE\na1\t\na2\t\n")
        archive.writestr(
            "INFOTABLE.tsv",
            "ACCESSION_NUMBER\tCUSIP\tSSHPRNAMT\tSSHPRNAMTTYPE\tPUTCALL\n"
            "a1\t999990906\t1200\tSH\t\n"
            "a2\t999990906\t300\tSH\t\n"
            "a1\t999991904\t450\tSH\t\n",
        )

    written: dict[tuple[str, str], list[FieldObservation]] = {}
    monkeypatch.setattr(sec_13f_job, "register_definitions", MagicMock())
    monkeypatch.setattr(
        sec_13f_job,
        "_write_field",
        lambda scope, *, instrument_id, field_name, observations: written.__setitem__(
            (instrument_id, field_name), observations
        ),
    )
    scope = MagicMock(instruments=["TSLA", "BRK-B"], start=quarter_end, end=quarter_end)
    sec_13f_job.run_sec_13f_job(
        fetch_zip=lambda _token: buf.getvalue(),
        scope=scope,
        as_of=date(2027, 1, 15),
        crosswalk=crosswalk,
    )

    assert [o.value for o in written[("TSLA", SEC_13F_INSTITUTIONAL_SHARES_HELD)]] == [1500.0]
    assert [o.value for o in written[("TSLA", SEC_13F_INSTITUTIONAL_HOLDER_COUNT)]] == [2.0]
    assert [o.value for o in written[("BRK-B", SEC_13F_INSTITUTIONAL_SHARES_HELD)]] == [450.0]
    assert [o.value for o in written[("BRK-B", SEC_13F_INSTITUTIONAL_HOLDER_COUNT)]] == [1.0]


@needs_crosswalk
def test_load_cusip_crosswalk_falls_back_cleanly_when_overlay_is_absent(tmp_path: Path) -> None:
    backend = LocalStorageBackend(tmp_path)
    crosswalk = load_cusip_crosswalk(backend)

    (aapl,) = crosswalk.resolve_ticker_to_cusips("AAPL")
    assert crosswalk.resolve_cusip_to_instrument_id(aapl) == "us_equity:AAPL"
    with pytest.raises(KeyError):
        crosswalk.resolve_ticker_to_cusips("TSLA")


@pytest.mark.parametrize(
    ("label", "payload"),
    [
        ("empty", b""),
        ("whitespace_only", b"   \r\n"),
        ("corrupt_utf8_garbage", b"<html>502 Bad Gateway</html>\n"),
        ("corrupt_non_utf8", b"\xff\xfe\x00\x01"),
        ("wrong_header", b"cusip,symbol\r\n999990906,TSLA\r\n"),
        ("truncated_header", b"cusip,ticker,issuer_name\r\n"),
        (
            "header_only_zero_rows",
            b"cusip,ticker,issuer_name,provenance,date_resolved,verified_via\r\n",
        ),
        (
            "truncated_row",
            b"cusip,ticker,issuer_name,provenance,date_resolved,verified_via\r\n"
            b"999990906,TSLA,Tesla Inc\r\n",
        ),
        (
            "extra_columns_row",
            b"cusip,ticker,issuer_name,provenance,date_resolved,verified_via\r\n"
            b"999990906,TSLA,Tesla Inc,polygon,2026-12-13,,EXTRA\r\n",
        ),
        (
            "empty_ticker_row",
            b"cusip,ticker,issuer_name,provenance,date_resolved,verified_via\r\n"
            b"999990906,,Tesla Inc,polygon,2026-12-13,\r\n",
        ),
    ],
)
def test_load_cusip_crosswalk_fails_loud_on_corrupt_overlay(
    tmp_path: Path, label: str, payload: bytes
) -> None:
    backend = LocalStorageBackend(tmp_path / label)
    backend.write_bytes(OVERLAY_KEY, payload)

    with pytest.raises(ValueError):
        load_cusip_crosswalk(backend)


def test_polygon_onboarding_sources_declare_polygon_credentials_and_remeasure_boundary() -> None:
    for source in (NPORT_BASKET_SOURCE, SHARES_OUTSTANDING_SOURCE, POLYGON_FUNDAMENTALS_SOURCE):
        (cred,) = [c for c in source.credentials if c.env_var == POLYGON_API_KEY_ENV]
        assert cred.secret_group == "rivus/{env}/polygon"
        assert cred.secret_json_field == "api_key"

    for source in (
        ETF_PREMIUM_SOURCE,
        SEC_13F_SOURCE,
        SHARES_OUTSTANDING_SOURCE,
        POLYGON_FUNDAMENTALS_SOURCE,
    ):
        assert source.measured_after == POLYGON_ONBOARDING_REMEASURE_AFTER
        assert source.measured_after == date(2026, 12, 14)


def test_sec_13f_run_source_preserves_one_arg_resolve_stub_and_applies_runtime_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_crosswalks: list[object] = []
    monkeypatch.setattr(sec_13f_job, "s3_bucket_configured", lambda: False)
    monkeypatch.setattr(sec_13f_job, "resolve_requested_cusips", lambda _: frozenset())
    monkeypatch.setattr(
        sec_13f_job,
        "run_sec_13f_job",
        lambda **kw: captured_crosswalks.append(kw["crosswalk"]),
    )
    monkeypatch.setattr(sec_13f_job, "build_ingestion_outcome", lambda *_a, **_kw: MagicMock())

    ctx_no_overlay = IngestionContext(
        store=MagicMock(),
        catalog=MagicMock(),
        clients=SharedClientPool(),
        ports=MagicMock(),
    )
    sec_13f_job.run_source(
        IngestionRequest(
            instruments=("AAPL",),
            window=(date(2024, 1, 1), date(2024, 2, 1)),
            as_of=None,
        ),
        ctx_no_overlay,
    )
    assert captured_crosswalks == [None]

    backend = LocalStorageBackend(tmp_path)
    backend.write_bytes(
        OVERLAY_KEY,
        (
            "cusip,ticker,issuer_name,provenance,date_resolved,verified_via\r\n"
            "999990906,TSLA,Tesla Inc,polygon,2026-12-13,\r\n"
        ).encode("utf-8"),
    )
    monkeypatch.undo()
    monkeypatch.setattr(sec_13f_job, "s3_bucket_configured", lambda: True)
    monkeypatch.setattr(sec_13f_job, "get_storage_backend", lambda: backend)
    overlay_crosswalks: list[CusipCrosswalk | None] = []
    monkeypatch.setattr(
        sec_13f_job,
        "run_sec_13f_job",
        lambda **kw: overlay_crosswalks.append(kw["crosswalk"]),
    )
    monkeypatch.setattr(sec_13f_job, "build_ingestion_outcome", lambda *_a, **_kw: MagicMock())

    ctx_with_overlay = IngestionContext(
        store=MagicMock(),
        catalog=MagicMock(),
        clients=SharedClientPool(),
        ports=MagicMock(),
    )
    sec_13f_job.run_source(
        IngestionRequest(
            instruments=("TSLA",),
            window=(date(2024, 1, 1), date(2024, 2, 1)),
            as_of=None,
        ),
        ctx_with_overlay,
    )
    assert len(overlay_crosswalks) == 1
    loaded = overlay_crosswalks[0]
    assert loaded is not None
    assert sec_13f_job.resolve_requested_cusips(["TSLA"], crosswalk=loaded) == frozenset(
        {"999990906"}
    )


@pytest.mark.parametrize(
    ("bare", "aliased"),
    [
        ("DRAM", "DRAM-EQ"),
        ("EWY", "EWY-EQ"),
        ("SHLD", "SHLD-EQ"),
        ("URNM", "URNM-EQ"),
    ],
)
def test_okx_colliding_us_etf_aliases_resolve_cleanly(bare: str, aliased: str) -> None:
    assert canonical_symbol(f"us_equity:{bare}") == aliased
    assert canonical_symbol(f"tiingo_iex:{bare}") == aliased
    assert us_equity_ticker_from_canonical(aliased) == bare
    assert polygon_ticker_of(aliased) == bare
    assert canonical_symbol(f"okx_perp:{bare}-USDT-SWAP") == bare

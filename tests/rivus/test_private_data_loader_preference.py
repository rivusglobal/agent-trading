"""Open data loaders prefer a private sibling file when present on disk."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

from rivus.adapters.polymarket.game_markets.nba_game_denylist import (
    load_denylist,
    resolve_system_denylist_path,
)
from rivus.adapters.sec import cusip_crosswalk
from rivus.adapters.sec.crosswalk_store import CusipCrosswalkStore, resolve_crosswalk_path
from rivus.core.market_data.catalog import seed_data
from rivus.core.market_data.constant import NBA_DENYLIST_COLUMNS, NBA_DENYLIST_FILENAME


def _write_denylist(path: Path, et_date: str) -> None:
    header = "\t".join(NBA_DENYLIST_COLUMNS)
    row = "\t".join(["DATE", "", et_date, "test", "reason", "evidence"])
    path.write_text(f"{header}\n{row}\n", encoding="utf-8")


def _write_crosswalk(path: Path, cusip: str, ticker: str) -> None:
    path.write_text(
        "cusip,ticker,issuer_name,provenance,date_resolved,verified_via\n"
        f"{cusip},{ticker},Test Issuer,hand_verified,2026-01-01,test\n",
        encoding="utf-8",
    )


def _write_seed(path: Path, symbol: str) -> None:
    path.write_text(
        "symbol,fetch_symbol,name,security_type,exchange,listing_date,delisting_date\n"
        f"{symbol},{symbol},Test Corp,STOCK,N,2020-01-02,\n",
        encoding="utf-8",
    )


def test_nba_denylist_prefers_private_sibling(tmp_path: Path) -> None:
    public_file = tmp_path / NBA_DENYLIST_FILENAME
    private_file = tmp_path / "nba_game_denylist_private.tsv"
    _write_denylist(public_file, "2026-01-01")

    resolved_public = resolve_system_denylist_path(tmp_path)
    assert resolved_public == public_file
    assert [e.et_date for e in load_denylist(resolved_public)] == ["2026-01-01"]

    _write_denylist(private_file, "2026-02-02")
    resolved_private = resolve_system_denylist_path(tmp_path)
    assert resolved_private == private_file
    assert [e.et_date for e in load_denylist(resolved_private)] == ["2026-02-02"]


def test_sec_crosswalk_prefers_private_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    public_file = tmp_path / "nport_cusip_crosswalk.csv"
    private_file = tmp_path / "nport_cusip_crosswalk_private.csv"
    _write_crosswalk(public_file, "999991901", "PUBA")

    resolved_public = resolve_crosswalk_path(tmp_path)
    assert resolved_public == public_file
    assert CusipCrosswalkStore(resolved_public).resolve("999991901") == "PUBA"
    monkeypatch.setattr(cusip_crosswalk, "_CROSSWALK_PATH", resolved_public)
    assert (
        cusip_crosswalk.load_cusip_crosswalk().resolve_cusip_to_instrument_id("999991901")
        == "us_equity:PUBA"
    )

    _write_crosswalk(private_file, "999992902", "PRVB")
    resolved_private = resolve_crosswalk_path(tmp_path)
    assert resolved_private == private_file
    private_store = CusipCrosswalkStore(resolved_private)
    assert private_store.resolve("999992902") == "PRVB"
    assert private_store.resolve("999991901") is None
    monkeypatch.setattr(cusip_crosswalk, "_CROSSWALK_PATH", resolved_private)
    assert (
        cusip_crosswalk.load_cusip_crosswalk().resolve_cusip_to_instrument_id("999992902")
        == "us_equity:PRVB"
    )


def _write_sp500_members(path: Path, symbols: tuple[str, ...]) -> None:
    lines = ["symbol,name,last_member_date,source_url,fetched_on"]
    for sym in symbols:
        lines.append(f"{sym},{sym} Corp,2026-09-29,https://example.invalid,2026-09-29")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_seed_data_prefers_private_sibling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg_name = f"_seed_pref_{tmp_path.name}"
    pkg_dir = tmp_path / pkg_name
    data_dir = pkg_dir / "data"
    data_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")

    public_file = data_dir / "us_equity_seed.csv"
    private_file = data_dir / "us_equity_seed_private.csv"
    _write_seed(public_file, "PUBSYM")

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        importlib.import_module(pkg_name)
        monkeypatch.setattr(seed_data, "__package__", pkg_name)
        monkeypatch.setattr(seed_data, "_PACKAGE_DIR", pkg_dir)

        resolved_public = seed_data.resolve_us_equity_seed_csv(data_dir)
        assert resolved_public == public_file
        monkeypatch.setattr(seed_data, "_US_EQUITY_SEED_CSV", resolved_public)
        assert [e.symbol for e in seed_data.load_us_equity_seed()] == ["PUBSYM"]

        _write_seed(private_file, "PRVSYM")
        resolved_private = seed_data.resolve_us_equity_seed_csv(data_dir)
        assert resolved_private == private_file
        monkeypatch.setattr(seed_data, "_US_EQUITY_SEED_CSV", resolved_private)
        assert [e.symbol for e in seed_data.load_us_equity_seed()] == ["PRVSYM"]
    finally:
        sys.modules.pop(pkg_name, None)


def test_sp500_members_prefers_private_sibling_and_allows_empty_stub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg_name = f"_sp500_pref_{tmp_path.name}"
    pkg_dir = tmp_path / pkg_name
    inputs_dir = pkg_dir / "data" / "inputs"
    inputs_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")

    public_file = inputs_dir / "sp500_members.csv"
    private_file = inputs_dir / "sp500_members_private.csv"
    _write_sp500_members(public_file, ())

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        importlib.import_module(pkg_name)
        monkeypatch.setattr(seed_data, "__package__", pkg_name)
        monkeypatch.setattr(seed_data, "_PACKAGE_DIR", pkg_dir)

        resolved_stub = seed_data.resolve_sp500_members_csv(inputs_dir)
        assert resolved_stub == public_file
        monkeypatch.setattr(seed_data, "_SP500_MEMBERS_CSV", resolved_stub)
        assert seed_data.load_sp500_ever_member_symbols() == ()

        _write_sp500_members(public_file, ("PUBB", "PUBA"))
        assert seed_data.load_sp500_ever_member_symbols() == ("PUBA", "PUBB")

        _write_sp500_members(private_file, ("PRVZ", "PRVA"))
        resolved_private = seed_data.resolve_sp500_members_csv(inputs_dir)
        assert resolved_private == private_file
        monkeypatch.setattr(seed_data, "_SP500_MEMBERS_CSV", resolved_private)
        assert seed_data.load_sp500_ever_member_symbols() == ("PRVA", "PRVZ")
    finally:
        sys.modules.pop(pkg_name, None)

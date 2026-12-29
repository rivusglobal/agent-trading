"""Regression tests for FINRA class-share hyphen stripping and collision safety."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import cast

import pytest

from rivus.adapters.finra import short_interest_job, symbol_history
from rivus.adapters.finra.constant import SHORT_INTEREST_SHARES
from rivus.adapters.finra.short_interest_client import (
    FinraShortInterestClient,
    FinraShortInterestRecord,
    FinraSnapshotRow,
)
from rivus.adapters.finra.short_interest_job import run_finra_short_interest_job
from rivus.adapters.finra.source import finra_short_interest_field_definition
from rivus.adapters.finra.symbol_history import SymbolHold, default_finra_symbol, finra_symbol_on
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.fields.errors import FieldCoverageError
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.ingestion.catalog_writer import AvailabilityWrite
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import FieldSeriesWriteMode
from rivus.core.market_data.fields.types import CarryRoute
from scripts.build_finra_symbol_history import catalog_holds_for


class _StubFinraClient:
    def __init__(self, snapshots: dict[date, dict[str, FinraSnapshotRow]]) -> None:
        self._snapshots = snapshots

    def fetch_settlement_snapshot(
        self, settlement_date: date
    ) -> dict[str, FinraSnapshotRow] | None:
        return self._snapshots.get(settlement_date)


def _install_history_csv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, body: str) -> None:
    history_csv = tmp_path / "finra_symbol_history.csv"
    history_csv.write_text(f"ticker,finra_symbol,settled_from,settled_to\n{body}", encoding="utf-8")
    monkeypatch.setattr(symbol_history, "HISTORY_PATH", history_csv)
    symbol_history._holds.cache_clear()


@pytest.mark.parametrize(
    ("canonical", "expected"),
    [
        ("BRK-B", "BRKB"),
        ("BRK-A", "BRKA"),
        ("BF-B", "BFB"),
        ("BF-A", "BFA"),
        ("HEI-A", "HEIA"),
        ("LEN-B", "LENB"),
        ("MOG-A", "MOGA"),
        ("UHAL-B", "UHALB"),
        ("MKC-V", "MKCV"),
        ("ATOM-EQ", "ATOM-EQ"),
        ("ANSS-DELISTED", "ANSS-DELISTED"),
        ("BAC-PA", "BAC-PA"),
        ("BAC-P-A", "BAC-P-A"),
        ("JPM-PR-C", "JPM-PR-C"),
        ("AAPL", "AAPL"),
    ],
)
def test_default_finra_symbol_strips_only_single_letter_class_share_hyphen(
    canonical: str, expected: str
) -> None:
    assert default_finra_symbol(canonical) == expected


def test_finra_symbol_on_respects_csv_overrides_and_refuses_history_collisions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_history_csv(
        monkeypatch,
        tmp_path,
        (
            "BRK-B,BRKOLD,2018-01-15,2020-06-15\n"
            "BRK-B,BRKB,2020-06-30,\n"
            "FOOB,OLDFOOB,2018-01-15,2020-06-15\n"
            "FOOB,FOOB,2020-06-30,\n"
            "NEWCO,BARB,2018-01-15,2020-06-15\n"
            "NEWCO,NEWCO,2020-06-30,\n"
        ),
    )
    try:
        # Explicit CSV override wins within window and returns None outside it (no fallback).
        assert finra_symbol_on("BRK-B", date(2019, 1, 15)) == "BRKOLD"
        assert finra_symbol_on("BRK-B", date(2026, 12, 15)) == "BRKB"
        assert finra_symbol_on("BRK-B", date(2017, 12, 29)) is None

        # Class-share ticker without CSV rows maps to stripped FINRA code.
        assert finra_symbol_on("BF-B", date(2026, 12, 15)) == "BFB"

        # Non-class-share suffixes remain untouched.
        assert finra_symbol_on("ATOM-EQ", date(2026, 12, 15)) == "ATOM-EQ"
        assert finra_symbol_on("ANSS-DELISTED", date(2026, 12, 15)) == "ANSS-DELISTED"

        # Literal ticker in CSV prevents FOO-B from colliding with FOOB.
        assert finra_symbol_on("FOO-B", date(2026, 12, 15)) == "FOO-B"

        # Historical hold claiming BARB on 2019-01-15 prevents BAR-B from colliding then,
        # while allowing BARB once NEWCO no longer holds it.
        assert finra_symbol_on("BAR-B", date(2019, 1, 15)) == "BAR-B"
        assert finra_symbol_on("BAR-B", date(2026, 12, 15)) == "BARB"
    finally:
        symbol_history._holds.cache_clear()


def test_finra_job_resolves_class_shares_and_avoids_literal_collisions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    catalog: FieldCatalogStore,
) -> None:
    _install_history_csv(
        monkeypatch,
        tmp_path,
        "OVR-B,OVROLD,2026-01-15,2026-01-15\n",
    )
    recorded_writes: list[AvailabilityWrite] = []
    monkeypatch.setattr(
        short_interest_job,
        "write_availability",
        lambda _catalog, write: recorded_writes.append(write),
    )
    try:
        active_override_date = date(2026, 1, 15)
        settlement = date(2026, 12, 15)
        client = _StubFinraClient(
            {
                active_override_date: {
                    "OVROLD": FinraShortInterestRecord(
                        "OVROLD", active_override_date, Decimal("222000")
                    ),
                    "OVR-B": FinraShortInterestRecord(
                        "OVR-B", active_override_date, Decimal("777000")
                    ),
                    "OVRB": FinraShortInterestRecord(
                        "OVRB", active_override_date, Decimal("888000")
                    ),
                },
                settlement: {
                    "BRKB": FinraShortInterestRecord("BRKB", settlement, Decimal("16983139")),
                    "BFB": FinraShortInterestRecord("BFB", settlement, Decimal("30252706")),
                    # Both literal "LIT-B" and stripped "LITB" exist in snapshot.
                    "LIT-B": FinraShortInterestRecord("LIT-B", settlement, Decimal("111000")),
                    "LITB": FinraShortInterestRecord("LITB", settlement, Decimal("999000")),
                    # Only "COLLB" exists in snapshot, while both COLL-B and COLLB are in scope.
                    "COLLB": FinraShortInterestRecord("COLLB", settlement, Decimal("500000")),
                    # OVR-B has an expired hold on 2026-12-15; never read OVR-B or OVRB.
                    "OVR-B": FinraShortInterestRecord("OVR-B", settlement, Decimal("777000")),
                    "OVRB": FinraShortInterestRecord("OVRB", settlement, Decimal("888000")),
                    # Non-class-share aliases must never read stripped forms.
                    "ATOM": FinraShortInterestRecord("ATOM", settlement, Decimal("123000")),
                    "ATOMEQ": FinraShortInterestRecord("ATOMEQ", settlement, Decimal("456000")),
                    "ANSS": FinraShortInterestRecord("ANSS", settlement, Decimal("321000")),
                },
            }
        )
        store = FieldStore(
            {SHORT_INTEREST_SHARES: finra_short_interest_field_definition()},
            location=FieldStoreLocation(root=tmp_path / "fields"),
            policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
        )
        run_finra_short_interest_job(
            client=cast(FinraShortInterestClient, client),
            scope=FieldJobScope(
                store=store,
                catalog=catalog,
                instruments=[
                    "us_equity:BRK-B",
                    "us_equity:BF-B",
                    "us_equity:LIT-B",
                    "us_equity:COLL-B",
                    "us_equity:COLLB",
                    "us_equity:OVR-B",
                    "us_equity:ATOM-EQ",
                    "us_equity:ANSS-DELISTED",
                ],
                start=active_override_date,
                end=settlement,
                write_mode=FieldSeriesWriteMode.APPEND_NEWER,
            ),
        )

        assert [o.value for o in store.read_stored("us_equity:BRK-B", SHORT_INTEREST_SHARES)] == [
            16_983_139.0
        ]
        assert [o.value for o in store.read_stored("us_equity:BF-B", SHORT_INTEREST_SHARES)] == [
            30_252_706.0
        ]
        # Literal key in snapshot wins over stripped key.
        assert [o.value for o in store.read_stored("us_equity:LIT-B", SHORT_INTEREST_SHARES)] == [
            111_000.0
        ]
        # COLLB owns COLLB; COLL-B must not hijack COLLB's short interest.
        assert [o.value for o in store.read_stored("us_equity:COLLB", SHORT_INTEREST_SHARES)] == [
            500_000.0
        ]
        # Active CSV override reads OVROLD on 2026-01-15 and writes nothing on expired 2026-12-15.
        assert [o.value for o in store.read_stored("us_equity:OVR-B", SHORT_INTEREST_SHARES)] == [
            222_000.0
        ]
        # Collision and non-class-share hyphenated ids write no parquet file.
        for uncovered in ("us_equity:COLL-B", "us_equity:ATOM-EQ", "us_equity:ANSS-DELISTED"):
            with pytest.raises(FieldCoverageError):
                store.read_stored(uncovered, SHORT_INTEREST_SHARES)
        assert {w.instrument_id for w in recorded_writes} == {
            "us_equity:BRK-B",
            "us_equity:BF-B",
            "us_equity:LIT-B",
            "us_equity:COLLB",
            "us_equity:OVR-B",
        }
    finally:
        symbol_history._holds.cache_clear()


def test_catalog_holds_for_maps_class_shares_without_shadowing_literal_symbols() -> None:
    holds = [
        SymbolHold("BRKB", "OLDBRK", date(2018, 1, 15), date(2020, 6, 15)),
        SymbolHold("BRKB", "BRKB", date(2020, 6, 30), None),
        SymbolHold("FOOB", "OLDFOO", date(2018, 1, 15), date(2020, 6, 15)),
        SymbolHold("ATOMEQ", "OLDATOM", date(2018, 1, 15), None),
        SymbolHold("UNLISTED", "UNLISTED", date(2020, 1, 15), None),
    ]
    catalog = {"BRK-B", "FOO-B", "FOOB", "ATOM-EQ"}
    selected = catalog_holds_for(holds, catalog)
    assert selected == [
        SymbolHold("BRK-B", "OLDBRK", date(2018, 1, 15), date(2020, 6, 15)),
        SymbolHold("BRK-B", "BRKB", date(2020, 6, 30), None),
        SymbolHold("FOOB", "OLDFOO", date(2018, 1, 15), date(2020, 6, 15)),
    ]

"""Catalog listing and delisting dates are inclusive trading sessions."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from rivus.adapters.local.storage.local_file_backend_adapter import LocalFileBackend
from rivus.adapters.sec.sp500_membership import current_ticker
from rivus.core.market_data.catalog.canonical import CanonicalInstrument
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.catalog.seed_data import load_us_equity_seed
from rivus.core.market_data.catalog.store import CatalogStore
from rivus.core.market_data.catalog.universe_asof import (
    clamp_window_to_delisting,
    clamp_window_to_listing,
    universe_asof,
)

_PRE_RENAME = dt.date(2020, 1, 2)
_EQR_LAST_SESSION = dt.date(2026, 8, 17)
_VMRK_FIRST_SESSION = dt.date(2026, 8, 18)
_UTC = dt.timezone.utc


def _store_with(tmp_path: Path, *instruments: CanonicalInstrument) -> CatalogStore:
    store = CatalogStore(LocalFileBackend(tmp_path))
    for instrument in instruments:
        store.put_instrument(instrument)
    return store


def _instrument(
    symbol: str,
    *,
    listing_date: dt.date,
    delisting_date: dt.date | None,
) -> CanonicalInstrument:
    return CanonicalInstrument(
        instrument_id=symbol,
        asset_class=AssetClass.US_EQUITY,
        name=symbol,
        exchange="N",
        currency="USD",
        display_name=symbol,
        listing_date=listing_date,
        delisting_date=delisting_date,
    )


def test_delisting_date_is_the_inclusive_last_tradeable_day(tmp_path: Path) -> None:
    window = (
        dt.datetime(2026, 8, 1, tzinfo=_UTC),
        dt.datetime(2026, 8, 31, tzinfo=_UTC),
    )
    clamped = clamp_window_to_delisting(window, _EQR_LAST_SESSION)
    assert clamped is not None
    assert clamped[1] == dt.datetime.combine(_EQR_LAST_SESSION, dt.time.max, tzinfo=_UTC)

    store = _store_with(
        tmp_path,
        _instrument("EQR", listing_date=dt.date(1993, 8, 12), delisting_date=_EQR_LAST_SESSION),
    )
    assert universe_asof(store, ["EQR"], _EQR_LAST_SESSION, None) == ["EQR"]
    assert universe_asof(store, ["EQR"], _VMRK_FIRST_SESSION, None) == []


@pytest.mark.skipif(
    not any(entry.symbol == "EQR" for entry in load_us_equity_seed()),
    reason="full us_equity_seed.csv not distributed in the public copy",
)
def test_vmrk_keeps_eqr_listing_date_so_pre_rename_membership_stays_tradeable(
    tmp_path: Path,
) -> None:
    by_symbol = {entry.symbol: entry for entry in load_us_equity_seed()}
    eqr = by_symbol["EQR"]
    vmrk = by_symbol["VMRK"]

    assert eqr.listing_date == "1993-08-12"
    assert vmrk.listing_date == eqr.listing_date
    assert vmrk.delisting_date is None
    assert eqr.delisting_date == "2026-08-17"
    assert current_ticker("EQR", _PRE_RENAME) == "VMRK"
    assert current_ticker("EQR", _EQR_LAST_SESSION) == "VMRK"

    listing = dt.date.fromisoformat(vmrk.listing_date or "")
    store = _store_with(
        tmp_path / "seeded",
        _instrument("VMRK", listing_date=listing, delisting_date=None),
    )
    assert universe_asof(store, ["VMRK"], _PRE_RENAME, None) == ["VMRK"]
    pre_rename_window = (
        dt.datetime(2020, 1, 2, tzinfo=_UTC),
        dt.datetime(2026, 8, 17, tzinfo=_UTC),
    )
    assert clamp_window_to_listing(pre_rename_window, listing) == pre_rename_window

    shifted = _store_with(
        tmp_path / "shifted",
        _instrument("VMRK", listing_date=_VMRK_FIRST_SESSION, delisting_date=None),
    )
    assert universe_asof(shifted, ["VMRK"], _PRE_RENAME, None) == []
    assert clamp_window_to_listing(pre_rename_window, _VMRK_FIRST_SESSION) is None

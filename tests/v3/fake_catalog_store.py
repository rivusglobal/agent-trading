"""A fake catalog STORE for the real ``resolve_delisting_dates`` resolver.

Tests stand this behind ``rivus.application.market_data.catalog.api.ensure_catalog_store`` so the
production
venue classification and key mapping run; only the storage backend is fake. A symbol
is listed (live) unless it is in ``unlisted``; ``delisting`` overrides a row's date.
"""

from __future__ import annotations

from datetime import date

import pytest

from rivus.core.market_data.catalog.canonical import AssetClass, CanonicalInstrument


class FakeCatalogStore:
    def __init__(self) -> None:
        self.delisting: dict[str, date | None] = {}
        self.unlisted: set[str] = set()
        self.requested: list[list[str]] = []

    def get_instruments(self, ids: list[str]) -> dict[str, CanonicalInstrument]:
        self.requested.append(list(ids))
        return {
            i: CanonicalInstrument(
                instrument_id=i,
                asset_class=AssetClass.US_EQUITY,
                name=i,
                exchange="TEST",
                currency="USD",
                display_name=i,
                listing_date=date(2010, 1, 1),
                delisting_date=self.delisting.get(i),
            )
            for i in ids
            if i not in self.unlisted
        }


def install_fake_catalog_store(monkeypatch: pytest.MonkeyPatch) -> FakeCatalogStore:
    store = FakeCatalogStore()
    monkeypatch.setattr(
        "rivus.application.market_data.catalog.api.ensure_catalog_store", lambda: store
    )
    return store

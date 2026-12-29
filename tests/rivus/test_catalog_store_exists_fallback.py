"""Regression tests for CatalogStore.get_instruments on exists-only storage backends."""

from __future__ import annotations

import datetime as dt
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast

import pytest

from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.infra.storage.store import StorageBackend
from rivus.core.market_data.catalog.canonical import CanonicalInstrument
from rivus.core.market_data.catalog.errors import CatalogRowInvalidError
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.catalog.store import CatalogStore


class _ExistsOnlyBackend:
    """Minimal backend implementing ``exists`` without ``batch_exists``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.rows: dict[str, JsonValue] = {}

    def read(self, key: str, *, consistent: bool = True) -> JsonValue:
        del consistent
        with self._lock:
            return self.rows.get(key)

    def write(self, key: str, data: object) -> None:
        encoded = json.loads(json.dumps(data, default=str))
        with self._lock:
            self.rows[key] = encoded

    def write_if_absent_with_attrs(
        self, key: str, data: object, extra_attrs: dict[str, str | int]
    ) -> bool:
        del extra_attrs
        encoded = json.loads(json.dumps(data, default=str))
        with self._lock:
            if key in self.rows:
                return False
            self.rows[key] = encoded
            return True

    def exists(self, key: str) -> bool:
        with self._lock:
            return key in self.rows

    def batch_read(self, keys: list[str], *, consistent: bool = True) -> dict[str, Any | None]:
        del consistent
        with self._lock:
            return {
                key: (self.rows[key] if isinstance(self.rows.get(key), dict) else None)
                for key in keys
            }


def _instrument(symbol: str) -> CanonicalInstrument:
    return CanonicalInstrument(
        instrument_id=symbol,
        asset_class=AssetClass.US_EQUITY,
        name=f"{symbol} Corp",
        exchange="Q",
        currency="USD",
        display_name=f"{symbol} Corp",
        listing_date=dt.date(2019, 3, 7),
        delisting_date=None,
    )


def test_catalog_store_get_instruments_supports_backends_without_batch_exists() -> None:
    backend = _ExistsOnlyBackend()
    store = CatalogStore(cast(StorageBackend, backend))
    aapl = _instrument("AAPL")
    store.put_instrument(aapl)

    assert store.get_instruments(["AAPL", "ABSENT"]) == {"AAPL": aapl}

    backend.rows["canonical/CORRUPT"] = "not-a-json-object"
    with pytest.raises(CatalogRowInvalidError, match="canonical/CORRUPT"):
        store.get_instruments(["AAPL", "CORRUPT"])


def test_catalog_store_exists_fallback_tolerates_concurrent_registration() -> None:
    read_missed = threading.Event()
    row_created = threading.Event()

    class _RacingExistsOnlyBackend(_ExistsOnlyBackend):
        def batch_read(self, keys: list[str], *, consistent: bool = True) -> dict[str, Any | None]:
            result = super().batch_read(keys, consistent=consistent)
            if not read_missed.is_set() and result.get("canonical/NEWCO") is None:
                read_missed.set()
                assert row_created.wait(timeout=5.0)
            return result

    backend = _RacingExistsOnlyBackend()
    reader = CatalogStore(cast(StorageBackend, backend))
    writer = CatalogStore(cast(StorageBackend, backend))
    newco = _instrument("NEWCO")

    def _register() -> bool:
        assert read_missed.wait(timeout=5.0)
        created = writer.create_instrument_if_absent(newco)
        row_created.set()
        return created

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_writer = pool.submit(_register)
        found = reader.get_instruments(["NEWCO"])
        assert f_writer.result(timeout=5.0) is True

    assert found == {"NEWCO": newco}

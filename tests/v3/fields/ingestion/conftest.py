"""Shared fixtures for field-ingestion job tests (WS-C).

The field catalog runs on an in-memory backend; no credentials, no network.
These fixtures satisfy the vendor client Protocols structurally, so the jobs run
end-to-end against them exactly as they would against the real HTTP clients.

Vendor payloads are hand-built records, with one exception:
:class:`FixtureSecSubmissionsClient` serves REAL recorded EDGAR responses from
``fixtures/sec_submissions/`` (see that directory's README for provenance).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from rivus.adapters.polygon.types import PolygonFundamentalRecord
from rivus.adapters.sec.symbol_ledger import FilerWindow
from rivus.adapters.tiingo.types import TiingoFundamentalRecord, TiingoStatementRecord
from rivus.core.market_data.catalog.field_store import (
    FieldCatalogStore,
    builtin_bar_field_definitions,
)
from rivus.core.market_data.fields.field.store import (
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.ingestion.types import OratsIvRecord


class InMemoryCatalogBackend:
    """In-memory StorageBackend for the field catalog (test-only)."""

    def __init__(self) -> None:
        self._data: dict[str, Any] = {}

    def read(self, key: str) -> object:
        return self._data.get(key)

    def write(self, key: str, data: object) -> None:
        self._data[key] = json.loads(json.dumps(data, default=str))

    def batch_read(self, keys: list[str], *, consistent: bool = True) -> dict[str, Any | None]:
        return {key: self._data.get(key) for key in keys}

    def batch_write(self, items: Mapping[str, object]) -> None:
        for key, data in items.items():
            self.write(key, data)

    def write_if_absent_with_attrs(
        self, key: str, data: object, extra_attrs: dict[str, str]
    ) -> bool:
        if key in self._data:
            return False
        self.write(key, data)
        return True

    def delete(self, key: str) -> None:
        self._data.pop(key, None)

    def conditional_replace_json(
        self,
        key: str,
        data: dict[str, Any],
        extra_attrs: dict[str, str],
        expected_fields: dict[str, Any],
    ) -> bool:
        """The production CAS contract: replace iff every expected top-level field matches."""
        current = self._data.get(key)
        if not isinstance(current, dict) or any(
            current.get(name) != value for name, value in expected_fields.items()
        ):
            return False
        self.write(key, data)
        return True

    def query_prefix(self, prefix: str, *, key_suffix: str | None = None) -> list[dict[str, Any]]:
        return [
            {"key": k, "content": v, "content_type": "json"}
            for k, v in self._data.items()
            if k.startswith(prefix) and (key_suffix is None or k.endswith(key_suffix))
        ]


class FixtureOratsClient:
    """Synthetic OratsClient serving a canned record list per instrument."""

    def __init__(self, records_by_instrument: dict[str, list[OratsIvRecord]]) -> None:
        self._records = records_by_instrument

    def fetch_iv_history(self, instrument_id: str, start: date, end: date) -> list[OratsIvRecord]:
        return [r for r in self._records.get(instrument_id, []) if start <= r.publish_date <= end]


class FixtureTiingoClient:
    """Synthetic TiingoClient serving canned as-reported records per instrument."""

    def __init__(self, records_by_instrument: dict[str, list[TiingoFundamentalRecord]]) -> None:
        self._records = records_by_instrument

    def fetch_fundamentals(
        self, instrument_id: str, start: date, end: date
    ) -> list[TiingoFundamentalRecord]:
        return [r for r in self._records.get(instrument_id, []) if start <= r.filing_date <= end]

    def fetch_statements(
        self, instrument_id: str, start: date, end: date
    ) -> list[TiingoStatementRecord]:
        return [
            TiingoStatementRecord(
                instrument_id=r.instrument_id,
                fiscal_period_end=r.fiscal_period_end,
                filing_date=r.filing_date,
                statement_values=r.statement_values,
            )
            for r in self._records.get(instrument_id, [])
            if start <= r.filing_date <= end
        ]


class FixtureSecXbrlClient:
    """Synthetic SecXbrlClient serving a canned CIK + companyfacts per symbol.

    Satisfies the ``SecXbrlClient`` protocol structurally, so ``run_sec_xbrl_job``
    runs end-to-end against it exactly as it would against ``HttpSecXbrlClient``.
    """

    def __init__(
        self,
        cik_by_symbol: dict[str, int],
        companyfacts_by_symbol: dict[str, dict[str, Any]],
    ) -> None:
        self._cik_by_symbol = cik_by_symbol
        self._companyfacts_by_symbol = companyfacts_by_symbol
        self._cik_to_symbol = {cik: symbol for symbol, cik in cik_by_symbol.items()}

    def resolve_cik(self, symbol: str) -> int:
        return self._cik_by_symbol[symbol.upper()]

    def fetch_companyfacts(self, cik: int) -> dict[str, Any]:
        return self._companyfacts_by_symbol[self._cik_to_symbol[cik]]


class FixtureSecSubmissionsClient:
    """SecSubmissionsClient serving recorded EDGAR submissions payloads per symbol.

    Unlike the other fixture clients here, the payloads this one serves are REAL
    recorded EDGAR responses (``fixtures/sec_submissions/``), not hand-built —
    an earnings-date field asserted against invented filing dates would prove
    nothing. Records every fetch so a test can assert which overflow pages were
    (and were not) requested.
    """

    def __init__(
        self,
        cik_by_symbol: dict[str, int],
        submissions_by_symbol: dict[str, dict[str, Any]],
        pages_by_name: dict[str, dict[str, Any]],
    ) -> None:
        self._cik_by_symbol = cik_by_symbol
        self._submissions_by_symbol = submissions_by_symbol
        self._pages_by_name = pages_by_name
        self._cik_to_symbol = {cik: symbol for symbol, cik in cik_by_symbol.items()}
        self.fetched_page_names: list[str] = []

    def filers(self, symbol: str) -> tuple[FilerWindow, ...]:
        return (FilerWindow(self._cik_by_symbol[symbol.upper()], (), None, None),)

    def fetch_submissions(self, cik: int) -> dict[str, Any]:
        return self._submissions_by_symbol[self._cik_to_symbol[cik]]

    def fetch_submissions_page(self, document_name: str) -> dict[str, Any]:
        self.fetched_page_names.append(document_name)
        return self._pages_by_name[document_name]


class FixturePolygonFinancialsClient:
    """Synthetic PolygonFinancialsClient serving canned derived records per instrument."""

    def __init__(self, records_by_instrument: dict[str, list[PolygonFundamentalRecord]]) -> None:
        self._records = records_by_instrument

    def fetch_fundamentals(
        self, instrument_id: str, start: date, end: date
    ) -> list[PolygonFundamentalRecord]:
        return [r for r in self._records.get(instrument_id, []) if start <= r.filing_date <= end]


@pytest.fixture
def catalog() -> FieldCatalogStore:
    return FieldCatalogStore(InMemoryCatalogBackend())


@pytest.fixture
def field_store_factory(tmp_path):
    """Build a FieldStore rooted in tmp with the given extra definitions registered."""

    def _factory(*definitions) -> FieldStore:
        registry = {d.name: d for d in builtin_bar_field_definitions()}
        for d in definitions:
            registry[d.name] = d
        return FieldStore(registry, location=FieldStoreLocation(root=tmp_path / "fields"))

    return _factory


def write_basket_file(
    basket_root: Path,
    etf_id: str,
    shares_outstanding_per_unit: str,
    constituents: list[tuple[str, str]],
) -> None:
    """Write a synthetic issuer basket JSON file for ``etf_id``."""
    basket_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "etf_id": etf_id,
        "shares_outstanding_per_unit": shares_outstanding_per_unit,
        "constituents": [{"constituent_id": cid, "shares": shares} for cid, shares in constituents],
    }
    (basket_root / f"{etf_id}.json").write_text(json.dumps(payload))

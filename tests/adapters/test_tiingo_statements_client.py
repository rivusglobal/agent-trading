"""Tests for decoupled Tiingo raw quarterly statement parsing and seed floor."""

from __future__ import annotations

from datetime import date, datetime, timezone
from http import HTTPStatus
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from numpy.testing import assert_allclose

from rivus.adapters.tiingo import statements_job as tiingo_statements_job
from rivus.adapters.tiingo.client import HttpTiingoClient
from rivus.adapters.tiingo.constant import (
    TIINGO_HISTORY_FLOOR,
    TIINGO_PLAN_TICKER_LIMIT_MARKER,
)
from rivus.adapters.tiingo.statements_job import run_tiingo_statements_job
from rivus.adapters.tiingo.statements_source import (
    SOURCE as TIINGO_STATEMENTS_SOURCE,
)
from rivus.adapters.tiingo.statements_source import tiingo_statement_field_definitions
from rivus.core.infra.storage.store import StorageBackend
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.ingestion.catalog_writer import AvailabilityWrite
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_TIINGO,
    CLIENT_TIINGO_STATEMENTS,
)
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.types import CarryRoute
from tests.v3.fields.ingestion.conftest import InMemoryCatalogBackend


def _mock_session(payload: list[dict[str, Any]], *, status_code: int = HTTPStatus.OK) -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = payload
    response.text = ""
    session = MagicMock()
    session.get.return_value = response
    return session


def _statement_row(
    *,
    filing_date: str,
    year: int,
    quarter: int,
    income_codes: dict[str, float] | None = None,
    include_ttm_and_overview: bool = False,
) -> dict[str, Any]:
    income_statement = [
        {"dataCode": code, "value": value} for code, value in (income_codes or {}).items()
    ]
    statement_data: dict[str, list[dict[str, Any]]] = {"incomeStatement": income_statement}
    if include_ttm_and_overview:
        statement_data["overview"] = [
            {"dataCode": "roe", "value": 0.25},
            {"dataCode": "bvps", "value": 10.0},
            {"dataCode": "rps", "value": 20.0},
        ]
        statement_data["cashFlow"] = [
            {"dataCode": "ncfo", "value": 500.0},
            {"dataCode": "payDiv", "value": -25.0},
        ]
        statement_data["balanceSheet"] = [
            {"dataCode": "sharesBasic", "value": 100.0},
        ]
    return {
        "date": filing_date,
        "year": year,
        "quarter": quarter,
        "statementData": statement_data,
    }


def test_fetch_statements_preserves_first_three_quarters_without_ttm_or_overview() -> None:
    payload = [
        _statement_row(
            filing_date="2024-02-02",
            year=2023,
            quarter=4,
            income_codes={"revenue": 100.0, "ebitda": 30.0, "grossProfit": 45.0},
        ),
        _statement_row(
            filing_date="2024-05-03",
            year=2024,
            quarter=1,
            income_codes={"revenue": 110.0, "ebitda": 33.0, "grossProfit": 50.0},
        ),
        _statement_row(
            filing_date="2024-08-02",
            year=2024,
            quarter=2,
            income_codes={"revenue": 120.0, "ebitda": 36.0, "grossProfit": 55.0},
        ),
    ]
    session = _mock_session(payload)
    client = HttpTiingoClient(token="test-token", session=session)

    records = client.fetch_statements("AAPL", date(2024, 1, 1), date(2024, 12, 31))

    assert [r.filing_date for r in records] == [
        date(2024, 2, 2),
        date(2024, 5, 3),
        date(2024, 8, 2),
    ]
    assert [r.fiscal_period_end for r in records] == [
        date(2023, 12, 31),
        date(2024, 3, 31),
        date(2024, 6, 30),
    ]
    revenues = [dict(r.statement_values)["tiingo_revenue"] for r in records]
    ebitdas = [dict(r.statement_values)["tiingo_ebitda"] for r in records]
    gross_profits = [dict(r.statement_values)["tiingo_gross_profit"] for r in records]
    assert_allclose(revenues, [100.0, 110.0, 120.0])
    assert_allclose(ebitdas, [30.0, 33.0, 36.0])
    assert_allclose(gross_profits, [45.0, 50.0, 55.0])

    # Carry-in padding is 182 days (one quarter + filing lag), not the 4-quarter TTM padding.
    _, kwargs = session.get.call_args
    assert kwargs["params"]["startDate"] == "2023-07-03"
    assert kwargs["params"]["endDate"] == "2024-12-31"


def test_fetch_fundamentals_keeps_four_quarter_ttm_gate_unchanged() -> None:
    payload = [
        _statement_row(
            filing_date="2024-02-02",
            year=2023,
            quarter=4,
            income_codes={"revenue": 100.0},
            include_ttm_and_overview=True,
        ),
        _statement_row(
            filing_date="2024-05-03",
            year=2024,
            quarter=1,
            income_codes={"revenue": 110.0},
            include_ttm_and_overview=True,
        ),
        _statement_row(
            filing_date="2024-08-02",
            year=2024,
            quarter=2,
            income_codes={"revenue": 120.0},
            include_ttm_and_overview=True,
        ),
        _statement_row(
            filing_date="2024-11-01",
            year=2024,
            quarter=3,
            income_codes={"revenue": 130.0},
            include_ttm_and_overview=True,
        ),
    ]
    fundamentals_client = HttpTiingoClient(token="test-token", session=_mock_session(payload))
    statements_client = HttpTiingoClient(token="test-token", session=_mock_session(payload))

    fund_records = fundamentals_client.fetch_fundamentals(
        "AAPL", date(2024, 1, 1), date(2024, 12, 31)
    )
    stmt_records = statements_client.fetch_statements("AAPL", date(2024, 1, 1), date(2024, 12, 31))

    # fetch_fundamentals still requires 4 trailing quarters for div_ttm_ps (only 4th survives).
    assert [r.filing_date for r in fund_records] == [date(2024, 11, 1)]
    assert_allclose([fund_records[0].div_ttm_ps], [1.0])

    # fetch_statements preserves all 4 quarters (recovers the 3 earliest quarters).
    assert [r.filing_date for r in stmt_records] == [
        date(2024, 2, 2),
        date(2024, 5, 3),
        date(2024, 8, 2),
        date(2024, 11, 1),
    ]


def test_fetch_statements_excludes_annual_rows_and_carries_in_latest_pre_start() -> None:
    payload = [
        _statement_row(
            filing_date="2023-08-01", year=2023, quarter=2, income_codes={"revenue": 80.0}
        ),
        _statement_row(
            filing_date="2023-11-01", year=2023, quarter=3, income_codes={"revenue": 90.0}
        ),
        # Annual/FY row (quarter == 0) shares filing date with Q4 and must be excluded.
        _statement_row(
            filing_date="2024-02-02", year=2023, quarter=0, income_codes={"revenue": 999.0}
        ),
        _statement_row(
            filing_date="2024-02-02", year=2023, quarter=4, income_codes={"revenue": 100.0}
        ),
    ]
    client = HttpTiingoClient(token="test-token", session=_mock_session(payload))

    records = client.fetch_statements("AAPL", date(2024, 1, 1), date(2024, 6, 30))

    assert [r.filing_date for r in records] == [date(2023, 11, 1), date(2024, 2, 2)]
    assert_allclose([dict(r.statement_values)["tiingo_revenue"] for r in records], [90.0, 100.0])


def test_fetch_statements_raises_cannot_serve_with_statements_client_name() -> None:
    response = MagicMock()
    response.status_code = HTTPStatus.BAD_REQUEST
    response.text = f"Free and Power {TIINGO_PLAN_TICKER_LIMIT_MARKER}."
    session = MagicMock()
    session.get.return_value = response
    client = HttpTiingoClient(token="test-token", session=session)

    with pytest.raises(SourceCannotServeInstrumentError) as stmt_exc:
        client.fetch_statements("MIDCAP", date(2024, 1, 1), date(2024, 12, 31))
    assert stmt_exc.value.client == CLIENT_TIINGO_STATEMENTS

    with pytest.raises(SourceCannotServeInstrumentError) as fund_exc:
        client.fetch_fundamentals("MIDCAP", date(2024, 1, 1), date(2024, 12, 31))
    assert fund_exc.value.client == CLIENT_TIINGO


def test_run_tiingo_statements_job_stores_early_quarters_and_dedups_same_filing_date(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    recorded_writes: list[AvailabilityWrite] = []
    monkeypatch.setattr(
        tiingo_statements_job,
        "write_availability",
        lambda _catalog, write: recorded_writes.append(write),
    )
    payload = [
        _statement_row(
            filing_date="2024-02-02", year=2023, quarter=4, income_codes={"revenue": 100.0}
        ),
        # Catch-up dual filing on the same day: later fiscal period supersedes earlier one.
        _statement_row(
            filing_date="2024-05-03", year=2024, quarter=1, income_codes={"revenue": 110.0}
        ),
        _statement_row(
            filing_date="2024-05-03", year=2024, quarter=2, income_codes={"revenue": 115.0}
        ),
    ]
    client = HttpTiingoClient(token="test-token", session=_mock_session(payload))
    catalog = FieldCatalogStore(cast(StorageBackend, InMemoryCatalogBackend()))
    store = FieldStore(
        {d.name: d for d in tiingo_statement_field_definitions()},
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    scope = FieldJobScope(
        store=store,
        catalog=catalog,
        instruments=["AAPL"],
        start=date(2024, 1, 1),
        end=date(2024, 12, 31),
    )

    run_tiingo_statements_job(client=client, scope=scope)

    stored = store.read_stored("AAPL", "tiingo_revenue")
    assert [obs.timestamp for obs in stored] == [
        datetime(2024, 2, 3, 4, 59, tzinfo=timezone.utc),
        datetime(2024, 5, 4, 3, 59, tzinfo=timezone.utc),
    ]
    assert_allclose([obs.value for obs in stored], [100.0, 115.0])

    rev_writes = [w for w in recorded_writes if w.field_name == "tiingo_revenue"]
    assert len(rev_writes) == 1
    assert rev_writes[0].client == CLIENT_TIINGO_STATEMENTS
    assert rev_writes[0].status is AvailabilityStatus.CACHED
    assert rev_writes[0].earliest_obs == date(2024, 2, 3)
    assert rev_writes[0].latest_obs == date(2024, 5, 4)


def test_tiingo_statements_source_uses_history_floor_seed_start() -> None:
    assert TIINGO_STATEMENTS_SOURCE.seed_start == TIINGO_HISTORY_FLOOR
    assert TIINGO_STATEMENTS_SOURCE.seed_lookback_days is None

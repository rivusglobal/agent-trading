"""Broadcast RequestKey.SOURCE_OWNED (macro_*) resolution, readiness, and PIT causality."""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Collection

import pytest

from rivus.adapters.macro.constant import (
    CLIENT_MACRO_RELEASE,
    CLIENT_MACRO_RELEASE_BLS,
    MACRO_ACTUAL,
    MACRO_CPI_INSTRUMENT,
    MACRO_FOMC_INSTRUMENT,
    MACRO_GDP_INSTRUMENT,
    MACRO_IS_UNSCHEDULED,
    MACRO_NFP_INSTRUMENT,
    MACRO_PCE_INSTRUMENT,
    MACRO_PPI_INSTRUMENT,
    MACRO_REF_PERIOD,
    MACRO_RETAIL_INSTRUMENT,
    MACRO_SURPRISE_Z,
)
from rivus.adapters.macro.source import BLS_SOURCE, SOURCE
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.catalog.field_client_availability import FieldClientAvailability
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.constant import (
    BUILTIN_BAR_FIELD_NAMES,
    UNBOUNDED_CARRY,
)
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.fields.errors import FieldCoverageError
from rivus.core.market_data.fields.field.load_plan import (
    FieldCoverageConfigError,
    resolve_field_load_plan,
)
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.field.types import FieldCadence, FieldObservation
from rivus.core.market_data.fields.ingestion.field.writer import write_field_series
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionFamily,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
)
from rivus.core.market_data.fields.ingestion.source_registry import (
    broadcast_instruments_by_field,
    broadcast_instruments_for_field,
    is_broadcast_source_owned_field,
)
from rivus.core.market_data.fields.instrument_meta import InstrumentMeta
from rivus.core.market_data.fields.types import AlignmentPolicy, CarryRoute, ResolvedUniverse
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.trading.engine.field.health_check import check_field_health
from rivus.core.trading.engine.field.readiness import evaluate_scoped_field_readiness
from rivus.core.trading.engine.field.types import FieldReadinessStatus

UTC = timezone.utc


class _FakeCatalog:
    def __init__(self, rows: Collection[FieldClientAvailability]) -> None:
        self._rows = list(rows)
        self.calls: list[tuple[tuple[str, ...], frozenset[str]]] = []

    def list_availabilities_for_fields(
        self, field_names: Collection[str], instrument_ids: Collection[str]
    ) -> dict[str, list[FieldClientAvailability]]:
        wanted_fields = tuple(sorted(field_names))
        wanted_ids = frozenset(instrument_ids)
        self.calls.append((wanted_fields, wanted_ids))
        return {
            name: [
                row
                for row in self._rows
                if row.field_name == name and row.instrument_id in wanted_ids
            ]
            for name in field_names
        }


def _row(field_name: str, instrument_id: str, client: str) -> FieldClientAvailability:
    return FieldClientAvailability(
        field_name=field_name,
        instrument_id=instrument_id,
        client=client,
        status=AvailabilityStatus.CACHED,
        preference_rank=1,
        fetch_field_id=f"{client}:{field_name}",
    )


def test_macro_sources_declare_disjoint_broadcast_scopes() -> None:
    assert SOURCE.broadcast_scope is True
    assert BLS_SOURCE.broadcast_scope is True
    for field_name in (MACRO_ACTUAL, MACRO_REF_PERIOD, MACRO_SURPRISE_Z):
        assert is_broadcast_source_owned_field(field_name)
        assert broadcast_instruments_for_field(field_name) == (
            MACRO_CPI_INSTRUMENT,
            MACRO_GDP_INSTRUMENT,
            MACRO_NFP_INSTRUMENT,
            MACRO_PCE_INSTRUMENT,
            MACRO_PPI_INSTRUMENT,
            MACRO_RETAIL_INSTRUMENT,
        )
    assert is_broadcast_source_owned_field(MACRO_IS_UNSCHEDULED)
    assert broadcast_instruments_for_field(MACRO_IS_UNSCHEDULED) == (MACRO_FOMC_INSTRUMENT,)
    assert not is_broadcast_source_owned_field("xbrl_roe")
    assert broadcast_instruments_for_field("xbrl_roe") == ()
    assert not is_broadcast_source_owned_field("espn_odds_close_home_implied_prob")
    assert broadcast_instruments_for_field("espn_odds_close_home_implied_prob") == ()


def test_invalid_broadcast_source_declaration_fails_loudly() -> None:
    defn = FieldDefinition(
        name="custom_macro",
        cadence=FieldCadence.EVENT,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description="test",
    )

    def _make_invalid_source(
        *,
        request_key: RequestKey,
        owned_scope: tuple[str, ...] = (),
        broadcast_scope_by_field: tuple[tuple[str, tuple[str, ...]], ...] = (),
    ) -> IngestionSource:
        return IngestionSource(
            client="custom_macro_src",
            shape=IngestionShape.WINDOW,
            schedule=SchedulePolicy.MANUAL_ONLY,
            family=IngestionFamily.MARKET_DERIVED,
            coverage=CatalogCoverage(asset_classes=frozenset(), listed_only=True),
            field_definitions=(defn,),
            credentials=(),
            shared_client=None,
            seed_lookback_days=None,
            daily_max_window_days=7,
            cli_name="custom-macro",
            description="test",
            request_key=request_key,
            owned_scope=owned_scope,
            broadcast_scope=True,
            broadcast_scope_by_field=broadcast_scope_by_field,
        )

    with pytest.raises(ValueError, match="broadcast_scope"):
        _make_invalid_source(request_key=RequestKey.CATALOG_INSTRUMENT)
    with pytest.raises(ValueError, match="broadcast_scope_by_field"):
        _make_invalid_source(
            request_key=RequestKey.SOURCE_OWNED,
            owned_scope=("macro_x",),
            broadcast_scope_by_field=(("undeclared_field", ("macro_x",)),),
        )
    with pytest.raises(ValueError, match="owned_scope"):
        _make_invalid_source(
            request_key=RequestKey.SOURCE_OWNED,
            owned_scope=("macro_x",),
            broadcast_scope_by_field=(("custom_macro", ("macro_outside",)),),
        )


def test_resolve_field_load_plan_mixes_equity_and_broadcast_macro_in_one_query() -> None:
    catalog = _FakeCatalog(
        [
            _row("xbrl_roe_m2", "AAPL", "sec_xbrl"),
            _row("xbrl_roe_m2", "macro_cpi", "sec_xbrl"),
            _row(MACRO_ACTUAL, MACRO_CPI_INSTRUMENT, CLIENT_MACRO_RELEASE_BLS),
            _row(MACRO_ACTUAL, MACRO_GDP_INSTRUMENT, CLIENT_MACRO_RELEASE),
            _row(MACRO_ACTUAL, "AAPL", CLIENT_MACRO_RELEASE),
            _row(MACRO_IS_UNSCHEDULED, MACRO_FOMC_INSTRUMENT, CLIENT_MACRO_RELEASE),
        ]
    )
    fields = ("xbrl_roe", MACRO_ACTUAL, MACRO_IS_UNSCHEDULED)
    plan = resolve_field_load_plan(
        fields,
        ["tiingo_iex:AAPL"],
        catalog,
        broadcast_instruments_by_field=broadcast_instruments_by_field(fields),
    )
    assert len(catalog.calls) == 1
    assert {(s.field_name, s.instrument_id, s.client) for s in plan.selections} == {
        ("xbrl_roe", "AAPL", "sec_xbrl"),
        (MACRO_ACTUAL, MACRO_CPI_INSTRUMENT, CLIENT_MACRO_RELEASE_BLS),
        (MACRO_ACTUAL, MACRO_GDP_INSTRUMENT, CLIENT_MACRO_RELEASE),
        (MACRO_IS_UNSCHEDULED, MACRO_FOMC_INSTRUMENT, CLIENT_MACRO_RELEASE),
    }


def test_resolve_field_load_plan_fails_when_broadcast_field_has_zero_rows() -> None:
    catalog = _FakeCatalog([_row("xbrl_roe", "AAPL", "sec_xbrl")])
    with pytest.raises(FieldCoverageConfigError, match=MACRO_CPI_INSTRUMENT):
        resolve_field_load_plan(
            [MACRO_ACTUAL],
            ["tiingo_iex:AAPL"],
            catalog,
            broadcast_instruments_by_field=broadcast_instruments_by_field([MACRO_ACTUAL]),
        )


@pytest.mark.parametrize("carry_route", [CarryRoute.ENGINE, CarryRoute.EVAL])
def test_macro_pit_release_causality_and_unbounded_carry_alignment(
    tmp_path: Path, carry_route: CarryRoute
) -> None:
    defs = {d.name: d for d in (*SOURCE.field_definitions, *BLS_SOURCE.field_definitions)}
    bar_ts = datetime(2025, 1, 10, 0, 0, tzinfo=UTC)
    live_bars = {
        "us_equity:AAPL": {
            "1d": [
                Bar(
                    timestamp=bar_ts,
                    open=200.0,
                    high=201.0,
                    low=199.0,
                    close=200.5,
                    volume=1000.0,
                    instrument_id="us_equity:AAPL",
                    frequency=Frequency.D_1,
                )
            ]
        }
    }
    store = FieldStore(
        defs,
        location=FieldStoreLocation(root=tmp_path / "fields"),
        policy=FieldSeriesPolicy(live_bars=live_bars, carry_route=carry_route),
    )
    jan_release = datetime(2025, 1, 15, 13, 30, tzinfo=UTC)
    feb_release = datetime(2025, 2, 12, 13, 30, tzinfo=UTC)
    mar_future = datetime(2025, 3, 12, 13, 30, tzinfo=UTC)
    write_field_series(
        store,
        MACRO_CPI_INSTRUMENT,
        MACRO_ACTUAL,
        [
            FieldObservation(jan_release, 0.4),
            FieldObservation(feb_release, 0.5),
            FieldObservation(mar_future, 9.9),
        ],
    )
    fomc_ts = datetime(2025, 1, 29, 19, 0, tzinfo=UTC)
    write_field_series(
        store,
        MACRO_FOMC_INSTRUMENT,
        MACRO_IS_UNSCHEDULED,
        [FieldObservation(fomc_ts, 0.0)],
    )

    universe = ResolvedUniverse(
        full_instruments=("us_equity:AAPL",),
        active_instruments=("us_equity:AAPL",),
        metas={"us_equity:AAPL": InstrumentMeta(instrument_id="us_equity:AAPL")},
    )

    def ctx_at(ts: datetime, grid: BarGrid) -> DataContext:
        return DataContext(
            timestamp=ts,
            universe=universe,
            _store=store,
            bar_grid=grid,
            _declared_field_names=frozenset({MACRO_ACTUAL, MACRO_IS_UNSCHEDULED}),
        )

    hourly_grid = BarGrid(Frequency.H_1, MarketCalendar.CONTINUOUS)
    before_jan = ctx_at(datetime(2025, 1, 15, 13, 0, tzinfo=UTC), hourly_grid)
    assert math.isnan(before_jan.get_field(MACRO_CPI_INSTRUMENT, MACRO_ACTUAL, 1)[0])
    assert before_jan.get_raw_field(MACRO_CPI_INSTRUMENT, MACRO_ACTUAL) == []

    at_jan = ctx_at(jan_release, hourly_grid)
    assert at_jan.get_field(MACRO_CPI_INSTRUMENT, MACRO_ACTUAL, 1) == [pytest.approx(0.4)]
    assert at_jan.get_raw_field(MACRO_CPI_INSTRUMENT, MACRO_ACTUAL) == [
        FieldObservation(jan_release, 0.4)
    ]

    # 28 days later, 30 minutes before Feb print: UNBOUNDED_CARRY carries 0.4, zero lookahead.
    before_feb = ctx_at(datetime(2025, 2, 12, 13, 0, tzinfo=UTC), hourly_grid)
    assert before_feb.get_field(MACRO_CPI_INSTRUMENT, MACRO_ACTUAL, 1) == [pytest.approx(0.4)]
    assert before_feb.get_raw_field(MACRO_CPI_INSTRUMENT, MACRO_ACTUAL) == [
        FieldObservation(jan_release, 0.4)
    ]

    at_feb = ctx_at(feb_release, hourly_grid)
    assert at_feb.get_field(MACRO_CPI_INSTRUMENT, MACRO_ACTUAL, 1) == [pytest.approx(0.5)]
    assert at_feb.get_raw_field(MACRO_CPI_INSTRUMENT, MACRO_ACTUAL) == [
        FieldObservation(jan_release, 0.4),
        FieldObservation(feb_release, 0.5),
    ]

    # Multi-slot read on an XNYS daily grid does not trigger MixedCalendarLookbackError and
    # respects release instant UTC ordering against session midnights.
    xnys_grid = BarGrid(Frequency.D_1, MarketCalendar.XNYS)
    on_jan_15_open = ctx_at(datetime(2025, 1, 15, 0, 0, tzinfo=UTC), xnys_grid)
    assert all(
        math.isnan(v) for v in on_jan_15_open.get_field(MACRO_CPI_INSTRUMENT, MACRO_ACTUAL, 3)
    )
    on_jan_16_open = ctx_at(datetime(2025, 1, 16, 0, 0, tzinfo=UTC), xnys_grid)
    jan_16_vals = on_jan_16_open.get_field(MACRO_CPI_INSTRUMENT, MACRO_ACTUAL, 3)
    assert math.isnan(jan_16_vals[0]) and math.isnan(jan_16_vals[1])
    assert jan_16_vals[2] == pytest.approx(0.4)

    on_fomc_day_midnight = ctx_at(datetime(2025, 1, 29, 0, 0, tzinfo=UTC), xnys_grid)
    assert math.isnan(
        on_fomc_day_midnight.get_field(MACRO_FOMC_INSTRUMENT, MACRO_IS_UNSCHEDULED, 1)[0]
    )
    on_next_session = ctx_at(datetime(2025, 1, 30, 0, 0, tzinfo=UTC), xnys_grid)
    assert on_next_session.get_field(MACRO_FOMC_INSTRUMENT, MACRO_IS_UNSCHEDULED, 1) == [
        pytest.approx(0.0)
    ]

    with pytest.raises(FieldCoverageError):
        at_feb.get_field(MACRO_GDP_INSTRUMENT, MACRO_ACTUAL, 1)


def test_readiness_and_health_check_for_broadcast_and_equity_fields(tmp_path: Path) -> None:
    roe_def = FieldDefinition(
        name="xbrl_roe",
        cadence=FieldCadence.QUARTERLY,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description="roe",
    )
    macro_defs = {d.name: d for d in SOURCE.field_definitions}
    declared = {
        "xbrl_roe": roe_def,
        MACRO_ACTUAL: macro_defs[MACRO_ACTUAL],
        MACRO_IS_UNSCHEDULED: macro_defs[MACRO_IS_UNSCHEDULED],
    }
    builtin_defs = {
        name: FieldDefinition(
            name=name,
            cadence=FieldCadence.DAILY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=name,
        )
        for name in BUILTIN_BAR_FIELD_NAMES
    }
    store = FieldStore(
        {**builtin_defs, **declared},
        location=FieldStoreLocation(root=tmp_path / "fields"),
    )
    today_utc = date(2025, 2, 20)
    write_field_series(
        store, "AAPL", "xbrl_roe", [FieldObservation(datetime(2025, 2, 1, 20, 0, tzinfo=UTC), 0.2)]
    )
    write_field_series(
        store,
        MACRO_CPI_INSTRUMENT,
        MACRO_ACTUAL,
        [FieldObservation(datetime(2025, 2, 12, 13, 30, tzinfo=UTC), 0.5)],
    )
    assert check_field_health(store, declared, ("AAPL",), today_utc) is not None

    write_field_series(
        store,
        MACRO_FOMC_INSTRUMENT,
        MACRO_IS_UNSCHEDULED,
        [FieldObservation(datetime(2025, 1, 29, 19, 0, tzinfo=UTC), 0.0)],
    )
    assert check_field_health(store, declared, ("AAPL",), today_utc) is None

    findings = evaluate_scoped_field_readiness(
        declared,
        frozenset(
            {
                ("xbrl_roe", "AAPL"),
                (MACRO_ACTUAL, MACRO_CPI_INSTRUMENT),
                (MACRO_IS_UNSCHEDULED, MACRO_FOMC_INSTRUMENT),
            }
        ),
        {
            "xbrl_roe": ("AAPL",),
            MACRO_ACTUAL: (MACRO_CPI_INSTRUMENT,),
            MACRO_IS_UNSCHEDULED: (MACRO_FOMC_INSTRUMENT,),
        },
        lambda field_name, instrument_id: (
            datetime(2025, 2, 12, 13, 30, tzinfo=UTC)
            if (field_name, instrument_id)
            in {
                ("xbrl_roe", "AAPL"),
                (MACRO_ACTUAL, MACRO_CPI_INSTRUMENT),
                (MACRO_IS_UNSCHEDULED, MACRO_FOMC_INSTRUMENT),
            }
            else None
        ),
        today_utc,
    )
    assert all(f.status is FieldReadinessStatus.FRESH for f in findings)
    assert {(f.field_name, f.instrument_id) for f in findings} == {
        ("xbrl_roe", "AAPL"),
        (MACRO_ACTUAL, MACRO_CPI_INSTRUMENT),
        (MACRO_IS_UNSCHEDULED, MACRO_FOMC_INSTRUMENT),
    }

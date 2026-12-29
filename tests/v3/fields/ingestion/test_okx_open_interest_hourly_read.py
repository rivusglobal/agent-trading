"""Open interest is a level: an hourly read of day-stamped history is covered, not skipped (I77)."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from rivus.adapters.okx.market_data.derivatives_source import (
    liquidation_notional_usd_field_definition,
    open_interest_usd_field_definition,
)
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.fields.constant import OPEN_INTEREST_USD, UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    ConflictingFieldDefinitionError,
    register_definitions,
)
from rivus.core.market_data.fields.types import AlignmentPolicy, CarryRoute
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid, Frequency

COIN = "okx_perp:BTC-USDT-SWAP"
HOURLY = BarGrid(Frequency.H_1, MarketCalendar.CONTINUOUS)


def test_day_stamped_open_interest_reads_on_every_hourly_slot(tmp_path: Path) -> None:
    store = FieldStore(
        {OPEN_INTEREST_USD: open_interest_usd_field_definition()},
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    day = datetime(2024, 2, 6, tzinfo=timezone.utc)
    store.append_many(
        COIN,
        OPEN_INTEREST_USD,
        [FieldObservation(day + timedelta(days=n), 100.0 + n) for n in range(4)],
    )

    values = store.read_aligned(
        COIN, OPEN_INTEREST_USD, 24, HOURLY, asof=day + timedelta(days=2, hours=11)
    )

    assert not any(math.isnan(v) for v in values)
    assert values == [101.0] * 12 + [102.0] * 12


def test_registering_open_interest_replaces_its_stored_last_in_grid_definition(
    catalog: FieldCatalogStore,
) -> None:
    stored = open_interest_usd_field_definition()
    catalog.put_definition(
        type(stored)(
            name=stored.name,
            cadence=stored.cadence,
            alignment_policy=AlignmentPolicy.LAST_IN_GRID,
            carry=UNBOUNDED_CARRY,
            description="stored before I77",
        )
    )

    register_definitions(
        catalog,
        [open_interest_usd_field_definition(), liquidation_notional_usd_field_definition()],
    )

    definition = catalog.get_definition(OPEN_INTEREST_USD)
    assert definition is not None and definition.alignment_policy is AlignmentPolicy.FFILL


def test_a_name_that_stopped_publishing_stops_being_carried_after_a_day(tmp_path: Path) -> None:
    store = FieldStore(
        {OPEN_INTEREST_USD: open_interest_usd_field_definition()},
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    first = datetime(2024, 2, 6, tzinfo=timezone.utc)
    last = first + timedelta(days=1)
    store.append_many(
        COIN, OPEN_INTEREST_USD, [FieldObservation(first, 99.0), FieldObservation(last, 100.0)]
    )

    values = store.read_aligned(COIN, OPEN_INTEREST_USD, 4, HOURLY, asof=last + timedelta(hours=26))

    assert values[:1] == [100.0] and all(math.isnan(v) for v in values[1:])


def test_another_conflicting_alignment_still_raises(catalog: FieldCatalogStore) -> None:
    catalog.put_definition(liquidation_notional_usd_field_definition())
    clash = liquidation_notional_usd_field_definition().model_copy(
        update={"alignment_policy": AlignmentPolicy.FFILL}
    )

    with pytest.raises(ConflictingFieldDefinitionError):
        register_definitions(catalog, [clash])


def test_a_missed_hour_inside_hourly_open_interest_reads_nan_not_the_stale_value(
    tmp_path: Path,
) -> None:
    store = FieldStore(
        {OPEN_INTEREST_USD: open_interest_usd_field_definition()},
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    start = datetime(2024, 2, 6, tzinfo=timezone.utc)
    hours = [0, 1, 2, 4, 5]
    store.append_many(
        COIN,
        OPEN_INTEREST_USD,
        [FieldObservation(start + timedelta(hours=h), float(h)) for h in hours],
    )

    values = store.read_aligned(COIN, OPEN_INTEREST_USD, 3, HOURLY, asof=start + timedelta(hours=5))

    assert math.isnan(values[0]) and values[1:] == [4.0, 5.0]


def test_a_row_after_a_long_hole_is_carried_one_cadence_not_the_hole(tmp_path: Path) -> None:
    store = FieldStore(
        {OPEN_INTEREST_USD: open_interest_usd_field_definition()},
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(carry_route=CarryRoute.EVAL),
    )
    start = datetime(2024, 2, 1, tzinfo=timezone.utc)
    stamps = [start + timedelta(days=d) for d in (0, 1, 2, 62)]
    store.append_many(
        COIN, OPEN_INTEREST_USD, [FieldObservation(t, float(n)) for n, t in enumerate(stamps)]
    )

    values = store.read_aligned(
        COIN, OPEN_INTEREST_USD, 2, HOURLY, asof=stamps[-1] + timedelta(days=59)
    )

    assert all(math.isnan(v) for v in values)

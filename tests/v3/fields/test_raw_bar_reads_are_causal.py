"""A raw price-bar read returns only bars that have closed at the context's time."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.market_data.catalog.field_store import builtin_bar_field_definitions
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.instrument_meta import InstrumentMeta
from rivus.core.market_data.fields.types import CarryRoute, ResolvedUniverse
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid, Frequency

_BTC = "coinbase_spot:BTC-USD"
_DAY = datetime(2026, 3, 2, tzinfo=timezone.utc)


def test_raw_bar_reads_stop_at_the_last_closed_bar(tmp_path: Path) -> None:
    bars = [
        Bar(_BTC, _DAY + timedelta(days=n), Frequency.D_1, n, n, n, n, 1.0) for n in range(1, 7)
    ]
    store = FieldStore(
        {d.name: d for d in builtin_bar_field_definitions()},
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(live_bars={_BTC: {"1d": bars}}, carry_route=CarryRoute.ENGINE),
    )
    universe = ResolvedUniverse((_BTC,), (_BTC,), {_BTC: InstrumentMeta(_BTC)})
    ctx = DataContext(
        # Noon inside bar 4: bars 1-3 have closed, 4 is still open, 5 and 6 are later.
        timestamp=_DAY + timedelta(days=4, hours=12),
        universe=universe,
        _store=store,
        bar_grid=BarGrid(Frequency.D_1, MarketCalendar.CONTINUOUS),
    )
    for read in (ctx.get_raw_bar_field, ctx.get_raw_bar_field_or_empty):
        assert [o.value for o in read(_BTC, "close", "1d")] == [1.0, 2.0, 3.0]
        assert [o.value for o in read(_BTC, "close", "1d", window=2)] == [2.0, 3.0]

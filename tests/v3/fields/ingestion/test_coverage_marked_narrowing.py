"""Marked-scope resolution under narrowed CoverageDeclaration asset-class allowlists."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from rivus.adapters.okx.market_data.bar_columns_source import SOURCE as OKX_BAR_COLUMNS_SOURCE
from rivus.adapters.okx.market_data.bars_source import SOURCE as OKX_BARS_SOURCE
from rivus.adapters.tiingo.bars_source import SOURCE as TIINGO_BARS_SOURCE
from rivus.adapters.tiingo.bars_source import TIINGO_BARS_COVERAGE
from rivus.core.market_data.catalog.canonical import CanonicalInstrument
from rivus.core.market_data.catalog.ingest_mark import IngestMark
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.catalog.types import IngestFrequency
from rivus.core.market_data.fields.ingestion.coverage import (
    CatalogInstrumentSnapshot,
    CoverageDeclaration,
    resolve_instruments_by_source,
    resolve_marked_ids,
)
from rivus.core.market_data.fields.ingestion.errors import StaleIngestMarkError

_AS_OF = date(2026, 12, 15)
_MARKED_AT = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)


def _inst(
    instrument_id: str,
    asset_class: AssetClass,
    *,
    delisting_date: date | None = None,
) -> CanonicalInstrument:
    return CanonicalInstrument(
        instrument_id=instrument_id,
        asset_class=asset_class,
        name=instrument_id,
        exchange="OKX",
        currency="USDT",
        display_name=instrument_id,
        delisting_date=delisting_date,
    )


def _mark(instrument_id: str) -> IngestMark:
    return IngestMark(
        instrument_id=instrument_id,
        frequencies=frozenset({IngestFrequency.HOUR_1}),
        marked_by="operator",
        marked_at=_MARKED_AT,
        reason="test",
    )


def test_narrowed_declaration_admits_listed_marks_of_excluded_source_asset_class() -> None:
    """When a run narrows asset_classes (omitting crypto_spot), valid listed crypto_spot 1h marks
    must not be misclassified as stale marks for okx_bars or okx_bar_columns."""
    perps = [_inst("BTC", AssetClass.CRYPTO_PERP), _inst("ETH", AssetClass.CRYPTO_PERP)]
    tokenized = [_inst("AAPL-OKX", AssetClass.TOKENIZED_EQUITY)]
    spots = [_inst(f"COIN{i}-SPOT", AssetClass.CRYPTO_SPOT) for i in range(10)]
    catalog_by_class: dict[AssetClass, list[CanonicalInstrument]] = {
        AssetClass.CRYPTO_PERP: perps,
        AssetClass.TOKENIZED_EQUITY: tokenized,
        AssetClass.CRYPTO_SPOT: spots,
    }
    marks = [_mark(i.instrument_id) for rows in catalog_by_class.values() for i in rows]
    snapshot = CatalogInstrumentSnapshot(
        lister=lambda ac: catalog_by_class.get(ac, ()),
        mark_lister=lambda: marks,
    )
    declaration = CoverageDeclaration(
        asset_classes=frozenset(
            {
                AssetClass.US_EQUITY,
                AssetClass.CRYPTO_PERP,
                AssetClass.TOKENIZED_EQUITY,
                AssetClass.COMMODITY_PERP,
            }
        ),
        as_of=_AS_OF,
    )

    resolved = resolve_instruments_by_source(
        (OKX_BARS_SOURCE, OKX_BAR_COLUMNS_SOURCE), declaration, snapshot
    )

    assert resolved == {
        OKX_BARS_SOURCE.client: ("AAPL-OKX", "BTC", "ETH"),
        OKX_BAR_COLUMNS_SOURCE.client: ("AAPL-OKX", "BTC", "ETH"),
    }


def test_narrowed_declaration_still_raises_on_genuinely_stale_marks_over_limit() -> None:
    """Delisted or unlisted marks outside the source's own listed catalog coverage still fail."""
    perps = [_inst("BTC", AssetClass.CRYPTO_PERP)]
    spots = [
        _inst("DELISTED-SPOT", AssetClass.CRYPTO_SPOT, delisting_date=date(2026, 12, 1)),
    ]
    catalog_by_class: dict[AssetClass, list[CanonicalInstrument]] = {
        AssetClass.CRYPTO_PERP: perps,
        AssetClass.CRYPTO_SPOT: spots,
    }
    marks = [_mark("BTC"), _mark("DELISTED-SPOT"), _mark("MISSING-SYMBOL")]
    snapshot = CatalogInstrumentSnapshot(
        lister=lambda ac: catalog_by_class.get(ac, ()),
        mark_lister=lambda: marks,
    )
    declaration = CoverageDeclaration(
        asset_classes=frozenset({AssetClass.CRYPTO_PERP}),
        as_of=_AS_OF,
    )

    with pytest.raises(StaleIngestMarkError, match="DELISTED-SPOT"):
        resolve_instruments_by_source((OKX_BARS_SOURCE,), declaration, snapshot)


def test_disjoint_declaration_skips_marked_source_without_checking_marks() -> None:
    """A run whose asset_classes do not intersect the source does not fail on marks."""
    snapshot = CatalogInstrumentSnapshot(
        lister=lambda _ac: (),
        mark_lister=lambda: [_mark("ORPHAN")],
    )
    declaration = CoverageDeclaration(
        asset_classes=frozenset({AssetClass.US_EQUITY}),
        as_of=_AS_OF,
    )

    assert resolve_instruments_by_source((OKX_BARS_SOURCE,), declaration, snapshot) == {}


def test_another_sources_marks_at_the_same_frequency_are_not_stale() -> None:
    """A US-equity 1h mark belongs to ``tiingo_bars``; it must not fail or enter ``okx_bars``."""
    catalog_by_class = {
        AssetClass.CRYPTO_PERP: [_inst("BTC", AssetClass.CRYPTO_PERP)],
        AssetClass.US_EQUITY: [_inst("AAPL", AssetClass.US_EQUITY)],
    }
    snapshot = CatalogInstrumentSnapshot(
        lister=lambda ac: catalog_by_class.get(ac, ()),
        mark_lister=lambda: [_mark("BTC"), _mark("AAPL")],
    )
    declaration = CoverageDeclaration(
        asset_classes=frozenset({AssetClass.CRYPTO_PERP, AssetClass.US_EQUITY}), as_of=_AS_OF
    )

    resolved = resolve_instruments_by_source((OKX_BARS_SOURCE,), declaration, snapshot)

    assert resolved == {OKX_BARS_SOURCE.client: ("BTC",)}


@pytest.mark.parametrize("us_hourly_marks", [(), ("GLD",)])
def test_a_mark_outside_the_us_catalog_does_not_fail_tiingo_bars(
    us_hourly_marks: tuple[str, ...],
) -> None:
    perps = [_inst(f"COIN{i}", AssetClass.CRYPTO_PERP) for i in range(40)]
    catalog_by_class = {
        AssetClass.CRYPTO_PERP: perps,
        AssetClass.US_EQUITY: [_inst("GLD", AssetClass.US_EQUITY)],
    }
    daily = IngestMark(
        instrument_id="AAPL",
        frequencies=frozenset({IngestFrequency.DAY_1}),
        marked_by="operator",
        marked_at=_MARKED_AT,
        reason="test",
    )
    marks = [_mark(i.instrument_id) for i in perps] + [_mark("GONE-OKX"), daily]
    snapshot = CatalogInstrumentSnapshot(
        lister=lambda ac: catalog_by_class.get(ac, ()),
        mark_lister=lambda: marks + [_mark(name) for name in us_hourly_marks],
    )
    scope = resolve_marked_ids(TIINGO_BARS_SOURCE.client, TIINGO_BARS_COVERAGE, snapshot, _AS_OF)

    assert scope.admitted == frozenset(us_hourly_marks)

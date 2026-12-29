"""Unit and property tests for deterministic derivative underlying resolution."""

from __future__ import annotations

import logging

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rivus.core.market_data.catalog.canonical import (
    _US_EQUITY_CRYPTO_COLLISION_ALIASES,
    CanonicalInstrument,
    us_equity_ticker_from_canonical,
)
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.catalog.underlying_resolver import (
    DEFAULT_UNDERLYING_FREQUENCIES,
    UnderlyingBackfillTarget,
    extract_derivative_bare_ticker,
    resolve_derivative_underlying,
    resolve_us_equity_canonical_symbol,
)


class _DictCatalogLookup:
    def __init__(self, entries: dict[str, AssetClass]) -> None:
        self._instruments = {
            symbol: CanonicalInstrument(
                instrument_id=symbol,
                asset_class=asset_class,
                name=symbol,
                exchange="NASDAQ" if asset_class is AssetClass.US_EQUITY else "OKX",
                currency="USD",
                display_name=symbol,
            )
            for symbol, asset_class in entries.items()
        }

    def get_instrument(self, instrument_id: str) -> CanonicalInstrument | None:
        return self._instruments.get(instrument_id)


@pytest.mark.parametrize(
    ("derivative_id", "expected_bare"),
    [
        ("okx_perp:AAPL-USDT-SWAP", "AAPL"),
        ("okx_perp:USO-USDT-SWAP", "USO"),
        ("okx_perp:EWJ-USDT-SWAP", "EWJ"),
        ("okx_perp:BRK-B-USDT-SWAP", "BRK-B"),
        ("okx_perp:BRK.B-USDT-SWAP", "BRK.B"),
        ("gate_perp:NVDA_USDT", "NVDA"),
        ("USO-USDT-SWAP", "USO"),
        ("  okx_perp:msft-usdt-swap  ", "MSFT"),
        ("", ""),
    ],
)
def test_extract_derivative_bare_ticker(derivative_id: str, expected_bare: str) -> None:
    assert extract_derivative_bare_ticker(derivative_id) == expected_bare


def test_resolves_standard_and_collision_tokenized_equities() -> None:
    catalog = _DictCatalogLookup(
        {
            "AAPL": AssetClass.US_EQUITY,
            "BRK-B": AssetClass.US_EQUITY,
            "DAY": AssetClass.US_EQUITY,
            "EWJ-EQ": AssetClass.US_EQUITY,
            "USO-EQ": AssetClass.US_EQUITY,
            "EWJ": AssetClass.TOKENIZED_EQUITY,
            "USO": AssetClass.TOKENIZED_EQUITY,
        }
    )

    aapl = resolve_derivative_underlying(
        "okx_perp:AAPL-USDT-SWAP", AssetClass.TOKENIZED_EQUITY, catalog
    )
    assert aapl == UnderlyingBackfillTarget(
        derivative_id="okx_perp:AAPL-USDT-SWAP",
        canonical_equity_id="AAPL",
        fetch_equity_id="us_equity:AAPL",
        frequencies=DEFAULT_UNDERLYING_FREQUENCIES,
    )

    uso = resolve_derivative_underlying(
        "okx_perp:USO-USDT-SWAP", AssetClass.TOKENIZED_EQUITY, catalog
    )
    assert uso == UnderlyingBackfillTarget(
        derivative_id="okx_perp:USO-USDT-SWAP",
        canonical_equity_id="USO-EQ",
        fetch_equity_id="us_equity:USO",
        frequencies=("1d", "1h"),
    )

    ewj = resolve_derivative_underlying(
        "okx_perp:EWJ-USDT-SWAP", AssetClass.TOKENIZED_EQUITY, catalog
    )
    assert ewj == UnderlyingBackfillTarget(
        derivative_id="okx_perp:EWJ-USDT-SWAP",
        canonical_equity_id="EWJ-EQ",
        fetch_equity_id="us_equity:EWJ",
        frequencies=("1d", "1h"),
    )

    brk = resolve_derivative_underlying(
        "okx_perp:BRK.B-USDT-SWAP", AssetClass.TOKENIZED_EQUITY, catalog
    )
    assert brk is not None
    assert brk.canonical_equity_id == "BRK-B"
    assert brk.fetch_equity_id == "us_equity:BRK-B"

    cday = resolve_derivative_underlying(
        "okx_perp:CDAY-USDT-SWAP", AssetClass.TOKENIZED_EQUITY, catalog
    )
    assert cday is not None
    assert cday.canonical_equity_id == "DAY"
    assert cday.fetch_equity_id == "us_equity:DAY"


@given(
    bare=st.sampled_from(sorted(_US_EQUITY_CRYPTO_COLLISION_ALIASES.keys())),
    suffix=st.sampled_from(["-USDT-SWAP", "-USD-SWAP", "-USDT", "_USDT"]),
)
def test_all_collision_aliases_roundtrip_to_existing_us_equity(bare: str, suffix: str) -> None:
    expected_canonical = _US_EQUITY_CRYPTO_COLLISION_ALIASES[bare]
    catalog = _DictCatalogLookup(
        {
            expected_canonical: AssetClass.US_EQUITY,
            bare: AssetClass.CRYPTO_PERP,
        }
    )
    derivative_id = f"okx_perp:{bare}{suffix}"
    target = resolve_derivative_underlying(derivative_id, AssetClass.TOKENIZED_EQUITY, catalog)
    assert target is not None
    assert target.canonical_equity_id == expected_canonical
    assert target.fetch_equity_id == f"us_equity:{bare}"
    assert us_equity_ticker_from_canonical(target.canonical_equity_id) == bare
    assert resolve_us_equity_canonical_symbol(bare) == expected_canonical


@pytest.mark.parametrize(
    "derivative_id",
    [
        "okx_perp:OPENAI-USDT-SWAP",
        "okx_perp:ANTHROPIC-USDT-SWAP",
        "okx_perp:SPCX-USDT-SWAP",
    ],
)
def test_private_pre_ipo_perps_return_none_and_log(
    derivative_id: str, caplog: pytest.LogCaptureFixture
) -> None:
    catalog = _DictCatalogLookup({"AAPL": AssetClass.US_EQUITY})
    with caplog.at_level(logging.INFO):
        result = resolve_derivative_underlying(derivative_id, AssetClass.TOKENIZED_EQUITY, catalog)
    assert result is None
    assert any(
        rec.message == "derivative_underlying_not_in_us_equity_catalog" for rec in caplog.records
    )


def test_refuses_non_us_equity_catalog_entry() -> None:
    catalog = _DictCatalogLookup({"BTC": AssetClass.CRYPTO_PERP})
    assert (
        resolve_derivative_underlying(
            "okx_perp:BTC-USDT-SWAP", AssetClass.TOKENIZED_EQUITY, catalog
        )
        is None
    )


def test_commodity_perp_requires_explicit_map() -> None:
    catalog = _DictCatalogLookup({"USO-EQ": AssetClass.US_EQUITY})
    assert (
        resolve_derivative_underlying("okx_perp:XAU-USDT-SWAP", AssetClass.COMMODITY_PERP, catalog)
        is None
    )
    assert (
        resolve_derivative_underlying("okx_perp:CL-USDT-SWAP", AssetClass.COMMODITY_PERP, catalog)
        is None
    )
    mapped = resolve_derivative_underlying(
        "okx_perp:CL-USDT-SWAP",
        AssetClass.COMMODITY_PERP,
        catalog,
        commodity_etf_map={"CL": "USO"},
    )
    assert mapped == UnderlyingBackfillTarget(
        derivative_id="okx_perp:CL-USDT-SWAP",
        canonical_equity_id="USO-EQ",
        fetch_equity_id="us_equity:USO",
        frequencies=("1d", "1h"),
    )


@pytest.mark.parametrize(
    "asset_class",
    [
        AssetClass.US_EQUITY,
        AssetClass.CRYPTO_PERP,
        AssetClass.CRYPTO_SPOT,
        AssetClass.A_SHARE,
    ],
)
def test_non_derivative_asset_classes_return_none(asset_class: AssetClass) -> None:
    catalog = _DictCatalogLookup({"AAPL": AssetClass.US_EQUITY})
    assert resolve_derivative_underlying("us_equity:AAPL", asset_class, catalog) is None

"""Binance USD-M perpetual availability discovery."""

from __future__ import annotations

from typing import Final

from rivus.adapters.binance.client import BinanceClient
from rivus.adapters.okx.catalog_seed import CURATED_OKX_COINS
from rivus.core.market_data.bars.sources.client_bar_source import ClientBarSource
from rivus.core.market_data.catalog.schema import AssetClass, AvailabilityStatus
from rivus.core.market_data.discovery_base import FrequencyPlan, InstrumentSpec, ProviderPlan
from rivus.core.market_data.discovery_constants import CredentialsStatus

PROVIDER: Final = "binance"

_FREQUENCY_PLANS: tuple[FrequencyPlan, ...] = tuple(
    FrequencyPlan(
        frequency=frequency,
        static_status=AvailabilityStatus.FETCHABLE,
        probe_status=AvailabilityStatus.FETCHABLE,
        notes="Binance klines API serves multi-year history; no credentials required.",
    )
    for frequency in ("1m", "5m", "15m", "1h", "4h", "1d")
)


def curated_instruments() -> tuple[InstrumentSpec, ...]:
    """Curated coin list mapped to Binance USD-M perp instrument ids."""
    return tuple(
        InstrumentSpec(
            instrument_id=f"binance_um:{coin}USDT",
            symbol=coin,
            asset_class=AssetClass.CRYPTO_PERP,
            hint_start=hint_start,
        )
        for coin, hint_start in CURATED_OKX_COINS
        if coin != "POL"  # POL trades as POLUSDT on Binance only after migration windows
    )


def build_plan(instruments: tuple[InstrumentSpec, ...], enable_api: bool) -> ProviderPlan:
    """Build the Binance provider plan over the given USD-M perp instruments."""
    source = None
    if enable_api:
        source = ClientBarSource(BinanceClient())
    return ProviderPlan(
        provider=PROVIDER,
        asset_class=AssetClass.CRYPTO_PERP,
        credentials_status=CredentialsStatus.NOT_REQUIRED,
        credential_env_vars=(),
        instruments=instruments,
        frequency_plans=_FREQUENCY_PLANS,
        source=source,
        notes="Public klines API for binance_um perps.",
    )

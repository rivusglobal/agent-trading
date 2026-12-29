"""Shared provider-probe contracts for availability discovery."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING

from rivus.core.market_data.catalog.schema import AssetClass, AvailabilityStatus
from rivus.core.market_data.discovery_constants import CredentialsStatus

if TYPE_CHECKING:
    from rivus.core.market_data.bars.fetch_source import BarFetchSource


@dataclass(frozen=True)
class InstrumentSpec:
    """One instrument a provider can serve."""

    instrument_id: str  # prefixed, e.g. "<venue>_perp:BTC-USDT-SWAP"
    symbol: str  # bare symbol, e.g. "BTC" or "AAPL"
    asset_class: AssetClass
    hint_start: str  # earliest plausible history date (YYYY-MM-DD)


@dataclass(frozen=True)
class FrequencyPlan:
    """How one frequency behaves on a provider when the API confirms data."""

    frequency: str
    static_status: AvailabilityStatus  # status when API probing is disabled/fails
    probe_status: AvailabilityStatus  # status when a live probe returns bars
    notes: str
    # Documented vendor history depth for RECENT_ONLY frequencies; the recent
    # probe spans it so earliest is the real depth, not the probe window.
    depth: timedelta | None = None


@dataclass(frozen=True)
class ProviderPlan:
    """Everything the discovery engine needs to probe one provider."""

    provider: str
    asset_class: AssetClass
    credentials_status: CredentialsStatus
    credential_env_vars: tuple[str, ...]
    instruments: tuple[InstrumentSpec, ...]
    frequency_plans: tuple[FrequencyPlan, ...]
    source: "BarFetchSource | None"  # None => no live probing possible
    notes: str

    def frequency_plan(self, frequency: str) -> FrequencyPlan | None:
        return next((plan for plan in self.frequency_plans if plan.frequency == frequency), None)


# Lookback window used for the "latest bar" probe, per frequency. Small
# windows keep each probe to one cheap API call.
RECENT_PROBE_LOOKBACK: dict[str, timedelta] = {
    "1m": timedelta(days=2),
    "5m": timedelta(days=5),
    "15m": timedelta(days=10),
    "1h": timedelta(days=14),
    "4h": timedelta(days=30),
    "1d": timedelta(days=45),
    "1w": timedelta(days=60),
    "1M": timedelta(days=120),
}

# Window length used for the "earliest bar" probe at hint_start.
EARLY_PROBE_WINDOW: dict[str, timedelta] = {
    "1m": timedelta(days=3),
    "5m": timedelta(days=5),
    "15m": timedelta(days=7),
    "1h": timedelta(days=14),
    "4h": timedelta(days=30),
    "1d": timedelta(days=45),
    "1w": timedelta(days=60),
    "1M": timedelta(days=120),
}

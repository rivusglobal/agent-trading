"""yfinance US equity availability discovery."""

from __future__ import annotations

from datetime import timedelta
from typing import Final

from rivus.adapters.yfinance.adapter import YFinanceEquityBarFetchSource
from rivus.core.market_data.catalog.schema import AssetClass, AvailabilityStatus
from rivus.core.market_data.discovery_base import FrequencyPlan, InstrumentSpec, ProviderPlan
from rivus.core.market_data.discovery_constants import CredentialsStatus

PROVIDER: Final = "yfinance_equity"

_HINT_START = "2000-01-01"

_FREQUENCY_PLANS: tuple[FrequencyPlan, ...] = (
    FrequencyPlan(
        frequency="1m",
        static_status=AvailabilityStatus.RECENT_ONLY,
        probe_status=AvailabilityStatus.RECENT_ONLY,
        notes="yfinance 1m history is limited to a ~30-day recent window.",
        depth=timedelta(days=29),
    ),
    FrequencyPlan(
        frequency="5m",
        static_status=AvailabilityStatus.RECENT_ONLY,
        probe_status=AvailabilityStatus.RECENT_ONLY,
        notes="yfinance 5m history is limited to a ~60-day recent window.",
        depth=timedelta(days=59),
    ),
    FrequencyPlan(
        frequency="15m",
        static_status=AvailabilityStatus.RECENT_ONLY,
        probe_status=AvailabilityStatus.RECENT_ONLY,
        notes="yfinance 15m history is limited to a ~60-day recent window.",
        depth=timedelta(days=59),
    ),
    FrequencyPlan(
        frequency="1h",
        static_status=AvailabilityStatus.RECENT_ONLY,
        probe_status=AvailabilityStatus.RECENT_ONLY,
        notes="yfinance hourly history is limited to a ~2-year recent window.",
        depth=timedelta(days=729),
    ),
    FrequencyPlan(
        frequency="4h",
        static_status=AvailabilityStatus.UNAVAILABLE,
        probe_status=AvailabilityStatus.UNAVAILABLE,
        notes="yfinance has no native 4h interval.",
    ),
    FrequencyPlan(
        frequency="1d",
        static_status=AvailabilityStatus.FETCHABLE,
        probe_status=AvailabilityStatus.FETCHABLE,
        notes="Full multi-decade daily history; no credentials required.",
    ),
)


def build_plan(symbols: tuple[str, ...], enable_api: bool) -> ProviderPlan:
    """Build the yfinance provider plan for the given US equity symbols."""
    source = None
    if enable_api:
        source = YFinanceEquityBarFetchSource()
    instruments = tuple(
        InstrumentSpec(
            instrument_id=f"{PROVIDER}:{symbol}",
            symbol=symbol,
            asset_class=AssetClass.US_EQUITY,
            hint_start=_HINT_START,
        )
        for symbol in symbols
    )
    return ProviderPlan(
        provider=PROVIDER,
        asset_class=AssetClass.US_EQUITY,
        credentials_status=CredentialsStatus.NOT_REQUIRED,
        credential_env_vars=(),
        instruments=instruments,
        frequency_plans=_FREQUENCY_PLANS,
        source=source,
        notes="Free daily history; intraday windows are recent-only.",
    )

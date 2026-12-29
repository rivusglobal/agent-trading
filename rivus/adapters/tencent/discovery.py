"""China A-share (Tencent) availability discovery."""

from __future__ import annotations

from typing import Final

from rivus.adapters.tencent.bars import AShareBarFetchSource
from rivus.core.market_data.catalog.schema import AssetClass, AvailabilityStatus
from rivus.core.market_data.catalog.seed_data import AShareSeedEntry, load_a_share_seed
from rivus.core.market_data.clients.symbology import ASHARE_VENUE
from rivus.core.market_data.discovery_base import FrequencyPlan, InstrumentSpec, ProviderPlan
from rivus.core.market_data.discovery_constants import CredentialsStatus

PROVIDER: Final = "tencent_ashare"

_FALLBACK_HINT_START = "1990-12-19"  # Shanghai Stock Exchange's first trading day

_FREQUENCY_PLANS: tuple[FrequencyPlan, ...] = tuple(
    FrequencyPlan(
        frequency=frequency,
        static_status=AvailabilityStatus.FETCHABLE,
        probe_status=AvailabilityStatus.FETCHABLE,
        notes="Tencent qfq history; no credentials required.",
    )
    for frequency in ("1d", "1w", "1M")
)


def _instrument(entry: AShareSeedEntry) -> InstrumentSpec:
    return InstrumentSpec(
        instrument_id=f"{ASHARE_VENUE}:{entry.fetch_symbol}",
        symbol=entry.symbol,
        asset_class=AssetClass.A_SHARE,
        hint_start=entry.listing_date or _FALLBACK_HINT_START,
    )


def build_plan(enable_api: bool) -> ProviderPlan:
    """Build the Tencent A-share plan over the checked-in A-share seed universe."""
    source = None
    if enable_api:
        source = AShareBarFetchSource()
    return ProviderPlan(
        provider=PROVIDER,
        asset_class=AssetClass.A_SHARE,
        credentials_status=CredentialsStatus.NOT_REQUIRED,
        credential_env_vars=(),
        instruments=tuple(_instrument(entry) for entry in load_a_share_seed()),
        frequency_plans=_FREQUENCY_PLANS,
        source=source,
        notes="Tencent qfq daily/weekly/monthly history for the A-share seed universe.",
    )

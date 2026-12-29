"""``SOURCE`` manifest of the ``walletexplorer_netflow`` ingestion job and its field definitions."""

from __future__ import annotations

from rivus.adapters.walletexplorer.constant import CLIENT_WALLETEXPLORER
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.constant import (
    UNBOUNDED_CARRY,
    WALLETEXPLORER_CLUSTER_NETFLOW_BTC,
)
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily
from rivus.core.market_data.fields.types import AlignmentPolicy

_FIELD_DESCRIPTION = (
    "Per-1h-bar combined net BTC inflow (sum(received) - sum(sent)) to the "
    "UNION of two live-verified WalletExplorer.com clusters (Kraken.com, "
    "Poloniex.com) -- inter-cluster transfers cancel to zero in the combined "
    "sum; NOT market-wide exchange netflow. Sourced from WalletExplorer's "
    "unofficial, undocumented wallet-clustering API, which carries no SLA "
    "and no guarantee of continued availability or response-shape stability."
)


def walletexplorer_cluster_netflow_btc_field_definition() -> FieldDefinition:
    """Return the ``walletexplorer_cluster_netflow_btc`` :class:`FieldDefinition`."""
    return FieldDefinition(
        name=WALLETEXPLORER_CLUSTER_NETFLOW_BTC,
        cadence=FieldCadence.BAR,
        alignment_policy=AlignmentPolicy.LAST_IN_GRID,
        carry=UNBOUNDED_CARRY,
        description=_FIELD_DESCRIPTION,
    )


SOURCE = IngestionSource(
    client=CLIENT_WALLETEXPLORER,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.MANUAL_ONLY,
    family=IngestionFamily.MARKET_DERIVED,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.CRYPTO_PERP}), listed_only=True),
    field_definitions=(walletexplorer_cluster_netflow_btc_field_definition(),),
    credentials=(),
    shared_client=None,
    seed_lookback_days=None,
    daily_max_window_days=0,
    cli_name="walletexplorer-cluster-netflow",
    description=(
        "WalletExplorer.com wallet-clustering backfill of "
        "walletexplorer_cluster_netflow_btc, combined across the union of two "
        "live-verified clusters (Kraken.com, Poloniex.com) and written under canonical "
        "instrument_id='BTC' -- inter-cluster transfers cancel to zero; NOT market-wide "
        "exchange netflow. Unofficial, undocumented API with no SLA; a new, fourth "
        "MANUAL_ONLY reason (no per-source cron isolation exists to contain a "
        "WalletExplorer breakage), operator-run backfill only, never scheduled."
    ),
)

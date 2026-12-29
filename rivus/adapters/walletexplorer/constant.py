"""WalletExplorer ingestion constants."""

from __future__ import annotations

# WalletExplorer's public wallet-clustering API serves the
# walletexplorer_cluster_netflow_btc field -- NARROW SCOPE ONLY: combined net
# inflow across the union of two live-verified exchange
# clusters, written under canonical instrument_id "BTC"; not market-wide
# exchange netflow. See walletexplorer_netflow_job.py's module docstring for
# the full probe table and why every other major exchange label was excluded.
CLIENT_WALLETEXPLORER = "walletexplorer"

WALLETEXPLORER_FETCH_FIELD_ID = (
    "sum(received.amount) - sum(sent.outputs[].amount), grouped by 1H bucket, "
    "over allowlisted clusters only"
)

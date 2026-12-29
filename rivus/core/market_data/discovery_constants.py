"""Constants for the instrument availability discovery pipeline."""

from __future__ import annotations

from enum import StrEnum


class CredentialsStatus(StrEnum):
    """Whether a provider's credentials are configured in this environment."""

    NOT_REQUIRED = "not_required"
    CONFIGURED = "configured"
    MISSING = "missing"


# Frequencies probed by default. These are the frequencies the
# HistoricalDataFetcher cache tier understands (see
# rivus.core.market_data.freq_tolerance.FREQ_TOLERANCES).
DEFAULT_FREQUENCIES: tuple[str, ...] = ("1m", "5m", "15m", "1h", "1d")

# All frequencies Rivus caches support (superset offered via --frequencies).
SUPPORTED_FREQUENCIES: tuple[str, ...] = ("1m", "5m", "15m", "1h", "4h", "1d", "1w", "1M")

# Availability Snapshot schema — ordered column list. This is the contract
# consumed by the database ingestion step; keep in sync with
# rivus/application/market_data/discovery/snapshot.py dataclass fields.
SNAPSHOT_COLUMNS: tuple[str, ...] = (
    "instrument_id",
    "symbol",
    "source",
    "asset_class",
    "frequency",
    "earliest_bar_timestamp",
    "latest_bar_timestamp",
    "availability_status",
    "last_checked_timestamp",
    "bar_count",
    "notes",
)

PROVIDER_COLUMNS: tuple[str, ...] = (
    "provider",
    "asset_class",
    "supported_frequencies",
    "credentials_status",
    "credential_env_vars",
    "instrument_count",
    "notes",
)

# Output file names inside the discovery output directory.
SNAPSHOT_PARQUET = "availability_snapshot.parquet"
SNAPSHOT_JSON = "availability_snapshot.json"
PROVIDERS_PARQUET = "providers.parquet"
PROVIDERS_JSON = "providers.json"
CHECKPOINT_JSONL = "availability_checkpoint.jsonl"
# A provider that fails this many probes in a row is refusing requests; the run stops, not hammers.
MAX_CONSECUTIVE_PROBE_FAILURES = 3
SUMMARY_LOG = "discovery_summary.log"

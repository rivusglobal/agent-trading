"""Standalone local process bootstrap for `agent-trading`.

Wires source-available library ports to local, zero-network adapters (venue descriptors,
catalog symbol rules, process env reader, OS file I/O, HTTP error classifiers,
and local recording/state adapters) without requiring any hosted runtime or
database connection. Bar fetching, live venues, user storage and vendor
credentials are not wired.
"""

from __future__ import annotations

import functools
import os
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import requests

from rivus.adapters.alpaca.descriptor import (
    ALPACA_LIVE_DESCRIPTOR,
    ALPACA_LIVE_VENUE_ID,
    ALPACA_PAPER_DESCRIPTOR,
    ALPACA_PAPER_VENUE_ID,
)
from rivus.adapters.alpaca.us_equity_sources import (
    ALPACA_DATA_CLIENT,
    DATABENTO_DATA_CLIENT,
    US_EQUITY_BAR_SOURCES,
)
from rivus.adapters.binance.descriptor import BINANCE_DESCRIPTOR, BINANCE_VENUE_ID
from rivus.adapters.bybit.descriptor import BYBIT_DESCRIPTOR, BYBIT_VENUE_ID
from rivus.adapters.coinbase.descriptor import COINBASE_DESCRIPTOR, COINBASE_VENUE_ID
from rivus.adapters.espn.descriptor import ESPN_DESCRIPTOR
from rivus.adapters.gate.catalog_seed import (
    gate_canonical_symbol_from_tail,
    load_gate_venue_seed_entries,
)
from rivus.adapters.gate.constant import GATE_DATA_CLIENT, GATE_PERP_PREFIX
from rivus.adapters.gate.descriptor import GATE_DESCRIPTOR, GATE_VENUE_ID
from rivus.adapters.hyperliquid.catalog_seed import (
    hyperliquid_canonical_symbol_from_tail,
    load_hyperliquid_crypto_perp_venue_seed_entries,
    load_hyperliquid_venue_seed_entries,
)
from rivus.adapters.hyperliquid.constant import (
    HYPERLIQUID_DATA_CLIENT,
    HYPERLIQUID_PERP_PREFIX,
)
from rivus.adapters.hyperliquid.descriptor import HYPERLIQUID_DESCRIPTOR, HYPERLIQUID_VENUE_ID
from rivus.adapters.kalshi.descriptor import KALSHI_DESCRIPTOR, KALSHI_VENUE_ID
from rivus.adapters.lighter.catalog_seed import (
    lighter_canonical_symbol_from_tail,
    load_lighter_venue_seed_entries,
)
from rivus.adapters.lighter.constant import LIGHTER_DATA_CLIENT, LIGHTER_PERP_PREFIX
from rivus.adapters.lighter.descriptor import LIGHTER_DESCRIPTOR, LIGHTER_VENUE_ID
from rivus.adapters.local.daemon_thread_runner import spawn_named_daemon_thread
from rivus.adapters.local.ingestion_sources import LOCAL_INGESTION_SOURCES
from rivus.adapters.local.loss_guard_sync_client import open_loss_guard_sync_fd
from rivus.adapters.local.paper_venue_schedule_fees import build_paper_venue_schedule_fees
from rivus.adapters.local.process.bounded_user_ml_subprocess import BOUNDED_CHILD_RUNNER
from rivus.adapters.local.process.engine_egress_urls import ENGINE_EGRESS_URL_SOURCE
from rivus.adapters.local.state_manager import StateManager
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.local.storage.local_file_backend_adapter import LocalFileBackend
from rivus.adapters.local.storage.local_recording_io import LOCAL_RECORDING_IO
from rivus.adapters.local.storage.os_local_file_io import OS_LOCAL_FILE_IO
from rivus.adapters.local.storage.staged_cache_backend import StagedCacheBackend
from rivus.adapters.local.wall_clock import monotonic_seconds, wall_sleep
from rivus.adapters.local.warmup_cause_readers import WARMUP_CAUSE_READERS
from rivus.adapters.okx.catalog_seed import (
    OKX_SPOT_PREFIX,
    load_okx_catalog_seed,
    okx_catalog_symbol,
    okx_spot_canonical_symbol_from_tail,
)
from rivus.adapters.okx.constant import OKX_DATA_CLIENT
from rivus.adapters.okx.descriptor import OKX_DESCRIPTOR, OKX_VENUE_ID
from rivus.adapters.okx.instrument_map import WEBHOOK_NATIVE_IDS
from rivus.adapters.okx.volume_units import okx_base_unit_volumes
from rivus.adapters.polymarket.descriptor import POLYMARKET_DESCRIPTOR, POLYMARKET_VENUE_ID
from rivus.adapters.polymarket_us.descriptor import (
    POLYMARKET_US_DESCRIPTOR,
    POLYMARKET_US_VENUE_ID,
)
from rivus.adapters.robinhood.descriptor import ROBINHOOD_DESCRIPTOR, ROBINHOOD_VENUE_ID
from rivus.core.contracts.venue.descriptor import VenueDescriptorRegistry, set_venue_descriptors
from rivus.core.infra.hooks.webhook_native_id_hook import set_webhook_native_ids
from rivus.core.infra.log.third_party import quiet_third_party_loggers
from rivus.core.infra.process.deployed_env import set_rivus_env_reader
from rivus.core.infra.process.env_hook import set_process_env_reader
from rivus.core.infra.process.spawn_hook import set_thread_spawner
from rivus.core.infra.process.state import register_process_cache
from rivus.core.infra.storage.backend_factory import StorageBackendFactory
from rivus.core.infra.storage.backend_hook import set_storage_backend_factory
from rivus.core.infra.storage.backtest_result_store import BacktestResultStore
from rivus.core.market_data.backend_hook import set_coordination_backend_factory
from rivus.core.market_data.backtest_exchange import PREFIX_ROUTED_EXCHANGE
from rivus.core.market_data.bars.ensure.vendor_text import set_http_status_reader
from rivus.core.market_data.bars.sources.us_equity_bar_source import set_us_equity_bar_sources
from rivus.core.market_data.bars.volume_units import set_bar_volume_converter
from rivus.core.market_data.catalog.canonical import (
    POLYGON_DATA_CLIENT,
    TENCENT_DATA_CLIENT,
    TIINGO_DATA_CLIENT,
    YFINANCE_DATA_CLIENT,
    CatalogSymbolRule,
    set_catalog_symbol_rule,
    set_data_clients,
)
from rivus.core.market_data.catalog.seed_data import set_crypto_catalog_seed
from rivus.core.market_data.fields.ingestion.source_registry import set_ingestion_sources
from rivus.core.market_data.hooks.cloud_probe_hook import (
    set_artifact_store_probe,
    set_gcp_cloud_probe,
    set_maybe_azure_probe,
)
from rivus.core.market_data.hooks.egress_urls_hook import set_engine_egress_url_source
from rivus.core.market_data.hooks.http_transport_errors_hook import set_http_transport_errors
from rivus.core.market_data.hooks.warmup_cause_hook import set_warmup_cause_readers
from rivus.core.market_data.local_file_io import set_local_file_io
from rivus.core.research.ml.bounded_user_ml_exec import set_bounded_child_runner
from rivus.core.trading.engine.orders.loss_guard_fence import set_loss_guard_sync_opener
from rivus.core.trading.live.io import LiveIo, set_live_io
from rivus.core.trading.realtime.paper_venue_fees_hook import set_paper_venue_fees_builder
from rivus.core.trading.recording.io import set_recording_io


def _requests_http_status(exc: BaseException) -> int | None:
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return exc.response.status_code
    return None


@functools.cache
def compose_local() -> None:
    """Install local package runtime hooks once (opens no sockets or databases)."""
    quiet_third_party_loggers()

    set_process_env_reader(os.environ.get)
    set_rivus_env_reader(lambda: os.environ.get("RIVUS_ENV", "local"))
    set_local_file_io(OS_LOCAL_FILE_IO)
    set_recording_io(LOCAL_RECORDING_IO)

    def _default_local_root() -> Path:
        return Path(os.environ.get("RIVUS_DATA_ROOT", str(Path.home() / ".agent-trading")))

    def _artifact_backend() -> LocalStorageBackend:
        return LocalStorageBackend(_default_local_root())

    def _result_store(_user_id: str) -> BacktestResultStore:
        return BacktestResultStore(LocalFileBackend(_default_local_root() / "results"))

    set_storage_backend_factory(
        StorageBackendFactory(
            artifact_backend=_artifact_backend,
            backtest_result_store=_result_store,
            result_stats_writer=_result_store,
            local_backend=LocalStorageBackend,
            staged_cache_backend=StagedCacheBackend,
        )
    )
    set_bounded_child_runner(BOUNDED_CHILD_RUNNER)
    set_thread_spawner(spawn_named_daemon_thread)
    set_engine_egress_url_source(ENGINE_EGRESS_URL_SOURCE)
    set_live_io(
        LiveIo(sleeper=wall_sleep, monotonic=monotonic_seconds, open_state_store=StateManager)
    )
    set_loss_guard_sync_opener(open_loss_guard_sync_fd)
    set_http_transport_errors((requests.exceptions.RequestException,))
    set_http_status_reader(_requests_http_status)
    set_bar_volume_converter(okx_base_unit_volumes)
    set_webhook_native_ids(WEBHOOK_NATIVE_IDS)
    set_coordination_backend_factory(lambda _pk: None)
    set_artifact_store_probe(lambda: False)
    set_gcp_cloud_probe(lambda: False)
    set_maybe_azure_probe(lambda: False)

    set_venue_descriptors(
        VenueDescriptorRegistry(
            (
                ROBINHOOD_DESCRIPTOR,
                OKX_DESCRIPTOR,
                BINANCE_DESCRIPTOR,
                COINBASE_DESCRIPTOR,
                BYBIT_DESCRIPTOR,
                POLYMARKET_DESCRIPTOR,
                POLYMARKET_US_DESCRIPTOR,
                KALSHI_DESCRIPTOR,
                ESPN_DESCRIPTOR,
                HYPERLIQUID_DESCRIPTOR,
                GATE_DESCRIPTOR,
                LIGHTER_DESCRIPTOR,
                ALPACA_PAPER_DESCRIPTOR,
                ALPACA_LIVE_DESCRIPTOR,
            ),
            (
                COINBASE_VENUE_ID,
                OKX_VENUE_ID,
                BINANCE_VENUE_ID,
                BYBIT_VENUE_ID,
                POLYMARKET_VENUE_ID,
                PREFIX_ROUTED_EXCHANGE,
                ROBINHOOD_VENUE_ID,
                KALSHI_VENUE_ID,
                HYPERLIQUID_VENUE_ID,
                GATE_VENUE_ID,
                LIGHTER_VENUE_ID,
                POLYMARKET_US_VENUE_ID,
                ALPACA_PAPER_VENUE_ID,
                ALPACA_LIVE_VENUE_ID,
            ),
        )
    )
    set_us_equity_bar_sources(US_EQUITY_BAR_SOURCES)
    set_ingestion_sources(LOCAL_INGESTION_SOURCES)
    set_data_clients(
        frozenset(
            {
                YFINANCE_DATA_CLIENT,
                ALPACA_DATA_CLIENT,
                OKX_DATA_CLIENT,
                DATABENTO_DATA_CLIENT,
                POLYGON_DATA_CLIENT,
                TIINGO_DATA_CLIENT,
                TENCENT_DATA_CLIENT,
                HYPERLIQUID_DATA_CLIENT,
                GATE_DATA_CLIENT,
                LIGHTER_DATA_CLIENT,
            }
        )
    )
    set_catalog_symbol_rule(
        CatalogSymbolRule(
            prefixes=frozenset({"okx", "okx_perp", "binance_spot"}),
            alias=okx_catalog_symbol,
            resolvers_by_prefix=MappingProxyType(
                {
                    OKX_SPOT_PREFIX: okx_spot_canonical_symbol_from_tail,
                    HYPERLIQUID_PERP_PREFIX: hyperliquid_canonical_symbol_from_tail,
                    GATE_PERP_PREFIX: gate_canonical_symbol_from_tail,
                    LIGHTER_PERP_PREFIX: lighter_canonical_symbol_from_tail,
                }
            ),
        )
    )
    set_crypto_catalog_seed(
        replace(
            load_okx_catalog_seed(),
            venue_tokenized_equities=(
                *load_hyperliquid_venue_seed_entries(),
                *load_gate_venue_seed_entries(),
                *load_lighter_venue_seed_entries(),
            ),
            venue_crypto_perps=(*load_hyperliquid_crypto_perp_venue_seed_entries(),),
        )
    )
    set_paper_venue_fees_builder(build_paper_venue_schedule_fees)
    set_warmup_cause_readers(WARMUP_CAUSE_READERS)


register_process_cache("rivus.adapters.local.bootstrap.compose_local", compose_local.cache_clear)

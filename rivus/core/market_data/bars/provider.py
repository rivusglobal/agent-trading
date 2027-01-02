"""BarProvider protocol and HistoricalBarProvider concrete implementation.

``MarketContext.get_bars(instrument_id, lookback, frequency="1m")`` satisfies
the BarProvider protocol structurally (Python structural subtyping does not
require inheritance or explicit registration).

``HistoricalBarProvider`` loads bars from feather shards under
``RIVUS_BAR_CACHE_ROOT`` when set, otherwise ``RIVUS_DATA_ROOT/bar/`` — the
standard layout used by the DataManager and AlphaIcRunner in Batch compute
jobs.
"""

from __future__ import annotations

import logging
import time as time
from collections.abc import Iterable, Mapping
from contextlib import AbstractContextManager
from datetime import date, datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Callable, List, Literal, Optional, Sequence

import pyarrow as pa

from rivus.core.infra.failures.capture import log_emitter, log_failure, log_failure_value
from rivus.core.infra.failures.closed import attempt, capture_failure
from rivus.core.infra.failures.lens import FailureLens, no_emit
from rivus.core.infra.failures.types import FailureRecord
from rivus.core.infra.process.env_hook import read_process_env
from rivus.core.infra.storage import backend_hook
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data import paths as market_paths
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bars import bar_resync as _bar_resync
from rivus.core.market_data.bars import cold_store_sync as _cold_store_sync
from rivus.core.market_data.bars import provider_errors as _provider_errors
from rivus.core.market_data.bars import window_ensure as _window_ensure
from rivus.core.market_data.bars.ashare_volume_rebase import (
    RequestBudgetExhaustedError as RequestBudgetExhaustedError,
)
from rivus.core.market_data.bars.bar_builder import Bar, float_or_nan
from rivus.core.market_data.bars.cold_store_sync import (
    DEFAULT_SUMMARY_SEED_MAX_WORKERS,
)
from rivus.core.market_data.bars.cold_store_sync import (
    summary_is_consistent as summary_is_consistent,
)
from rivus.core.market_data.bars.compact_shard import (
    CompactReconcileReport,
    MonthlyShardRef,
    shard_ends_before,
)
from rivus.core.market_data.bars.compact_shard import (
    parse_monthly_shard_month as parse_monthly_shard_month,
)
from rivus.core.market_data.bars.coverage_holes import Hole, HoleKind
from rivus.core.market_data.bars.coverage_manifest import record_coverage as record_coverage
from rivus.core.market_data.bars.ensure.constant import HEAD_PROVEN_EMPTY_TTL
from rivus.core.market_data.bars.ensure.outcome import OutcomeStatus
from rivus.core.market_data.bars.ensure.vendor_text import redact_vendor_text, transport_label
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.bars.fetch_source_factory import BarFetchSourceNotImplementedError
from rivus.core.market_data.bars.fetcher_hook import (
    require_bar_fetcher_factory as require_bar_fetcher_factory,
)
from rivus.core.market_data.bars.freshness import recordable_coverage_end
from rivus.core.market_data.bars.provider_errors import (
    _ASHARE_SHARD_KEY as _ASHARE_SHARD_KEY,
)
from rivus.core.market_data.bars.provider_errors import (
    _ASHARE_TRADING_DAYS_PER_YEAR as _ASHARE_TRADING_DAYS_PER_YEAR,
)
from rivus.core.market_data.bars.provider_errors import (
    _BAR_CONSOLIDATED_PREFIX as _BAR_CONSOLIDATED_PREFIX,
)
from rivus.core.market_data.bars.provider_errors import (
    _BAR_CONVENTION_GATE_ENV as _BAR_CONVENTION_GATE_ENV,
)
from rivus.core.market_data.bars.provider_errors import (
    _COOLDOWN_KINDS as _COOLDOWN_KINDS,
)
from rivus.core.market_data.bars.provider_errors import (
    _DEFAULT_LIVE_BACKFILL_DAYS as _DEFAULT_LIVE_BACKFILL_DAYS,
)
from rivus.core.market_data.bars.provider_errors import (
    _GCP_PREFLIGHT_DATA_BUCKET_ENV as _GCP_PREFLIGHT_DATA_BUCKET_ENV,
)
from rivus.core.market_data.bars.provider_errors import (
    _HOLE_LABELS as _HOLE_LABELS,
)
from rivus.core.market_data.bars.provider_errors import (
    _LEGACY_DAILY_STAMP_CLASSES as _LEGACY_DAILY_STAMP_CLASSES,
)
from rivus.core.market_data.bars.provider_errors import (
    _LOCAL_SHARD_READ_ERRORS as _LOCAL_SHARD_READ_ERRORS,
)
from rivus.core.market_data.bars.provider_errors import (
    _LOG_DETAIL_MAX_CHARS as _LOG_DETAIL_MAX_CHARS,
)
from rivus.core.market_data.bars.provider_errors import (
    _NULL_PRESERVING_BAR_COLUMNS as _NULL_PRESERVING_BAR_COLUMNS,
)
from rivus.core.market_data.bars.provider_errors import (
    _PREWARM_PARALLEL_INSTRUMENTS as _PREWARM_PARALLEL_INSTRUMENTS,
)
from rivus.core.market_data.bars.provider_errors import (
    _PREWARM_PARALLEL_SHARDS as _PREWARM_PARALLEL_SHARDS,
)
from rivus.core.market_data.bars.provider_errors import (
    _RIVUS_DATA_ROOT_ENV as _RIVUS_DATA_ROOT_ENV,
)
from rivus.core.market_data.bars.provider_errors import (
    _UNWRITTEN_STATUSES as _UNWRITTEN_STATUSES,
)
from rivus.core.market_data.bars.provider_errors import (
    _US_EQUITY_INTRADAY_BACKFILL_DAYS_BY_SOURCE as _US_EQUITY_INTRADAY_BACKFILL_DAYS_BY_SOURCE,
)
from rivus.core.market_data.bars.provider_errors import (
    _VENDOR_SYMBOL_REJECTED_ERROR_FRAGMENTS as _VENDOR_SYMBOL_REJECTED_ERROR_FRAGMENTS,
)
from rivus.core.market_data.bars.provider_errors import (
    _WRAPPING_KINDS as _WRAPPING_KINDS,
)
from rivus.core.market_data.bars.provider_errors import (
    ASHARE_INSTRUMENT_ID_PREFIX as ASHARE_INSTRUMENT_ID_PREFIX,
)
from rivus.core.market_data.bars.provider_errors import (
    BAR_COLD_STORE_STALE_SHARD_REFRESHED_EVENT as BAR_COLD_STORE_STALE_SHARD_REFRESHED_EVENT,
)
from rivus.core.market_data.bars.provider_errors import (
    BAR_PREWARM_PEER_RESOLVED_RECOPY_EMPTY_EVENT as BAR_PREWARM_PEER_RESOLVED_RECOPY_EMPTY_EVENT,
)
from rivus.core.market_data.bars.provider_errors import (
    BAR_WRITEBACK_STAMP_CLASS_REFUSED_EVENT as BAR_WRITEBACK_STAMP_CLASS_REFUSED_EVENT,
)
from rivus.core.market_data.bars.provider_errors import (
    AShareResyncOptions as AShareResyncOptions,
)
from rivus.core.market_data.bars.provider_errors import (
    BarProvider as BarProvider,
)
from rivus.core.market_data.bars.provider_errors import (
    InternalGapUnfetchableError as InternalGapUnfetchableError,
)
from rivus.core.market_data.bars.provider_errors import (
    LiveBackfillRetriesExhaustedError as LiveBackfillRetriesExhaustedError,
)
from rivus.core.market_data.bars.provider_errors import (
    LiveHoleFetchError as LiveHoleFetchError,
)
from rivus.core.market_data.bars.provider_errors import (
    NoBarsAvailableError as NoBarsAvailableError,
)
from rivus.core.market_data.bars.provider_errors import (
    RebasedHistoryIncompleteError as RebasedHistoryIncompleteError,
)
from rivus.core.market_data.bars.provider_errors import (
    StaleEpochShardError as StaleEpochShardError,
)
from rivus.core.market_data.bars.provider_errors import (
    TailHoleRefusedError as TailHoleRefusedError,
)
from rivus.core.market_data.bars.provider_errors import (
    VendorAccessDeniedError as VendorAccessDeniedError,
)
from rivus.core.market_data.bars.provider_errors import (
    VendorSymbolFormatRejectedError as VendorSymbolFormatRejectedError,
)
from rivus.core.market_data.bars.provider_errors import (
    _as_utc as _as_utc,
)
from rivus.core.market_data.bars.provider_errors import (
    _ashare_live_backfill_days as _ashare_live_backfill_days,
)
from rivus.core.market_data.bars.provider_errors import (
    _attach_prewarm_branch as _attach_prewarm_branch,
)
from rivus.core.market_data.bars.provider_errors import (
    _bar_convention_gate_enabled as _bar_convention_gate_enabled,
)
from rivus.core.market_data.bars.provider_errors import (
    _basis_resync_applies as _basis_resync_applies,
)
from rivus.core.market_data.bars.provider_errors import (
    _default_bar_root as _default_bar_root,
)
from rivus.core.market_data.bars.provider_errors import (
    _EnsureContext as _EnsureContext,
)
from rivus.core.market_data.bars.provider_errors import (
    _is_gcp_cloud_backend as _is_gcp_cloud_backend,
)
from rivus.core.market_data.bars.provider_errors import (
    _is_wire_format_symbol_rejection as _is_wire_format_symbol_rejection,
)
from rivus.core.market_data.bars.provider_errors import (
    _keeps_the_series as _keeps_the_series,
)
from rivus.core.market_data.bars.provider_errors import (
    _live_backfill_instrument_candidates as _live_backfill_instrument_candidates,
)
from rivus.core.market_data.bars.provider_errors import (
    _live_backfill_lookback_days as _live_backfill_lookback_days,
)
from rivus.core.market_data.bars.provider_errors import (
    _LiveBackfillFailureTally as _LiveBackfillFailureTally,
)
from rivus.core.market_data.bars.provider_errors import (
    _rate_limit_cooldown_backend as _rate_limit_cooldown_backend,
)
from rivus.core.market_data.bars.provider_errors import (
    _recorded_serving_vendor as _recorded_serving_vendor,
)
from rivus.core.market_data.bars.provider_errors import (
    _serving_vendor as _serving_vendor,
)
from rivus.core.market_data.bars.provider_errors import (
    _stored_failure_detail as _stored_failure_detail,
)
from rivus.core.market_data.bars.provider_errors import (
    _transient_backfill_errors as _transient_backfill_errors,
)
from rivus.core.market_data.bars.provider_errors import (
    _validate_request_date_map as _validate_request_date_map,
)
from rivus.core.market_data.bars.provider_errors import (
    bar_backfill_claim_key as bar_backfill_claim_key,
)
from rivus.core.market_data.bars.provider_errors import (
    is_ashare_daily_instrument as is_ashare_daily_instrument,
)
from rivus.core.market_data.bars.shard_codec import (
    _calendar_month_add as _calendar_month_add,
)
from rivus.core.market_data.bars.shard_codec import (
    _calendar_month_range as _calendar_month_range,
)
from rivus.core.market_data.bars.shard_codec import (
    _cold_store_write_month_key as _cold_store_write_month_key,
)
from rivus.core.market_data.bars.shard_codec import (
    _compact_uses_explicit_epoch as _compact_uses_explicit_epoch,
)
from rivus.core.market_data.bars.shard_codec import (
    _compacted_month_bytes as _compacted_month_bytes_impl,
)
from rivus.core.market_data.bars.shard_codec import (
    _consolidated_shard_filename as _consolidated_shard_filename,
)
from rivus.core.market_data.bars.shard_codec import (
    _covered_month_runs as _covered_month_runs,
)
from rivus.core.market_data.bars.shard_codec import (
    _dedup_shard_frame_to_feather_bytes as _dedup_shard_frame_to_feather_bytes,
)
from rivus.core.market_data.bars.shard_codec import (
    _ensure_seed_shard_stamps_clean as _ensure_seed_shard_stamps_clean,
)
from rivus.core.market_data.bars.shard_codec import (
    _equity_shard_paths as _equity_shard_paths_impl,
)
from rivus.core.market_data.bars.shard_codec import (
    _existing_local_shard_is_valid as _existing_local_shard_is_valid,
)
from rivus.core.market_data.bars.shard_codec import (
    _fail_hole as _fail_hole,
)
from rivus.core.market_data.bars.shard_codec import (
    _fail_zero_bar_hole as _fail_zero_bar_hole,
)
from rivus.core.market_data.bars.shard_codec import (
    _fetched_closes_by_date as _fetched_closes_by_date,
)
from rivus.core.market_data.bars.shard_codec import (
    _fetched_ohlc_by_date as _fetched_ohlc_by_date,
)
from rivus.core.market_data.bars.shard_codec import (
    _filter_listed_consolidated_shards as _filter_listed_consolidated_shards,
)
from rivus.core.market_data.bars.shard_codec import (
    _gate_local_shard_convention as _gate_local_shard_convention,
)
from rivus.core.market_data.bars.shard_codec import (
    _local_compacts as _local_compacts_impl,
)
from rivus.core.market_data.bars.shard_codec import (
    _log_cold_store_list_failed as _log_cold_store_list_failed,
)
from rivus.core.market_data.bars.shard_codec import (
    _log_local_shard_replaced as _log_local_shard_replaced,
)
from rivus.core.market_data.bars.shard_codec import (
    _month_bounds_of_feather as _month_bounds_of_feather,
)
from rivus.core.market_data.bars.shard_codec import (
    _ohlc_by_date_from_frame as _ohlc_by_date_from_frame,
)
from rivus.core.market_data.bars.shard_codec import (
    _prefer_explicit_epoch_keys as _prefer_explicit_epoch_keys,
)
from rivus.core.market_data.bars.shard_codec import (
    _raise_cooldown_active as _raise_cooldown_active,
)
from rivus.core.market_data.bars.shard_codec import (
    _read_valid_local_shard_table as _read_valid_local_shard_table,
)
from rivus.core.market_data.bars.shard_codec import (
    _refuse_foreign_vendor as _refuse_foreign_vendor,
)
from rivus.core.market_data.bars.shard_codec import (
    _refuse_foreign_vendor_bytes as _refuse_foreign_vendor_bytes,
)
from rivus.core.market_data.bars.shard_codec import (
    _refuse_mixed_vendor_shard as _refuse_mixed_vendor_shard,
)
from rivus.core.market_data.bars.shard_codec import (
    _require_contiguous_tail as _require_contiguous_tail,
)
from rivus.core.market_data.bars.shard_codec import (
    _shard_covered_end as _shard_covered_end,
)
from rivus.core.market_data.bars.shard_codec import (
    _shard_covered_months as _shard_covered_months,
)
from rivus.core.market_data.bars.shard_codec import (
    _shard_covered_start as _shard_covered_start,
)
from rivus.core.market_data.bars.shard_codec import (
    _shard_window as _shard_window,
)
from rivus.core.market_data.bars.shard_codec import (
    _staged_compacts as _staged_compacts_impl,
)
from rivus.core.market_data.bars.shard_codec import (
    _superseded_local_shard_incompatibility as _superseded_local_shard_incompatibility,
)
from rivus.core.market_data.bars.shard_codec import (
    _volume_by_date_from_frame as _volume_by_date_from_frame,
)
from rivus.core.market_data.bars.shard_codec import (
    decode_local_shard_tables,
)
from rivus.core.market_data.bars.shard_codec import (
    staged_bar_days as _staged_bar_days_impl,
)
from rivus.core.market_data.bars.shard_index import (
    _COLD_STORE_BACKEND_OVERRIDE as _COLD_STORE_BACKEND_OVERRIDE,
)
from rivus.core.market_data.bars.shard_index import (
    _COLD_STORE_LIST_TTL_SECS as _COLD_STORE_LIST_TTL_SECS,
)
from rivus.core.market_data.bars.shard_index import (
    _DIRECT_CONSOLIDATED_SCOPE_THRESHOLD as _DIRECT_CONSOLIDATED_SCOPE_THRESHOLD,
)
from rivus.core.market_data.bars.shard_index import (
    _MAX_CONSOLIDATED_LISTING_BUCKETS as _MAX_CONSOLIDATED_LISTING_BUCKETS,
)
from rivus.core.market_data.bars.shard_index import (
    _OBJECT_STORE_LISTING_WORKERS as _OBJECT_STORE_LISTING_WORKERS,
)
from rivus.core.market_data.bars.shard_index import (
    _SHARD_INDEX_PREFIX as _SHARD_INDEX_PREFIX,
)
from rivus.core.market_data.bars.shard_index import (
    _SUMMARY_BATCH_CHUNK_SIZE as _SUMMARY_BATCH_CHUNK_SIZE,
)
from rivus.core.market_data.bars.shard_index import (
    _SUMMARY_CAS_BACKOFF_SECONDS as _SUMMARY_CAS_BACKOFF_SECONDS,
)
from rivus.core.market_data.bars.shard_index import (
    _SUMMARY_CAS_MAX_ATTEMPTS as _SUMMARY_CAS_MAX_ATTEMPTS,
)
from rivus.core.market_data.bars.shard_index import (
    _SUMMARY_DIRTY_PREFIX as _SUMMARY_DIRTY_PREFIX,
)
from rivus.core.market_data.bars.shard_index import (
    ConsolidatedCoverageSummary as ConsolidatedCoverageSummary,
)
from rivus.core.market_data.bars.shard_index import (
    ConsolidatedSummaryManifest as ConsolidatedSummaryManifest,
)
from rivus.core.market_data.bars.shard_index import (
    ConsolidatedSummaryPatch as ConsolidatedSummaryPatch,
)
from rivus.core.market_data.bars.shard_index import (
    ShardReadIo,
)
from rivus.core.market_data.bars.shard_index import (
    _clear_series_cold_store_caches as _clear_series_cold_store_caches,
)
from rivus.core.market_data.bars.shard_index import (
    _cold_store_cache_key as _cold_store_cache_key,
)
from rivus.core.market_data.bars.shard_index import (
    _cold_store_entries_cached as _cold_store_entries_cached,
)
from rivus.core.market_data.bars.shard_index import (
    _cold_store_invalidation_log as _cold_store_invalidation_log,
)
from rivus.core.market_data.bars.shard_index import (
    _cold_store_list_active_flights as _cold_store_list_active_flights,
)
from rivus.core.market_data.bars.shard_index import (
    _cold_store_list_cache as _cold_store_list_cache,
)
from rivus.core.market_data.bars.shard_index import (
    _cold_store_list_cache_lock as _cold_store_list_cache_lock,
)
from rivus.core.market_data.bars.shard_index import (
    _cold_store_list_flights as _cold_store_list_flights,
)
from rivus.core.market_data.bars.shard_index import (
    _ColdStoreInvalidationLog as _ColdStoreInvalidationLog,
)
from rivus.core.market_data.bars.shard_index import (
    _compact_known_epochs as _compact_known_epochs_impl,
)
from rivus.core.market_data.bars.shard_index import (
    _compact_manifest as _compact_manifest_impl,
)
from rivus.core.market_data.bars.shard_index import (
    _compact_manifest_flights as _compact_manifest_flights,
)
from rivus.core.market_data.bars.shard_index import (
    _compact_manifest_index as _compact_manifest_index,
)
from rivus.core.market_data.bars.shard_index import (
    _compact_scope_entries as _compact_scope_entries,
)
from rivus.core.market_data.bars.shard_index import (
    _consolidated_listing_buckets as _consolidated_listing_buckets,
)
from rivus.core.market_data.bars.shard_index import (
    _decode_summary_payload as _decode_summary_payload,
)
from rivus.core.market_data.bars.shard_index import (
    _drop_matching_prefix_cache as _drop_matching_prefix_cache,
)
from rivus.core.market_data.bars.shard_index import (
    _encode_shard_index as _encode_shard_index,
)
from rivus.core.market_data.bars.shard_index import (
    _encode_summary_payload as _encode_summary_payload,
)
from rivus.core.market_data.bars.shard_index import (
    _failed_shard_copy_cache as _failed_shard_copy_cache,
)
from rivus.core.market_data.bars.shard_index import (
    _indexed_epochs as _indexed_epochs,
)
from rivus.core.market_data.bars.shard_index import (
    _invalidate_cold_store_list_cache as _invalidate_cold_store_list_cache,
)
from rivus.core.market_data.bars.shard_index import (
    _key_affected_by_series_write as _key_affected_by_series_write,
)
from rivus.core.market_data.bars.shard_index import (
    _listed_consolidated_shards as _listed_consolidated_shards,
)
from rivus.core.market_data.bars.shard_index import (
    _load_shard_index as _load_shard_index,
)
from rivus.core.market_data.bars.shard_index import (
    _MonthBounds as _MonthBounds,
)
from rivus.core.market_data.bars.shard_index import (
    _on_cold_shards_written as _on_cold_shards_written_impl,
)
from rivus.core.market_data.bars.shard_index import (
    _partition_bucket_entries as _partition_bucket_entries,
)
from rivus.core.market_data.bars.shard_index import (
    _prefix_affected_by_series_write as _prefix_affected_by_series_write,
)
from rivus.core.market_data.bars.shard_index import (
    _read_cold_store_shard_bytes as _read_cold_store_shard_bytes_impl,
)
from rivus.core.market_data.bars.shard_index import (
    _record_shard_copy_failure as _record_shard_copy_failure,
)
from rivus.core.market_data.bars.shard_index import (
    _scope_bucket_items as _scope_bucket_items,
)
from rivus.core.market_data.bars.shard_index import (
    _scope_invalidated_since as _scope_invalidated_since,
)
from rivus.core.market_data.bars.shard_index import (
    _shard_boundary_flights as _shard_boundary_flights,
)
from rivus.core.market_data.bars.shard_index import (
    _shard_boundary_index as _shard_boundary_index,
)
from rivus.core.market_data.bars.shard_index import (
    _shard_copy_recently_failed as _shard_copy_recently_failed,
)
from rivus.core.market_data.bars.shard_index import (
    _shard_epoch as _shard_epoch_impl,
)
from rivus.core.market_data.bars.shard_index import (
    _shard_epoch_flights as _shard_epoch_flights,
)
from rivus.core.market_data.bars.shard_index import (
    _shard_epoch_index as _shard_epoch_index,
)
from rivus.core.market_data.bars.shard_index import (
    _shard_index as _shard_index_impl,
)
from rivus.core.market_data.bars.shard_index import (
    _shard_month_bounds as _shard_month_bounds_impl,
)
from rivus.core.market_data.bars.shard_index import (
    _shard_overall_bounds as _shard_overall_bounds_impl,
)
from rivus.core.market_data.bars.shard_index import (
    _shard_records as _shard_records,
)
from rivus.core.market_data.bars.shard_index import (
    _shard_summary_cache as _shard_summary_cache,
)
from rivus.core.market_data.bars.shard_index import (
    _ShardRecords as _ShardRecords,
)
from rivus.core.market_data.bars.shard_index import (
    _sleep_summary_cas_conflict as _sleep_summary_cas_conflict,
)
from rivus.core.market_data.bars.shard_index import (
    _split_one_bucket as _split_one_bucket,
)
from rivus.core.market_data.bars.shard_index import (
    _stored_shard_records as _stored_shard_records,
)
from rivus.core.market_data.bars.shard_index import (
    _summary_index_key as _summary_index_key,
)
from rivus.core.market_data.bars.shard_index import (
    _summary_version_token as _summary_version_token,
)
from rivus.core.market_data.bars.shard_index import (
    batch_consolidated_summary_updates as _batch_consolidated_summary_updates_impl,
)
from rivus.core.market_data.bars.shard_index import (
    clear_dirty_consolidated_markers as clear_dirty_consolidated_markers,
)
from rivus.core.market_data.bars.shard_index import (
    clear_dirty_overflow_if_empty as clear_dirty_overflow_if_empty,
)
from rivus.core.market_data.bars.shard_index import (
    consolidated_scope_entries as consolidated_scope_entries,
)
from rivus.core.market_data.bars.shard_index import (
    consolidated_scopes_entries as consolidated_scopes_entries,
)
from rivus.core.market_data.bars.shard_index import (
    dirty_overflow_key as dirty_overflow_key,
)
from rivus.core.market_data.bars.shard_index import (
    dirty_summary_prefix as dirty_summary_prefix,
)
from rivus.core.market_data.bars.shard_index import (
    list_dirty_consolidated_scopes as list_dirty_consolidated_scopes,
)
from rivus.core.market_data.bars.shard_index import (
    mark_consolidated_scope_dirty as mark_consolidated_scope_dirty,
)
from rivus.core.market_data.bars.shard_index import (
    mark_consolidated_summary_dirty as mark_consolidated_summary_dirty,
)
from rivus.core.market_data.bars.shard_index import (
    object_store_bulk_workers as object_store_bulk_workers,
)
from rivus.core.market_data.bars.shard_index import (
    override_cold_store_backend as override_cold_store_backend,
)
from rivus.core.market_data.bars.shard_index import (
    read_consolidated_summary as read_consolidated_summary,
)
from rivus.core.market_data.bars.shard_index import (
    read_consolidated_summary_manifest as read_consolidated_summary_manifest,
)
from rivus.core.market_data.bars.shard_index import (
    read_dirty_overflow_state as read_dirty_overflow_state,
)
from rivus.core.market_data.bars.shard_index import (
    shard_listing_digest as shard_listing_digest,
)
from rivus.core.market_data.bars.shard_index import (
    stored_shard_index as stored_shard_index,
)
from rivus.core.market_data.bars.shard_index import (
    write_consolidated_summary as _write_consolidated_summary_impl,
)
from rivus.core.market_data.bars.shard_index import (
    write_consolidated_summary_manifest as _write_consolidated_summary_manifest_impl,
)
from rivus.core.market_data.bars.timestamp_convention import (
    BarShardStampClassError,
    BarTimestampConventionError,
    StampSide,
    classify_daily_stamps,
    classify_stamps,
    ensure_data_convention,
    ensure_stamps_clean,
    find_misaligned_bar,
    read_schema_series_epoch,
    read_series_epoch,
)
from rivus.core.market_data.catalog.universe_asof import (
    clamp_window_to_delisting as clamp_window_to_delisting,
)
from rivus.core.market_data.client import Bar as MarketDataBar
from rivus.core.market_data.clients.constant import SESSION_DATED_FREQUENCIES
from rivus.core.market_data.coverage_ledger import (
    CoverageInterval,
    CoverageKind,
    SeriesConvention,
)
from rivus.core.market_data.coverage_ledger_hook import (
    current_series_epoch as current_series_epoch,
)
from rivus.core.market_data.coverage_ledger_hook import (
    require_coverage_ledger as require_coverage_ledger,
)
from rivus.core.market_data.equity_adjustment_resync import AdjustmentBasisChange
from rivus.core.market_data.exception_label import exception_type_name
from rivus.core.market_data.fetch.coalescer import fetch_claim as fetch_claim
from rivus.core.market_data.fetch.errors import (
    TransientVenueError as TransientVenueError,
)
from rivus.core.market_data.fetch.errors import (
    is_access_denied_fault,
    is_rate_limit_fault,
    is_unknown_symbol_fault,
)
from rivus.core.market_data.hooks.live_fetch_hook import (
    BAR_NO_BACKFILL_ENV as BAR_NO_BACKFILL_ENV,
)
from rivus.core.market_data.hooks.live_fetch_hook import (
    live_fetch_disabled as live_fetch_disabled,
)
from rivus.core.market_data.local_file_io import require_local_file_io as require_local_file_io
from rivus.core.market_data.paths import bar_cache_slug
from rivus.core.market_data.paths import s3_bucket_configured as _s3_bucket_configured
from rivus.core.market_data.rate_limit_cooldown import (
    HEAD_DEPTH_RATE_LIMIT_COOLDOWN_TTL_SECONDS,
    CooldownBranch,
    HeadDepthRateLimitErrorClass,
    RateLimitCooldown,
    parse_rate_limit_cooldown,
    rate_limit_cooldown_label,
    rate_limit_cooldown_sk,
    serialize_rate_limit_cooldown,
)
from rivus.core.market_data.series.errors import SeriesVendorMismatchError
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.market_data.series.vendor_pin import SERIES_SOURCE_COLUMN, pin_series_vendor
from rivus.core.market_data.trading_calendar import is_calendar_bound_instrument
from rivus.core.prediction_markets.instrument_convention import is_family_instrument
from rivus.core.research.features.ashare_resync_result import AShareResyncResult
from rivus.core.research.features.bar.shard_writer import BarShardWriter
from rivus.core.research.features.bar.types import (
    BarPrewarmRequest,
    BarShardTarget,
    BarWriteReport,
    BarWriteStatus,
)
from rivus.core.research.features.bar.validation import validate_bars as validate_bars
from rivus.core.research.features.bar.write_report_collector import (
    collect_bar_write_reports as collect_bar_write_reports,
)
from rivus.core.research.features.bar.write_report_collector import (
    record_bar_write_report,
)
from rivus.core.research.features.cold_types import ColdStoreEnsure, ColdStoreShardCopy
from rivus.core.research.features.types import (
    LiveBackfillCandidateFailure,
    LiveBackfillRequest,
    StoredBarSeries,
)

if TYPE_CHECKING:
    import pandas as pd

    from rivus.core.market_data.fetch.governor import JobRequestGovernor

logger = logging.getLogger(__name__)

_US_EQUITY_INTRADAY_BACKFILL_DAYS_BY_FREQUENCY = (
    _provider_errors._US_EQUITY_INTRADAY_BACKFILL_DAYS_BY_FREQUENCY
)
BAR_COLD_STORE_INCOMPATIBLE_LOCAL_SHARD_REPLACED_EVENT = (
    _provider_errors.BAR_COLD_STORE_INCOMPATIBLE_LOCAL_SHARD_REPLACED_EVENT
)
BAR_PREWARM_HEAD_DEPTH_UNAVAILABLE_CACHED_EVENT = (
    _provider_errors.BAR_PREWARM_HEAD_DEPTH_UNAVAILABLE_CACHED_EVENT
)


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _merge_cold_shard_bytes(
    existing_bytes: bytes, cold_bytes: bytes, target: BarShardTarget
) -> bytes:
    return _merge_bar_rows_into_feather_bytes(
        existing_bytes, _feather_bytes_to_rows(cold_bytes, target.month_key), target
    )


def _merge_bars_into_feather(
    existing_bytes: bytes | None,
    bars: list[MarketDataBar],
    target: BarShardTarget,
    source: str | None,
) -> bytes:
    import pandas as pd

    rows = [
        _bar_shard_row(bar, target.instrument_id, pd.Timestamp(_as_utc(bar.timestamp)), source)
        for bar in bars
    ]
    return _merge_bar_rows_into_feather_bytes(existing_bytes, rows, target)


def _write_cold_store_months(
    backend: StorageBackend,
    series: SeriesId,
    batch: _bar_resync.ColdStoreMonthBatch,
) -> BarWriteReport:
    import pandas as pd

    rows_by_month = {
        month_key: [
            _bar_shard_row(
                bar, series.instrument_id, pd.Timestamp(_as_utc(bar.timestamp)), batch.source
            )
            for bar in month_bars
        ]
        for month_key, month_bars in batch.bars_by_month.items()
    }
    writer = BarShardWriter(
        backend,
        _merge_bar_rows_into_feather_bytes,
        partial(_on_cold_shards_written, backend, series),
        newest_first=_bar_resync.is_filling_older_history(),
    )
    return writer.write_months(
        batch.keys_by_month,
        rows_by_month,
        series.instrument_id,
        series.frequency,
        batch.excluded_tail_bars,
    )


def _cold_store_sync_deps() -> _cold_store_sync.ColdStoreSyncDeps:
    return _cold_store_sync.ColdStoreSyncDeps(
        get_backend=_get_cold_store_backend,
        series_epoch=_series_epoch,
        stored_shard_epoch=stored_shard_epoch,
        live_fetch_disabled=live_fetch_disabled,
        file_io=require_local_file_io,
        month_bounds=_month_bounds_of_feather,
        current_shard_entries=_current_shard_entries,
        scoped_cold_store_entries=_scoped_cold_store_entries,
        attempt_shard_copy=_attempt_cold_store_shard_copy,
        cold_store_oldest_ts=_cold_store_oldest_ts,
        cold_store_newest_ts=_cold_store_newest_ts,
        now_utc=_now_utc,
        merge_shard_bytes=_merge_cold_shard_bytes,
    )


def _bar_resync_deps() -> _bar_resync.BarResyncDeps:
    return _bar_resync.BarResyncDeps(
        get_backend=_get_cold_store_backend,
        series_epoch=_series_epoch,
        file_io=require_local_file_io,
        coverage_ledger=require_coverage_ledger,
        bar_fetcher_factory=require_bar_fetcher_factory,
        fetch_claim=fetch_claim,
        validate_bars=validate_bars,
        now_utc=_now_utc,
        existing_bar_closes=_existing_bar_closes,
        fetch_live_backfill_bars=_fetch_live_backfill_bars,
        fetch_live_backfill_request=_fetch_live_backfill_request,
        fetch_live_backfill_bars_with_retry=_fetch_live_backfill_bars_with_retry,
        recorded_serving_vendor=_recorded_serving_vendor,
        claim_serving_vendor=_claim_serving_vendor,
        write_backfilled_feather_shards=_write_backfilled_feather_shards,
        write_back_immutable_bars_to_cold_store=_write_back_immutable_bars_to_cold_store,
        read_rate_limit_cooldown=_read_rate_limit_cooldown,
        write_rate_limit_cooldown=_write_rate_limit_cooldown,
        current_shard_entries=_current_shard_entries,
        cold_store_newest_ts=_cold_store_newest_ts,
        stored_oldest_ts_local=_stored_oldest_ts,
        refetch_full_history_on_basis_change=_refetch_full_history_on_basis_change,
        reconcile_series_compact_shards=reconcile_series_compact_shards,
        merge_bars_into_feather=_merge_bars_into_feather,
        write_cold_store_months=_write_cold_store_months,
        sync_deps=_cold_store_sync_deps(),
    )


def _window_ensure_deps() -> _window_ensure.WindowEnsureDeps:
    return _window_ensure.WindowEnsureDeps(
        now_utc=_now_utc,
        series_epoch=_series_epoch,
        coverage_ledger=require_coverage_ledger,
        clamp_delisting=clamp_window_to_delisting,
        record_coverage=record_coverage,
        active_cooldown=_active_cooldown,
        read_rate_limit_cooldown=_read_rate_limit_cooldown,
        write_rate_limit_cooldown=_write_rate_limit_cooldown,
        record_head_proven_empty=_record_head_proven_empty,
        copy_cold_store_shards_to_hot_cache=_copy_cold_store_shards_to_hot_cache,
        cold_store_newest_ts=_cold_store_newest_ts,
        cold_store_oldest_ts=_cold_store_oldest_ts,
        cold_store_covered_months=_cold_store_covered_months,
        cold_store_shards_not_in_hot_cache=_cold_store_shards_not_in_hot_cache,
        fetch_live_backfill_bars_with_retry=_fetch_live_backfill_bars_with_retry,
        refetch_full_history_on_basis_change=_refetch_full_history_on_basis_change,
        require_contiguous_tail=_require_contiguous_tail,
        write_backfilled_feather_shards=_write_backfilled_feather_shards,
        prepare_cold_store_resync=_prepare_cold_store_resync,
        write_back_immutable_bars_to_cold_store=_write_back_immutable_bars_to_cold_store,
        record_filled_hole=_record_filled_hole,
        fetch_hole_bars=_fetch_hole_bars,
        hole_closures=_hole_closures,
        run_coalesced_topup=_run_coalesced_topup,
        recopy_peer_resolved_topup=_recopy_peer_resolved_topup,
        ensure_cold_store=ensure_cold_store,
        prefetch_cold_store_bar_keys=_prefetch_cold_store_bar_keys,
        unlink_stale_epoch_shards=_unlink_stale_epoch_shards,
        raise_if_window_awaits_rebased_bars=_raise_if_window_awaits_rebased_bars,
    )


def _read_cold_store_shard_bytes(backend: StorageBackend, key: str, last_modified: float) -> bytes:
    """Read one cold-store shard from the read-only market mirror when present, else cold store."""
    return _read_cold_store_shard_bytes_impl(
        backend, key, last_modified, file_io=require_local_file_io()
    )


def _shard_index(
    backend: StorageBackend, key: str, sid: str, frequency: str
) -> tuple[int, dict[tuple[int, int], tuple[datetime, datetime]]]:
    """``(series epoch, {(year, month): (min_ts, max_ts)})`` of one cold-store shard,
    memoized per object version."""
    return _shard_index_impl(
        backend,
        key,
        sid,
        frequency,
        read_io=ShardReadIo(
            month_bounds_fn=_month_bounds_of_feather, file_io=require_local_file_io()
        ),
    )


def _shard_epoch(backend: StorageBackend, key: str, sid: str, frequency: str) -> int:
    """Ledger epoch stamped on one cold-store shard, memoized without decoding row timestamps."""
    return _shard_epoch_impl(backend, key, sid, frequency, file_io=require_local_file_io())


def _compact_manifest(
    backend: StorageBackend, compact_key: str, last_modified: float
) -> tuple[int, dict[str, float]]:
    """``(series epoch, {consolidated_key: source_modified})`` of one compact cold-store file."""
    return _compact_manifest_impl(
        backend,
        compact_key,
        last_modified,
        read_io=ShardReadIo(file_io=require_local_file_io()),
    )


def _compact_known_epochs(
    backend: StorageBackend, series: SeriesId, entries: dict[str, float]
) -> dict[str, int]:
    """Epochs of listed monthly shards proven unchanged inside this series' compact file(s)."""
    return _compact_known_epochs_impl(
        backend, series, entries, read_io=ShardReadIo(file_io=require_local_file_io())
    )


def _shard_month_bounds(
    backend: StorageBackend, key: str, sid: str, frequency: str
) -> dict[tuple[int, int], tuple[datetime, datetime]]:
    """``{(year, month): (min_ts, max_ts)}`` of one cold-store shard (:func:`_shard_index`)."""
    return _shard_month_bounds_impl(
        backend,
        key,
        sid,
        frequency,
        read_io=ShardReadIo(
            month_bounds_fn=_month_bounds_of_feather, file_io=require_local_file_io()
        ),
    )


def _shard_overall_bounds(
    backend: StorageBackend, key: str, sid: str, frequency: str
) -> tuple[datetime, datetime] | None:
    """``(min_ts, max_ts)`` across every bar in one shard, or ``None`` when empty."""
    return _shard_overall_bounds_impl(
        backend,
        key,
        sid,
        frequency,
        read_io=ShardReadIo(
            month_bounds_fn=_month_bounds_of_feather, file_io=require_local_file_io()
        ),
    )


def write_consolidated_summary(
    backend: StorageBackend,
    frequency: str,
    updates: Mapping[str, ConsolidatedCoverageSummary],
    *,
    removals: Iterable[str] = (),
) -> bool:
    """Merge ``updates`` and ``removals`` into the per-frequency bulk summary (CAS when able)."""
    return _write_consolidated_summary_impl(
        backend,
        frequency,
        updates,
        removals=removals,
        on_conflict=_sleep_summary_cas_conflict,
    )


def _try_backfill(instrument_id: str, frequency: str, bar_root: Path) -> None:
    """Populate ``bar_root`` for an instrument with no local shard, through the single owner."""
    if is_family_instrument(instrument_id):
        logger.warning(
            "bar_backfill_polymarket_not_prewarmed",
            extra={"instrument_id": instrument_id, "frequency": frequency},
        )
        return
    prewarm_bar_cache(
        BarPrewarmRequest(
            instruments=[instrument_id],
            frequency=frequency,
            window=None,
            delisting_dates={instrument_id: None},
        ),
        bar_root=bar_root,
        governor=None,
    )


def _existing_bar_closes(
    bar_root: Path, instrument_id: str, frequency: str
) -> dict[datetime, float]:
    """``{UTC timestamp: close}`` already in the local shards."""
    return _bar_resync.existing_bar_closes(bar_root, instrument_id, frequency, _bar_resync_deps())


def _fetch_candidate_bars(
    request: LiveBackfillRequest,
    candidate_instrument_id: str,
    candidate_start: datetime,
    bar_root: Path,
    bar_source: BarFetchSource | None = None,
) -> tuple[list[MarketDataBar], None]:
    return _bar_resync.fetch_candidate_bars(
        request,
        candidate_instrument_id,
        candidate_start,
        _bar_resync.CandidateFetchTarget(bar_root=bar_root, bar_source=bar_source),
        _bar_resync_deps(),
    )


def _classify_candidate_failure(exc: BaseException) -> LiveBackfillCandidateFailure:

    source_not_implemented = isinstance(exc, BarFetchSourceNotImplementedError)
    rate_limited = is_rate_limit_fault(exc)
    return LiveBackfillCandidateFailure(
        error_type=exception_type_name(exc),
        message=redact_vendor_text(str(exc)),
        label=transport_label(exc),
        source_not_implemented=source_not_implemented,
        symbol_rejected=not source_not_implemented
        and any(fragment in str(exc) for fragment in _VENDOR_SYMBOL_REJECTED_ERROR_FRAGMENTS),
        transient=isinstance(exc, _transient_backfill_errors()),
        rate_limited=rate_limited,
        retry_after_seconds=exc.retry_after_seconds if is_rate_limit_fault(exc) else None,
        unknown_symbol=is_unknown_symbol_fault(exc),
        access_denied=is_access_denied_fault(exc),
    )


_CANDIDATE_FAILURE_LENS: FailureLens[LiveBackfillCandidateFailure] = FailureLens(
    lambda _exc: "",
    _classify_candidate_failure,
    no_emit,
    propagate=(RequestBudgetExhaustedError,),
)


def _fetch_live_backfill_bars(
    instrument_id: str,
    end: datetime,
    frequency: str,
    bar_root: Path,
    *,
    start: datetime | None = None,
) -> list[MarketDataBar]:
    """Live-fetch bars for ``instrument_id`` ending at ``end``."""
    return _fetch_live_backfill_request(
        LiveBackfillRequest(instrument_id, frequency, end, start), bar_root
    )


def _fetch_live_backfill_request(
    request: LiveBackfillRequest,
    bar_root: Path,
    *,
    bar_source: BarFetchSource | None = None,
) -> list[MarketDataBar]:
    instrument_id = request.instrument_id
    frequency = request.frequency
    end = request.end
    start = request.start
    tally = _LiveBackfillFailureTally()
    for candidate_instrument_id in _live_backfill_instrument_candidates(instrument_id, frequency):
        # An explicit window start (backtest closure prewarm) is used verbatim so
        # the fetch is bounded to the backtest; otherwise fall back to the
        # per-source ``now``-relative deep-history lookback (lazy get_bars, live/
        # paper, alpha-eval).
        candidate_start = (
            start
            if start is not None
            else end
            - timedelta(days=_live_backfill_lookback_days(candidate_instrument_id, frequency))
        )
        bars, candidate_failure = capture_failure(
            "bar_provider.live_backfill_candidate",
            partial(
                _fetch_candidate_bars,
                request,
                candidate_instrument_id,
                candidate_start,
                bar_root,
                bar_source,
            ),
            lens=_CANDIDATE_FAILURE_LENS,
            otherwise=lambda record: (None, record.detail),
        )
        if candidate_failure is not None:
            tally.record_failure(candidate_instrument_id, candidate_failure)
            logger.warning(
                (
                    "bar_backfill_live_source_not_implemented"
                    if candidate_failure.source_not_implemented
                    else "bar_backfill_live_source_failed"
                ),
                extra={
                    "requested_instrument_id": instrument_id,
                    "candidate_instrument_id": candidate_instrument_id,
                    "frequency": frequency,
                    "error_type": candidate_failure.error_type,
                    "outcome": candidate_failure.label,
                    "error": safe_log_text(candidate_failure.message, _LOG_DETAIL_MAX_CHARS),
                    "transient": candidate_failure.transient,
                },
            )
            if _keeps_the_series(candidate_instrument_id, frequency, candidate_failure):
                break
            continue
        if bars:
            misaligned = find_misaligned_bar(bars, candidate_instrument_id, frequency)
            if misaligned is not None:
                failure = _classify_candidate_failure(misaligned)
                tally.record_failure(candidate_instrument_id, failure)
                logger.warning(
                    "bar_backfill_live_source_misaligned",
                    extra={
                        "requested_instrument_id": instrument_id,
                        "candidate_instrument_id": candidate_instrument_id,
                        "frequency": frequency,
                        "error_type": failure.error_type,
                        "error": safe_log_text(failure.message, _LOG_DETAIL_MAX_CHARS),
                    },
                )
                continue
            logger.info(
                "bar_backfill_live_source_hit",
                extra={
                    "requested_instrument_id": instrument_id,
                    "candidate_instrument_id": candidate_instrument_id,
                    "frequency": frequency,
                    "n_bars": len(bars),
                },
            )
            return bars
        tally.failures.append(f"{safe_log_text(candidate_instrument_id)}: no bars")
        logger.warning(
            "bar_backfill_live_source_empty",
            extra={
                "requested_instrument_id": instrument_id,
                "candidate_instrument_id": candidate_instrument_id,
                "frequency": frequency,
            },
        )
    logger.warning(
        "bar_backfill_live_sources_exhausted",
        extra={
            "instrument_id": instrument_id,
            "frequency": frequency,
            "failures": tally.failures,
        },
    )
    failure_summary = "; ".join(tally.failures) if tally.failures else "no live source candidates"
    tally.raise_exhausted(
        f"Live backfill failed for {safe_log_text(instrument_id)} at "
        f"{safe_log_text(frequency)}: {failure_summary}"
    )


def _fetch_live_backfill_bars_with_retry(
    request: LiveBackfillRequest,
    bar_root: Path,
    *,
    governor: "JobRequestGovernor | None",
    sleep: Callable[[float], None] = time.sleep,
    bar_source: BarFetchSource | None = None,
) -> list[MarketDataBar]:
    """Charge the governor and live-backfill fetch, retrying transient venue faults."""
    return _bar_resync.fetch_live_backfill_bars_with_retry(
        request,
        bar_root,
        options=_bar_resync.RetryFetchOptions(
            governor=governor, sleep=sleep, bar_source=bar_source
        ),
        deps=_bar_resync_deps(),
    )


def _series_epoch(instrument_id: str, frequency: str) -> int:
    return current_series_epoch(SeriesId(instrument_id, frequency).coverage_key)


def _equity_shard_paths(bar_root: Path, sid: str, frequency: str, epoch: int) -> list[Path]:
    """The current-epoch feather shards of one instrument/frequency across both cache tiers."""
    return _equity_shard_paths_impl(
        bar_root, sid, frequency, epoch, file_io=require_local_file_io()
    )


def stored_shard_epoch(instrument_id: str, frequency: str) -> int | None:
    """The epoch a stored shard must be stamped with to be read as history, ``None`` when every
    stored shard is current."""
    if live_fetch_disabled() or not _basis_resync_applies(instrument_id, frequency):
        return None
    return _series_epoch(instrument_id, frequency) or None


def _active_epoch_listed_shards(
    entries: dict[str, float], instrument_id: str, frequency: str
) -> tuple[dict[str, float], int | None]:
    """Filter listed consolidated shards to those eligible for the series' active epoch."""
    return _cold_store_sync.active_epoch_listed_shards(
        entries, instrument_id, frequency, _cold_store_sync_deps()
    )


def _current_shard_entries(
    instrument_id: str, frequency: str, backend: StorageBackend, epoch: int | None = None
) -> dict[str, float]:
    """The series' stored history in the cold store: ``{shard key: last modified}``."""
    return _cold_store_sync.current_shard_entries(
        instrument_id, frequency, backend, epoch, _cold_store_sync_deps()
    )


def _stored_ohlc_by_date(
    instrument_id: str, frequency: str, bar_root: Path, bars: list[MarketDataBar]
) -> dict[date, tuple[float, ...]]:
    return _stored_by_date(instrument_id, frequency, bar_root, bars, _ohlc_by_date_from_frame)


def stored_volume_by_date(
    instrument_id: str, frequency: str, bar_root: Path, bars: list[MarketDataBar]
) -> dict[date, float]:
    """Stored volume on the days ``bars`` cover, read the way :func:`_stored_ohlc_by_date` does."""
    by_day = _stored_by_date(instrument_id, frequency, bar_root, bars, _volume_by_date_from_frame)
    return {day: values[0] for day, values in by_day.items()}


def stored_ashare_daily_instruments() -> list[str]:
    """Every ``ashare_equity:<code>.<SUFFIX>`` the cold store holds a daily shard of, sorted."""
    return _cold_store_sync.stored_ashare_daily_instruments(_cold_store_sync_deps())


def _stored_by_date(
    instrument_id: str,
    frequency: str,
    bar_root: Path,
    bars: list[MarketDataBar],
    reduce_frame: "Callable[[pd.DataFrame, dict[date, tuple[float, ...]]], None]",
) -> dict[date, tuple[float, ...]]:
    """Stored per-day values on the days ``bars`` cover: scratch shards, then the cold store."""
    return _cold_store_sync.stored_by_date(
        StoredBarSeries(instrument_id, frequency, bar_root),
        bars,
        reduce_frame,
        _cold_store_sync_deps(),
    )


def _basis_change(
    instrument_id: str, frequency: str, bar_root: Path, bars: list[MarketDataBar]
) -> AdjustmentBasisChange | None:
    """The re-basis ``bars`` reveal against the stored series of a vendor that restates history."""
    return _bar_resync.basis_change(instrument_id, frequency, bar_root, bars, _bar_resync_deps())


def _stored_oldest_ts(instrument_id: str, frequency: str, bar_root: Path) -> datetime | None:
    """Oldest bar the cold store or scratch holds; ``None`` when nothing is stored."""
    return _cold_store_sync.stored_oldest_ts_local_or_cold(
        instrument_id, frequency, bar_root, _cold_store_sync_deps()
    )


def stored_oldest_ts(
    instrument_id: str, frequency: str, bar_root: Path, *, epoch: int | None = None
) -> datetime | None:
    """Oldest stored bar of the current epoch, or of the cold-store shards of ``epoch``."""
    if epoch is None:
        return _stored_oldest_ts(instrument_id, frequency, bar_root)
    return _cold_store_sync.stored_oldest_ts_for_epoch(
        instrument_id, frequency, epoch, _cold_store_sync_deps()
    )


def stored_bars_by_year(
    instrument_id: str, frequency: str, epoch: int
) -> dict[int, tuple[int, datetime, datetime]]:
    """``{year: (bar count, first bar, last bar)}`` of the cold-store shards of ``epoch``."""
    return _cold_store_sync.stored_bars_by_year(
        instrument_id, frequency, epoch, _cold_store_sync_deps()
    )


def stored_min_ohlc_price(instrument_id: str, frequency: str, epoch: int) -> float | None:
    """Minimum OHLC price across all cold-store shards of ``epoch``; ``None`` when empty."""
    return _cold_store_sync.stored_min_ohlc_price(
        instrument_id, frequency, epoch, _cold_store_sync_deps()
    )


def stored_newest_ts(instrument_id: str, frequency: str) -> datetime | None:
    """Newest cold-store bar of the current epoch; ``None`` when nothing is stored."""
    return _cold_store_sync.stored_newest_ts(instrument_id, frequency, _cold_store_sync_deps())


def _stored_months(instrument_id: str, frequency: str, bar_root: Path) -> set[tuple[int, int]]:
    """Every ``(year, month)`` a current-epoch shard holds a bar of: scratch and cold store."""
    return _cold_store_sync.stored_months(
        instrument_id, frequency, bar_root, _cold_store_sync_deps()
    )


def _start_basis_refetch_cooldown(
    instrument_id: str, frequency: str, error_class: HeadDepthRateLimitErrorClass
) -> None:
    _bar_resync.start_basis_refetch_cooldown(
        instrument_id, frequency, error_class, _bar_resync_deps()
    )


def _require_every_stored_month(
    instrument_id: str, frequency: str, bar_root: Path, bars: list[MarketDataBar]
) -> None:
    """Refuse to re-base a series on history that omits a stored month."""
    _bar_resync.require_every_stored_month(
        instrument_id, frequency, bar_root, bars, _bar_resync_deps()
    )


def _raise_if_basis_refetch_cooling_down(instrument_id: str, frequency: str) -> None:
    _bar_resync.raise_if_basis_refetch_cooling_down(instrument_id, frequency, _bar_resync_deps())


def _refetch_full_history_on_basis_change(
    series: StoredBarSeries,
    bars: list[MarketDataBar],
    *,
    governor: "JobRequestGovernor | None",
    bar_source: BarFetchSource | None = None,
) -> list[MarketDataBar]:
    """Swap a partial fetch for the full history when the series has re-based."""
    return _bar_resync.refetch_full_history_on_basis_change(
        series, bars, governor=governor, bar_source=bar_source, deps=_bar_resync_deps()
    )


def _resync_on_adjustment_basis_change(
    instrument_id: str,
    frequency: str,
    bar_root: Path,
    bars: list[MarketDataBar],
) -> AdjustmentBasisChange | None:
    """Open a new ledger epoch when a fresh fetch reveals a re-basis (:func:`_basis_change`)."""
    return _bar_resync.resync_on_adjustment_basis_change(
        instrument_id, frequency, bar_root, bars, _bar_resync_deps()
    )


def _ledger_vendor(instrument_id: str, frequency: str) -> str | None:
    """The vendor a ledger record of this series names: its pin, else the venue that serves it."""
    return _window_ensure.ledger_vendor(instrument_id, frequency, require_coverage_ledger)


def _record_head_proven_empty(
    instrument_id: str,
    frequency: str,
    window_start: datetime,
    head_end: datetime,
    *,
    now: datetime,
) -> None:
    """Record that the vendor holds no bar in ``[window_start, head_end)``, for the proof's TTL.

    ``head_end`` is the oldest bar the series holds. Best-effort I/O boundary like every other
    durable write in this module: a ledger failure is logged loudly and never aborts the caller,
    whose tolerance decision already succeeded; the cost of a missed record is one more vendor
    ask once the next job finds the head shallow again. The end is clipped to the completeness
    lag, so the ledger can only under-claim.
    """
    end = min(head_end, recordable_coverage_end(instrument_id, now, frequency))
    if window_start >= end:
        return
    log_fields = {"instrument_id": instrument_id, "frequency": frequency}

    def record() -> None:
        vendor = _ledger_vendor(instrument_id, frequency)
        if vendor is None:
            logger.warning(
                "bar_prewarm_head_proven_empty_not_recorded",
                extra={**log_fields, "reason": "series_has_no_recorded_vendor"},
            )
            return
        require_coverage_ledger().record(
            SeriesId(instrument_id, frequency).coverage_key,
            SeriesConvention.VERIFIED,
            CoverageInterval(
                window_start,
                end,
                CoverageKind.PROVEN_EMPTY,
                vendor,
                now,
                now + HEAD_PROVEN_EMPTY_TTL,
            ),
            now,
        )

    failure = log_failure(
        "bar_provider.head_proven_empty_record",
        record,
        log_emitter(
            logger, "bar_prewarm_head_proven_empty_record_failed", log_fields, logging.ERROR
        ),
    )
    if failure is None:
        logger.info(
            "bar_prewarm_head_proven_empty_recorded",
            extra={
                **log_fields,
                "window_start": window_start.isoformat(),
                "head_end": end.isoformat(),
            },
        )


def _read_rate_limit_cooldown(
    branch: CooldownBranch, instrument_id: str, frequency: str
) -> RateLimitCooldown | None:
    """Best-effort read of a persisted rate-limit cooldown for ``branch``."""
    backend = _rate_limit_cooldown_backend(branch)
    if backend is None:
        return None
    label = rate_limit_cooldown_label(branch)
    item = log_failure_value(
        "bar_provider.rate_limit_cooldown_read",
        partial(backend.read_coordination_item, rate_limit_cooldown_sk(instrument_id, frequency)),
        log_emitter(
            logger,
            f"bar_prewarm_{label}_cooldown_read_failed",
            {"instrument_id": instrument_id, "frequency": frequency},
            logging.WARNING,
        ),
    )
    if item is None:
        return None
    return parse_rate_limit_cooldown(item, branch=branch)


def _write_rate_limit_cooldown(
    branch: CooldownBranch,
    instrument_id: str,
    frequency: str,
    *,
    error_class: HeadDepthRateLimitErrorClass,
    now: datetime,
) -> None:
    """Persist a TTL-bounded cooldown for a venue-throttled ``branch`` top-up."""
    backend = _rate_limit_cooldown_backend(branch)
    if backend is None:
        return
    label = rate_limit_cooldown_label(branch)
    cooldown = RateLimitCooldown(
        branch=branch,
        instrument_id=instrument_id,
        frequency=frequency,
        error_class=error_class,
        recorded_at=now,
        expires_at=now + timedelta(seconds=HEAD_DEPTH_RATE_LIMIT_COOLDOWN_TTL_SECONDS),
    )
    item = serialize_rate_limit_cooldown(cooldown)
    failure = log_failure(
        "bar_provider.rate_limit_cooldown_write",
        lambda: backend.write_coordination_item(
            rate_limit_cooldown_sk(instrument_id, frequency),
            item,
            expires_at=int(item["expires_at"]),
        ),
        log_emitter(
            logger,
            f"bar_prewarm_{label}_cooldown_write_failed",
            {"instrument_id": instrument_id, "frequency": frequency},
            logging.ERROR,
        ),
    )
    if failure is not None:
        return
    logger.info(
        f"bar_prewarm_{label}_cooldown_written",
        extra={
            "instrument_id": instrument_id,
            "frequency": frequency,
            "error_class": cooldown.error_class.value,
            "recorded_at": cooldown.recorded_at.isoformat(),
            "expires_at": cooldown.expires_at.isoformat(),
        },
    )


def _recopy_peer_resolved_topup(
    instrument_id: str, frequency: str, bar_root: Path, branch: HoleKind
) -> None:
    """Re-copy the cold store into ``bar_root`` after a peer resolved ``branch``'s top-up."""
    _window_ensure.recopy_peer_resolved_topup(
        instrument_id, frequency, bar_root, branch, _window_ensure_deps()
    )


def _bar_shard_row(
    bar: MarketDataBar, instrument_id: str, timestamp: "pd.Timestamp", source: str | None
) -> dict[str, object]:
    """One consolidated-shard row for a fetched bar.

    Shared by the local-scratch writer and the cold-store write-back so both emit
    the same columns. ``quote_volume`` is always written: NaN when the
    source bar did not carry it, which :func:`_merge_bar_rows_into_feather_bytes`
    treats as "no information" rather than overwriting a populated value. ``source`` is the
    serving vendor of a generic ``us_equity:`` series and is None for every other id,
    whose rows carry no ``source`` column.
    """
    row: dict[str, object] = {
        "timestamp": timestamp.to_pydatetime(),
        "open": float(bar.open),
        "high": float(bar.high),
        "low": float(bar.low),
        "close": float(bar.close),
        "volume": float(bar.volume),
        "quote_volume": float_or_nan(bar.quote_volume),
        "base_volume": float_or_nan(bar.base_volume),
        "vwap": float_or_nan(bar.vwap),
        # Not null-preserving: the factor and the prices it divided must come from one response.
        "split_factor": float_or_nan(bar.split_factor),
        # Not null-preserving: the scale factor and the prices it scaled must come from one fetch.
        "price_scale_factor": float_or_nan(bar.price_scale_factor),
        "instrument_id": instrument_id,
    }
    if source is not None:
        row[SERIES_SOURCE_COLUMN] = source
    return row


def _merge_bar_rows_into_feather_bytes(
    existing_bytes: bytes | None,
    new_rows: list[dict[str, object]],
    target: BarShardTarget,
) -> bytes:
    """Merge new bar rows into an existing consolidated-shard feather payload.

    Shared byte-format contract for BOTH the local-scratch writer
    (:func:`_write_backfilled_feather_shards`) and the cold-store write-back
    (:func:`_write_back_immutable_bars_to_cold_store`), so "byte-compatible...
    same columns/ordering/dedup semantics" (the consolidated-shard contract
    :func:`_copy_cold_store_shards_to_hot_cache` reads) is true by
    construction — one function, never two hand-synced copies. Concatenates
    any existing shard content with the new rows, coerces ``timestamp`` to
    UTC, sorts ascending, and de-duplicates on ``timestamp`` keeping the LAST
    row (freshest fetch wins on an overlapping timestamp).

    ``target.month_key`` names the destination shard's own half-open window (see
    :func:`_shard_window`) — every row in ``new_rows`` must fall inside it. A
    row outside the window means a caller bucketed a bar into the wrong
    shard, which is always a programming error here (every caller pre-buckets
    by each row's own timestamp before calling): raise loud rather than write
    a misfiled row a reader will silently pick up later.

    Rows already present in ``existing_bytes`` are checked too, but are
    filtered out (with a logged warning) instead of raising — a pre-existing
    on-disk shard can already carry misfiled rows, and
    the caller did not choose those bytes. Filtering makes every write path
    self-healing: the next write to a poisoned shard cleans it, rather than
    permanently failing (no try/except at the prewarm call site) or being
    silently swallowed forever (the cold-store write-back's broad
    ``except Exception`` catches a raise here and never retries).

    Daily/weekly shards of calendar-bound instruments are stamp-classified before
    merging: a present
    ``start-aligned-1`` marker says the shard is start-labeled, not that its
    stamps are UTC midnight, so an ET-midnight shard merged with UTC-midnight rows
    would hold two rows per session. Both the incoming rows and (only when one
    exists) the existing bytes must classify CLEAN, else
    :class:`BarShardStampClassError` (carrying ``target.shard_key``, the caller's shard
    path or backend key) is raised. Cost: one extra feather decode of
    an at-most-one-month shard, only on a merge into existing 1d/1w data.
    """
    import io

    import pandas as pd

    instrument_id, frequency = target.instrument_id, target.frequency
    month_key, shard_key = target.month_key, target.shard_key

    def _coerce(frame: "pd.DataFrame") -> "pd.DataFrame":
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        for column in ("open", "high", "low", "close", "volume", *_NULL_PRESERVING_BAR_COLUMNS):
            if column in frame.columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
        return frame

    window_start, window_end = _shard_window(month_key)

    def _out_of_window_mask(frame: "pd.DataFrame") -> "pd.Series":
        return (frame["timestamp"] < window_start) | (frame["timestamp"] >= window_end)

    new_frame = _coerce(pd.DataFrame(new_rows))
    classify_stamps_here = frequency in SESSION_DATED_FREQUENCIES and is_calendar_bound_instrument(
        instrument_id
    )
    if classify_stamps_here:
        ensure_stamps_clean(shard_key, StampSide.INCOMING, classify_stamps(new_frame["timestamp"]))
    out_of_window_new = new_frame[_out_of_window_mask(new_frame)]
    if not out_of_window_new.empty:
        raise ValueError(
            f"_merge_bar_rows_into_feather_bytes: {len(out_of_window_new)} new "
            f"row(s) fall outside the half-open window [{window_start.isoformat()}, "
            f"{window_end.isoformat()}) that shard key {safe_log_text(month_key)} names — e.g. "
            f"timestamp={out_of_window_new['timestamp'].iloc[0].isoformat()}. A "
            f"caller must bucket every row by its own timestamp before merging "
            f"into a shard."
        )

    if existing_bytes is not None and read_series_epoch(existing_bytes) != target.epoch:
        existing_bytes = None
    if existing_bytes is not None:
        ensure_data_convention(existing_bytes, ".feather", shard_key)
        existing_frame = _coerce(pd.read_feather(io.BytesIO(existing_bytes)))
        incoming_sources: set[str] = set()
        if SERIES_SOURCE_COLUMN in new_frame.columns:
            incoming_col = new_frame[SERIES_SOURCE_COLUMN]
            incoming_sources = set(incoming_col.dropna())
            if incoming_col.isna().any():
                raise SeriesVendorMismatchError(
                    safe_log_text(SeriesId(instrument_id, frequency).slug, _LOG_DETAIL_MAX_CHARS),
                    safe_log_text(frequency, _LOG_DETAIL_MAX_CHARS),
                    "unknown",
                    safe_log_text(
                        ",".join(sorted(incoming_sources)) or "unknown", _LOG_DETAIL_MAX_CHARS
                    ),
                )
        _refuse_mixed_vendor_shard(existing_frame, incoming_sources, instrument_id, frequency)
        if classify_stamps_here:
            ensure_stamps_clean(
                shard_key, StampSide.EXISTING, classify_daily_stamps(existing_bytes)
            )
        existing_mask = _out_of_window_mask(existing_frame)
        out_of_window_existing = existing_frame[existing_mask]
        if not out_of_window_existing.empty and not target.keep_out_of_window_rows:
            logger.warning(
                "bar_shard_existing_bytes_out_of_window_filtered",
                extra={
                    "month_key": month_key,
                    "dropped_row_count": len(out_of_window_existing),
                    "window_start": window_start.isoformat(),
                    "window_end": window_end.isoformat(),
                    "example_timestamp": out_of_window_existing["timestamp"].iloc[0].isoformat(),
                },
            )
            existing_frame = existing_frame[~existing_mask]
        frame = pd.concat([existing_frame, new_frame], ignore_index=True)
    else:
        frame = new_frame
    return _dedup_shard_frame_to_feather_bytes(frame, instrument_id, target.epoch)


def _feather_bytes_to_rows(data: bytes, month_key: str) -> list[dict[str, object]]:
    """In-window row-dicts for a consolidated-shard feather payload.

    The adapter that lets :func:`_merge_bar_rows_into_feather_bytes` — whose
    inputs are "existing bytes + new rows" — take a second BYTE payload as the
    new side, so the cold-store refresh reuses that single byte-format contract
    instead of restating its dedup/sort/coercion semantics.

    Rows outside the window ``month_key`` names are dropped with a warning,
    exactly as the merge already treats out-of-window rows in pre-existing
    bytes: this payload is pre-existing on-disk content the caller did not
    bucket. A bar-timestamp convention shift can leave a previous-month row in a
    cold shard; passing it through as a NEW row would make the merge raise, so
    every refresh of a stale hot shard would fail while
    the parent's coverage envelope (read from the cold listing) claimed full
    coverage.
    """
    import io

    import pandas as pd

    ensure_data_convention(data, ".feather", f"cold-store shard {month_key}")
    frame = pd.read_feather(io.BytesIO(data))
    window_start, window_end = _shard_window(month_key)
    timestamps = pd.to_datetime(frame["timestamp"], utc=True)
    out_of_window = (timestamps < window_start) | (timestamps >= window_end)
    if out_of_window.any():
        logger.warning(
            "bar_cold_store_shard_out_of_window_rows_filtered",
            extra={
                "month_key": month_key,
                "dropped_row_count": int(out_of_window.sum()),
                "example_timestamp": timestamps[out_of_window].iloc[0].isoformat(),
            },
        )
    return frame[~out_of_window].to_dict("records")


def _prepare_cold_store_resync(
    instrument_id: str,
    frequency: str,
    bar_root: Path,
    bars: list[MarketDataBar],
) -> None:
    """Enforce vendor pin and bump epoch on basis change without writing local hot-cache shards."""
    _bar_resync.prepare_cold_store_resync(
        instrument_id, frequency, bar_root, bars, _bar_resync_deps()
    )


def _write_backfilled_feather_shards(
    instrument_id: str,
    frequency: str,
    bar_root: Path,
    bars: list[MarketDataBar],
) -> int:
    """Write live-fetched bars to provider-readable monthly feather shards."""
    return _bar_resync.write_backfilled_feather_shards(
        instrument_id, frequency, bar_root, bars, _bar_resync_deps()
    )


def _local_compacts(dest_dir: Path, series: SeriesId) -> list[Path]:
    return _local_compacts_impl(dest_dir, series, file_io=require_local_file_io())


def _compacted_month_bytes(compacts: list[Path], name: str, epoch: int) -> bytes | None:
    """Monthly shard ``name`` out of a staged compact file."""
    return _compacted_month_bytes_impl(compacts, name, epoch, file_io=require_local_file_io())


def _get_cold_store_backend() -> StorageBackend | None:
    override = _COLD_STORE_BACKEND_OVERRIDE.get()
    if override is not None:
        return override
    if _is_gcp_cloud_backend():
        data_bucket = (read_process_env(_GCP_PREFLIGHT_DATA_BUCKET_ENV) or "").strip()
        if not data_bucket:
            raise RuntimeError(
                "GCP bar cold-store hydration requires GCP_PREFLIGHT_DATA_BUCKET to be set "
                "so the GCS market-data bucket is explicitly selected."
            )
        data_root = (read_process_env(_RIVUS_DATA_ROOT_ENV) or "").strip()
        if not data_root:
            raise RuntimeError(
                "GCP bar cold-store hydration requires RIVUS_DATA_ROOT to point at the "
                "GCS-mounted market-data bucket."
            )

        return backend_hook.require_storage_backend_factory().local_backend(
            Path(data_root).expanduser()
        )

    if not _s3_bucket_configured():
        return None

    return market_paths.get_storage_backend()


def get_cold_store_backend() -> StorageBackend | None:
    """Return the active cold-store backend (override, GCP data root, or S3 store)."""
    return _get_cold_store_backend()


def _copy_cold_store_shard(request: ColdStoreShardCopy, cold_last_modified: float) -> None:
    """Copy (seed or merge-refresh) one cold-store shard into the hot cache."""
    _cold_store_sync.copy_cold_store_shard(request, cold_last_modified, _cold_store_sync_deps())


def _list_bar_scope(
    backend: StorageBackend, sid: str, frequency: str, needs_compact: bool, epoch: int | None = None
) -> tuple[dict[str, float], dict[str, float]]:
    return _cold_store_sync.list_bar_scope(backend, sid, frequency, needs_compact, epoch=epoch)


def _scoped_cold_store_entries(
    backend: StorageBackend,
    series: SeriesId,
    needs_compact: bool,
    epoch: int | None = None,
) -> tuple[dict[str, float], dict[str, float]] | None:
    """List one ``(sid, frequency)`` scope (plus compact files if needed), TTL-cached."""
    scoped = attempt(
        "bar_provider.cold_store_list_copy",
        partial(_list_bar_scope, backend, series.slug, series.frequency, needs_compact, epoch),
    )
    if scoped.failure is not None or scoped.value is None:
        _log_cold_store_list_failed(series.instrument_id, series.frequency, scoped.failure)
        return None
    return scoped.value


def _prefetch_one_instrument_bar_keys(
    backend: StorageBackend,
    dest_dir: Path,
    instrument_id: str,
    frequency: str,
) -> list[str]:
    return _cold_store_sync.prefetch_one_instrument_bar_keys(
        backend, dest_dir, instrument_id, frequency, _cold_store_sync_deps()
    )


def _prefetch_cold_store_bar_keys(
    instruments: Sequence[str], frequency: str, bar_root: Path
) -> None:
    """Batch-mint read-only SAS URLs for cold-store bar shards across ``instruments``."""
    _cold_store_sync.prefetch_cold_store_bar_keys(
        instruments, frequency, bar_root, _cold_store_sync_deps()
    )


def _copy_listed_shards_once(
    backend: StorageBackend,
    dest_dir: Path,
    series: SeriesId,
    listed_and_entries: tuple[dict[str, float], dict[str, float], dict[str, float]],
    epoch: int,
) -> int:
    shards, compacts, entries = listed_and_entries
    return _cold_store_sync.copy_listed_shards_once(
        backend,
        dest_dir,
        series,
        _cold_store_sync.ListedScopeShards(
            shards=shards, compacts=compacts, entries=entries, epoch=epoch
        ),
        _cold_store_sync_deps(),
    )


def _copy_cold_store_shards_to_hot_cache(instrument_id: str, frequency: str, bar_root: Path) -> int:
    """Copy consolidated bar shards from the cloud cold store into the hot cache."""
    return _cold_store_sync.copy_cold_store_shards_to_hot_cache(
        instrument_id, frequency, bar_root, _cold_store_sync_deps()
    )


def _stage_cold_store_shard(shard_copy: ColdStoreShardCopy, cold_last_modified: float) -> bool:
    """Leave one cold-store shard current in the hot cache; ``False`` when it did not land."""
    return _cold_store_sync.stage_cold_store_shard(
        shard_copy, cold_last_modified, _cold_store_sync_deps()
    )


def _staged_compacts(
    dest_dir: Path, series: SeriesId, entries: dict[str, float]
) -> tuple[set[str], list[Path]]:
    """The cold-store shards ``dest_dir``'s compact files stand for, and stale compact files."""
    return _staged_compacts_impl(dest_dir, series, entries, file_io=require_local_file_io())


def _attempt_cold_store_shard_copy(
    shard_copy: ColdStoreShardCopy, cold_last_modified: float
) -> bool:
    """Copy one cold-store shard; ``False`` (memoized as failed, logged) when it did not land."""
    backend, key = shard_copy.backend, shard_copy.key
    instrument_id, frequency = shard_copy.instrument_id, shard_copy.frequency
    try:
        copy_outcome = attempt(
            "bar_provider.cold_store_shard_copy",
            partial(_copy_cold_store_shard, shard_copy, cold_last_modified),
            propagate=(BarShardStampClassError,),
        )
    except BarShardStampClassError as exc:
        _record_shard_copy_failure(backend, key, cold_last_modified)
        logger.exception(
            BAR_WRITEBACK_STAMP_CLASS_REFUSED_EVENT,
            extra={
                "instrument_id": instrument_id,
                "frequency": frequency,
                "shard_key": exc.shard_key,
                "side": exc.side.value,
                "stamp_class": exc.stamp_class.value,
            },
        )
        return False
    if copy_outcome.failure is not None:
        _record_shard_copy_failure(backend, key, cold_last_modified)
        logger.warning(
            "bar_backfill_cold_store_copy_failed instrument_id=%s frequency=%s key=%s "
            "error_type=%s",
            safe_log_text(instrument_id),
            safe_log_text(frequency),
            safe_log_text(key),
            safe_log_text(copy_outcome.failure.error_type),
            extra={
                "instrument_id": instrument_id,
                "frequency": frequency,
                "key": key,
                "error_type": copy_outcome.failure.error_type,
            },
        )
        return False
    return True


def _write_back_immutable_bars_to_cold_store(
    instrument_id: str,
    frequency: str,
    bars: list[MarketDataBar],
    *,
    now: datetime | None = None,
) -> int:
    """Persist the provably-immutable portion of live-fetched bars to the cold store."""
    if not bars:
        return 0
    _serving_vendor(instrument_id, bars)
    refusal_status: BarWriteStatus
    try:
        outcome = capture_failure(
            "bar_provider.cold_store_writeback",
            partial(_persist_and_record, instrument_id, frequency, bars, now),
            lens=_WRITEBACK_FAILURE_LENS,
            otherwise=partial(_writeback_failed, instrument_id, frequency),
        )
        return outcome.shards_written
    except SeriesVendorMismatchError as exc:
        logger.exception(
            "bar_backfill_cold_store_writeback_vendor_mismatch_refused",
            extra={
                "instrument_id": instrument_id,
                "frequency": frequency,
                "recorded_vendor": exc.recorded,
                "attempted_vendor": exc.attempted,
            },
        )
        refusal_status, detail = BarWriteStatus.VENDOR_MISMATCH, str(exc)
    except BarShardStampClassError as exc:
        logger.exception(
            BAR_WRITEBACK_STAMP_CLASS_REFUSED_EVENT,
            extra={
                "instrument_id": instrument_id,
                "frequency": frequency,
                "shard_key": exc.shard_key,
                "side": exc.side.value,
                "stamp_class": exc.stamp_class.value,
            },
        )
        refusal_status, detail = BarWriteStatus.CONVENTION_REFUSED, str(exc)
    except BarTimestampConventionError as exc:
        logger.error(
            "bar_backfill_cold_store_writeback_convention_refused",
            extra={"instrument_id": instrument_id, "frequency": frequency, "error": str(exc)},
            exc_info=True,
        )
        refusal_status, detail = BarWriteStatus.CONVENTION_REFUSED, str(exc)
    record_bar_write_report(
        BarWriteReport.nothing_written(instrument_id, frequency, refusal_status, detail)
    )
    return 0


def _write_back_refusals(
    instrument_id: str, frequency: str, bars: list[MarketDataBar]
) -> list[BarWriteReport]:
    """Write ``bars`` back to the cold store; return the reports that left them unstored."""
    return _bar_resync.write_back_refusals(
        instrument_id, frequency, bars, _write_back_immutable_bars_to_cold_store
    )


def _claim_serving_vendor(instrument_id: str, frequency: str, vendor: str | None) -> bool:
    """Pin the vendor of a generic ``us_equity:`` series in the ledger, BEFORE any shard write."""
    if vendor is None:
        return True

    def record() -> bool:
        pin_series_vendor(SeriesId(instrument_id, frequency), vendor)
        return True

    recorded = log_failure_value(
        "bar_provider.series_record",
        record,
        log_emitter(
            logger,
            "bar_backfill_series_record_failed_nothing_written",
            {"instrument_id": instrument_id, "frequency": frequency, "vendor": vendor},
            logging.ERROR,
        ),
        propagate=(SeriesVendorMismatchError,),
    )
    return recorded is True


_WRITEBACK_FAILURE_LENS: FailureLens[None] = FailureLens(
    _stored_failure_detail,
    lambda _exc: None,
    no_emit,
    propagate=(SeriesVendorMismatchError, BarTimestampConventionError),
)


def _persist_and_record(
    instrument_id: str, frequency: str, bars: list[MarketDataBar], now: datetime | None
) -> BarWriteReport:
    report = _persist_immutable_bars_to_cold_store(instrument_id, frequency, bars, now=now)
    record_bar_write_report(report)
    return report


def _writeback_failed(
    instrument_id: str, frequency: str, record: FailureRecord[None]
) -> BarWriteReport:
    logger.warning(
        "bar_backfill_cold_store_writeback_failed",
        extra={
            "instrument_id": instrument_id,
            "frequency": frequency,
            "error_type": record.error_type,
        },
    )
    report = BarWriteReport.nothing_written(
        instrument_id, frequency, BarWriteStatus.WRITE_FAILED, record.summary
    )
    record_bar_write_report(report)
    return report


def _compact_target_is_current(
    backend: StorageBackend,
    target_key: str,
    listed_compacts: dict[str, float],
    stale_keys: tuple[str, ...],
    monthly_refs: list[MonthlyShardRef],
) -> bool:
    return _cold_store_sync._compact_target_is_current(
        backend, target_key, listed_compacts, stale_keys, monthly_refs
    )


def _build_epoch_compact_candidate(
    backend: StorageBackend,
    series: SeriesId,
    monthly_refs: list[MonthlyShardRef],
    epoch: int,
) -> tuple[str, bytes] | None:
    return _cold_store_sync._build_epoch_compact_candidate(backend, series, monthly_refs, epoch)


def _remove_compact_keys(backend: StorageBackend, series: SeriesId, keys: tuple[str, ...]) -> None:
    _cold_store_sync._remove_compact_keys(backend, series, keys)


def reconcile_series_compact_shards(
    instrument_id: str,
    frequency: str,
    *,
    apply: bool = False,
    epoch: int | None = None,
    prune_stale: bool = True,
) -> CompactReconcileReport:
    """Detect and (with ``apply=True``) rebuild or drop stale-epoch compact files of a series."""
    return _cold_store_sync.reconcile_series_compact_shards(
        SeriesId(instrument_id, frequency),
        apply=apply,
        epoch=epoch,
        prune_stale=prune_stale,
        deps=_cold_store_sync_deps(),
    )


def _persist_immutable_bars_to_cold_store(
    instrument_id: str,
    frequency: str,
    bars: list[MarketDataBar],
    *,
    now: datetime | None,
) -> BarWriteReport:
    """Core of :func:`_write_back_immutable_bars_to_cold_store`."""
    return _bar_resync.persist_immutable_bars_to_cold_store(
        instrument_id, frequency, bars, now=now, deps=_bar_resync_deps()
    )


def _safe_id(instrument_id: str) -> str:
    """Convert an instrument id to a filesystem-safe slug (DataManager convention).

    Thin alias for the canonical :func:`rivus.core.market_data.paths.bar_cache_slug`
    so the WRITER (here) and the READER (``historical_data_fetcher``) share one
    normalization — never two copies of the regex.
    """
    return bar_cache_slug(instrument_id)


def _cold_store_newest_ts(
    instrument_id: str, frequency: str, backend: StorageBackend | None = None
) -> datetime:
    """Authoritative newest available bar timestamp from the cold store."""
    return _cold_store_sync.cold_store_newest_ts(
        instrument_id, frequency, backend, _cold_store_sync_deps()
    )


def _cold_store_oldest_ts(
    instrument_id: str, frequency: str, backend: StorageBackend | None = None
) -> datetime:
    """Authoritative oldest available bar timestamp from the cold store."""
    return _cold_store_sync.cold_store_oldest_ts(
        instrument_id, frequency, backend, _cold_store_sync_deps()
    )


def stored_oldest_bar_ts(instrument_id: str, frequency: str) -> datetime | None:
    """The oldest stored bar of the series' current epoch, ``None`` when nothing is stored."""
    backend = _get_cold_store_backend()
    if backend is None:
        raise RuntimeError("no cold-store backend is configured")
    if not _current_shard_entries(instrument_id, frequency, backend):
        return None
    return _cold_store_oldest_ts(instrument_id, frequency, backend)


def summary_tail_metadata(
    listed: Mapping[str, float],
    instrument_id: str,
    frequency: str,
    covered_months: tuple[tuple[int, int], ...],
) -> tuple[str | None, str | None, tuple[tuple[int, int], ...] | None]:
    """Fingerprint all listed shards strictly preceding the newest shard for incremental refresh."""
    return _cold_store_sync.summary_tail_metadata(listed, instrument_id, frequency, covered_months)


def incremental_tail_summary(
    backend: StorageBackend,
    instrument_id: str,
    frequency: str,
    listed: dict[str, float],
    cached: ConsolidatedCoverageSummary,
) -> ConsolidatedCoverageSummary | None:
    """Refresh ``cached`` by reading ONLY the single updated/appended tail shard when safe."""
    return _cold_store_sync.incremental_tail_summary(
        backend,
        SeriesId(instrument_id, frequency),
        listed,
        cached,
        _cold_store_sync_deps(),
    )


def write_consolidated_summary_manifest(
    backend: StorageBackend,
    frequency: str,
    patch: ConsolidatedSummaryPatch,
    *,
    on_conflict: Callable[[int], None] | None = None,
) -> bool:
    """Monotonically CAS-merge ``patch`` into ``_summary_{frequency}.json``."""
    return _write_consolidated_summary_manifest_impl(
        backend,
        frequency,
        patch,
        on_conflict=_sleep_summary_cas_conflict if on_conflict is None else on_conflict,
    )


def refresh_consolidated_summary(
    backend: StorageBackend,
    series_list: Sequence[SeriesId],
    *,
    max_workers: int = DEFAULT_SUMMARY_SEED_MAX_WORKERS,
) -> bool:
    """Refresh ``_summary_{frequency}.json`` directly for ``series_list`` after shard writes."""
    return _cold_store_sync.refresh_consolidated_summary(
        backend,
        series_list,
        _cold_store_sync_deps(),
        max_workers=max_workers,
    )


def seed_consolidated_summary_manifest(
    backend: StorageBackend,
    *,
    frequencies: Sequence[str] | None = None,
    max_workers: int = DEFAULT_SUMMARY_SEED_MAX_WORKERS,
    dry_run: bool = False,
) -> dict[str, int]:
    """Offline one-shot seed of ``_summary_{freq}.json`` (``complete=True``)."""
    return _cold_store_sync.seed_consolidated_summary_manifest(
        backend,
        _cold_store_sync_deps(),
        frequencies=frequencies,
        max_workers=max_workers,
        dry_run=dry_run,
    )


def batch_consolidated_summary_updates(
    backend: StorageBackend, *, chunk_size: int = _SUMMARY_BATCH_CHUNK_SIZE
) -> AbstractContextManager[None]:
    """Coalesce multi-series shard writes in this context into bounded CAS manifest commits."""
    return _batch_consolidated_summary_updates_impl(
        backend,
        chunk_size=chunk_size,
        refresher=refresh_consolidated_summary,
    )


def _on_cold_shards_written(
    backend: StorageBackend, series: SeriesId, *, include_compacts: bool = False
) -> None:
    """Invalidate in-process cold-store caches and update the consolidated manifest."""
    _on_cold_shards_written_impl(
        backend,
        series,
        include_compacts=include_compacts,
        refresher=refresh_consolidated_summary,
    )


def _cold_store_covered_months(
    instrument_id: str, frequency: str, backend: StorageBackend | None = None
) -> tuple[tuple[int, int], ...]:
    """Every ``(year, month)`` with a matching cold-store shard for this instrument/frequency."""
    return _cold_store_sync.cold_store_covered_months(
        instrument_id, frequency, backend, _cold_store_sync_deps()
    )


def _shard_boundary_ts(
    instrument_id: str,
    frequency: str,
    month: tuple[int, int],
    *,
    want: Literal["min", "max"],
    backend: StorageBackend | None = None,
) -> datetime:
    """Like :func:`_cold_store_oldest_ts`/:func:`_cold_store_newest_ts` scoped to ``month``."""
    return _cold_store_sync.shard_boundary_ts(
        SeriesId(instrument_id, frequency),
        month,
        want=want,
        backend=backend,
        deps=_cold_store_sync_deps(),
    )


def _cold_store_shards_not_in_hot_cache(
    instrument_id: str, frequency: str, bar_root: Path
) -> list[str]:
    """Cold-store shard keys whose hot-cache twin is absent or older than the cold copy."""
    return _cold_store_sync.cold_store_shards_not_in_hot_cache(
        instrument_id, frequency, bar_root, _cold_store_sync_deps()
    )


def _run_coalesced_topup(
    ctx: _EnsureContext,
    closures: tuple[
        Callable[[], bool],
        Callable[[], list[MarketDataBar]],
        Callable[[list[MarketDataBar]], None],
    ],
) -> list[MarketDataBar] | None:
    """Run one remedy's (still_needed, fetch, writeback) through ``coalesce_fetch``."""
    return _window_ensure.run_coalesced_topup(ctx, closures)


def _active_cooldown(
    kind: HoleKind, instrument_id: str, frequency: str, now: datetime
) -> RateLimitCooldown | None:
    """The unexpired rate-limit cooldown a peer recorded for this remedy, if any."""
    return _window_ensure.active_cooldown(
        kind, instrument_id, frequency, now, _window_ensure_deps()
    )


def _record_filled_hole(
    instrument_id: str,
    frequency: str,
    hole: Hole,
    bars: list[MarketDataBar],
    *,
    now: datetime,
) -> None:
    """Write the ledger interval of a hole whose bars landed once listed in the cold store."""
    _window_ensure.record_filled_hole(
        SeriesId(instrument_id, frequency), hole, bars, now=now, deps=_window_ensure_deps()
    )


def _store_filled_hole(
    instrument_id: str, frequency: str, hole: Hole, bars: list[MarketDataBar]
) -> None:
    """Write a hole's bars back, then claim it: a refused write stored nothing to claim."""
    _window_ensure.store_filled_hole(instrument_id, frequency, hole, bars, _window_ensure_deps())


def _fetch_hole_bars(ctx: _EnsureContext, hole: Hole) -> list[MarketDataBar]:
    """The vendor bars of one hole, on the series' current adjustment basis."""
    return _window_ensure.fetch_hole_bars(ctx, hole, _window_ensure_deps())


def _hole_closures(
    ctx: _EnsureContext, hole: Hole
) -> tuple[
    Callable[[], bool],
    Callable[[], list[MarketDataBar]],
    Callable[[list[MarketDataBar]], None],
]:
    """The ``still_needed``/``fetch``/``writeback`` triple of one hole for ``coalesce_fetch``."""
    return _window_ensure.hole_closures(ctx, hole, _window_ensure_deps())


def _fill_hole(ctx: _EnsureContext, hole: Hole) -> list[MarketDataBar]:
    """Fetch one hole through the coalescer; the bars this call fetched, empty when it did not."""
    return _window_ensure.fill_hole(ctx, hole, _window_ensure_deps())


def _raise_if_shards_not_landed(instrument_id: str, frequency: str, bar_root: Path) -> None:
    """Refuse a cold-to-hot copy that left a listed shard out of ``bar_root``."""
    _window_ensure.raise_if_shards_not_landed(
        instrument_id, frequency, bar_root, _window_ensure_deps()
    )


def ensure_cold_store(
    series: StoredBarSeries,
    *,
    window: tuple[datetime, datetime] | None,
    governor: "JobRequestGovernor | None",
    delisted: bool = False,
    bar_source: BarFetchSource | None = None,
) -> ColdStoreEnsure:
    """Make the cold store hold one instrument's window; report what it established."""
    return _window_ensure.ensure_cold_store(
        series,
        options=_window_ensure.EnsureColdStoreOptions(
            window=window,
            governor=governor,
            delisted=delisted,
            bar_source=bar_source,
        ),
        deps=_window_ensure_deps(),
    )


def _run_ensures(
    pending: list[tuple[str, tuple[datetime, datetime] | None]],
    ensure_one: Callable[[str, tuple[datetime, datetime] | None], ColdStoreEnsure],
) -> list[ColdStoreEnsure]:
    """Run ``ensure_one`` for every pending instrument, up to the pool width at once."""
    return _window_ensure.run_ensures(pending, ensure_one)


def _clamp_instrument_window(
    window: tuple[datetime, datetime],
    instrument_id: str,
    request: BarPrewarmRequest,
    *,
    log_events: bool = False,
) -> tuple[tuple[datetime, datetime] | None, bool]:
    """Clamp ``window`` to ``[listing_date, delisting_date]``; return ``(clamped, delisted)``."""
    return _window_ensure.clamp_instrument_window(
        window,
        instrument_id,
        request,
        log_events=log_events,
        clamp_delisting=clamp_window_to_delisting,
    )


def ensure_bar_windows(
    request: BarPrewarmRequest,
    *,
    hot_root: Path,
    governor: "JobRequestGovernor | None" = None,
) -> list[ColdStoreEnsure]:
    """Ensure the cold store holds each ``(instrument, frequency)`` window."""
    return _window_ensure.ensure_bar_windows(
        request, hot_root=hot_root, governor=governor, deps=_window_ensure_deps()
    )


def cold_store_version_id(instrument_id: str, frequency: str) -> str:
    """Identity of the series' stored shards: sha256 over each shard key and its modified time."""
    return _cold_store_sync.cold_store_version_id(instrument_id, frequency, _cold_store_sync_deps())


def _unlink_stale_epoch_shards(instrument_id: str, frequency: str, bar_root: Path) -> None:
    """Remove ``bar_root``'s shards of another epoch, in both cache tiers."""
    _cold_store_sync.unlink_stale_epoch_shards(
        instrument_id, frequency, bar_root, _cold_store_sync_deps()
    )


def _raise_if_window_awaits_rebased_bars(
    instrument_id: str, frequency: str, window: tuple[datetime, datetime]
) -> None:
    """Refuse a snapshot of a window emptied by a basis break and not yet refetched."""
    _cold_store_sync.raise_if_window_awaits_rebased_bars(
        instrument_id, frequency, window, _cold_store_sync_deps()
    )


def snapshot_bars(request: BarPrewarmRequest, *, bar_root: Path) -> None:
    """Deliver stored shards and coverage manifest of ``request`` to ``bar_root``."""
    _window_ensure.snapshot_bars(request, bar_root=bar_root, deps=_window_ensure_deps())


def prewarm_bar_cache(
    request: BarPrewarmRequest,
    *,
    bar_root: Path,
    governor: "JobRequestGovernor | None" = None,
) -> dict[str, OutcomeStatus]:
    """:func:`ensure_bar_windows` into ``bar_root``, then its coverage manifest."""
    return _window_ensure.prewarm_bar_cache(
        request, bar_root=bar_root, governor=governor, deps=_window_ensure_deps()
    )


def resync_equity_daily_history(
    instruments: list[str],
    *,
    bar_root: Path,
    frequency: str = "1d",
    governor: "JobRequestGovernor | None" = None,
    window: tuple[datetime, datetime] | None = None,
) -> dict[str, int]:
    """Re-download full daily history for each equity instrument, replacing shards."""
    return _bar_resync.resync_equity_daily_history(
        instruments,
        bar_root=bar_root,
        options=_bar_resync.EquityResyncOptions(
            frequency=frequency, governor=governor, window=window
        ),
        deps=_bar_resync_deps(),
    )


def resync_ashare_daily_history(
    instruments: list[str],
    *,
    bar_root: Path,
    frequency: str = "1d",
    governor: "JobRequestGovernor | None" = None,
    options: AShareResyncOptions | None = None,
) -> AShareResyncResult:
    """Re-download each A-share instrument's full daily history, replacing shards on one basis."""
    return _bar_resync.resync_ashare_daily_history(
        instruments,
        bar_root=bar_root,
        run_options=_bar_resync.AShareResyncRunOptions(
            frequency=frequency, governor=governor, options=options
        ),
        deps=_bar_resync_deps(),
    )


def _resync_one_ashare_instrument(
    series: StoredBarSeries,
    governor: "JobRequestGovernor | None",
    reach_back: datetime | None = None,
    bar_source: BarFetchSource | None = None,
) -> int | None:
    """Resync one instrument under its backfill claim: shards written, ``None`` when locked."""
    return _bar_resync.resync_one_ashare_instrument(
        series, governor, reach_back, bar_source, _bar_resync_deps()
    )


def staged_bar_days(bar_root: Path, instrument_id: str, frequency: str) -> set[date]:
    """UTC dates with a bar in the shards already under ``bar_root``; reads nothing else."""
    return _staged_bar_days_impl(
        bar_root, instrument_id, frequency, file_io=require_local_file_io()
    )


class HistoricalBarProvider:
    """Load bars from feather shards stored under ``RIVUS_DATA_ROOT/bar/``.

    Used by ``AlphaIcRunner`` in AWS Batch compute jobs where bars are
    pre-fetched onto EFS by the DataManager.  Shards follow the naming
    convention ``{safe_id}_{frequency}_{YYYYMM}.feather``.

    Parameters
    ----------
    bar_root:
        Override the bar directory.  Defaults to
        ``RIVUS_BAR_CACHE_ROOT`` when set, otherwise ``{RIVUS_DATA_ROOT}/bar``
        (env var ``RIVUS_DATA_ROOT``, fallback ``/data``).
    worldview_id:
        Unused — kept for forward-compatibility with the CLI config schema.
    fetch_missing:
        ``False`` reads stored shards only: a series with none is ``[]``, never fetched.
    """

    def __init__(
        self,
        bar_root: Optional[Path] = None,
        worldview_id: Optional[str] = None,
        *,
        fetch_missing: bool = True,
    ) -> None:
        self._fetch_missing = fetch_missing
        if bar_root is not None:
            self._bar_root = Path(bar_root)
        else:
            self._bar_root = _default_bar_root()

    def get_bars(self, instrument_id: str, lookback: int, frequency: str) -> List[Bar]:
        """Load and return the last ``lookback`` bars for the instrument."""
        return self._load_bars(instrument_id, lookback, frequency, since=None)

    def get_bars_since(self, instrument_id: str, since: date, frequency: str) -> List[Bar]:
        """Load bars while skipping shards wholly before ``since``'s month.

        Spanning compact ``_R`` shards or unread filenames are still read in full, so the
        returned list may include bars earlier than ``since``'s month.
        """
        return self._load_bars(instrument_id, 0, frequency, since=since)

    def _load_bars(
        self, instrument_id: str, lookback: int, frequency: str, *, since: date | None
    ) -> List[Bar]:
        shard_prefix = SeriesId(instrument_id, frequency).shard_prefix
        pattern = f"{shard_prefix}*.feather"

        def _load_local_shards() -> tuple[list[tuple[Path, pa.Table]], bool]:
            found: list[Path] = []
            glob = require_local_file_io().glob
            found.extend(glob(self._bar_root, pattern))
            found.extend(glob(self._bar_root, f"consolidated/{pattern}"))
            unique_found = sorted(set(found))
            loaded: list[tuple[Path, pa.Table]] = []
            skipped_count = 0
            for path in unique_found:
                if since is not None and shard_ends_before(path.name, shard_prefix, since):
                    skipped_count += 1
                    continue
                table = _read_valid_local_shard_table(path)
                if table is not None:
                    loaded.append((path, table))
            if unique_found and skipped_count == len(unique_found):
                return [], True
            if live_fetch_disabled():
                # The sandbox child has no database; the parent staged current-epoch shards only.
                return loaded, False
            epoch = _series_epoch(instrument_id, frequency)
            return (
                [
                    (path, table)
                    for path, table in loaded
                    if read_schema_series_epoch(table.schema) == epoch
                ],
                False,
            )

        if not live_fetch_disabled() and (
            _COLD_STORE_BACKEND_OVERRIDE.get() is not None
            or _is_gcp_cloud_backend()
            or _s3_bucket_configured()
        ):
            # Deliberately NOT gated on `not shards`. A well-formed but STALE
            # local shard (e.g. copied before the cold store was corrected)
            # satisfies the glob, so gating here meant the only path that can
            # notice a superseded shard never ran for the exact case it exists
            # to fix. With the mtime guard inside, an already-current hot cache
            # costs one TTL-cached listing and no reads.
            _copy_cold_store_shards_to_hot_cache(instrument_id, frequency, self._bar_root)
        shards, all_older_than_since = _load_local_shards()
        if not shards and all_older_than_since:
            return []
        if not shards and live_fetch_disabled() and self._fetch_missing:
            # Sandbox child: the parent must have pre-materialized this shard.
            # A miss here is a coverage bug — fail loud rather than attempt a
            # cold-store/live fetch that would hang on a blocked socket inside
            # the network-isolated namespace.
            raise RuntimeError(
                f"bar shard missing for {safe_log_text(instrument_id)} at "
                f"{safe_log_text(frequency)} and "
                f"{BAR_NO_BACKFILL_ENV} is set — the parent must have failed to "
                "pre-materialize this shard; this is a sandbox coverage bug, not a "
                "data gap."
            )
        if not shards and not self._fetch_missing:
            return []
        if not shards:
            _try_backfill(instrument_id, frequency, self._bar_root)
            shards, _ = _load_local_shards()
            if not shards:
                return []

        return decode_local_shard_tables(shards, instrument_id, lookback, frequency)

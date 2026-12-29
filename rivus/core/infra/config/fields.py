"""The field names ``RivusConfig.from_dict`` accepts, refuses as envelope keys or ignores as
retired."""

from __future__ import annotations

from typing import Final

from rivus.core.contracts.backtest_result_metadata import FROZEN_PROVENANCE_FIELD_NAMES
from rivus.core.trading.live.venue_connection import setting_defaults

# Every field name RivusConfig.from_dict() will accept from an input dict (any other
# key, except retired ones, raises ConfigValidationError). This
# is the single source of truth for "what does RivusConfig accept" — callers outside
# this module (e.g. rivus.application.infra.errors.contracts.VALID_CONFIG_OVERRIDE_KEYS) must import
# this constant rather than re-declaring their own copy of the field list.
# Persisted config keys whose ``RivusConfig`` attribute is named differently: stored configs keep
# the key, ``from_dict`` and ``to_dict`` translate at the boundary.
PERSISTED_KEY_ATTRIBUTES: Final[dict[str, str]] = {
    "polymarket_dense_bars": "prediction_dense_bars",
    "polymarket_data_source": "prediction_data_source",
}

KNOWN_CONFIG_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "mode",
        "exchange",
        "reference_exchange",
        "instruments",
        "strategy_name",
        "strategy_params",
        "strategy_module_path",
        "strategy_class_name",
        "strategy_registry_user_id",
        "strategy_registry_worldview_id",
        "strategy_registry_strategy_id",
        "strategy_variant_id",
        "strategy_version",
        "strategy_source_ref",
        "strategy_source_code_hash",
        "strategy_source_version_id",
        "strategy_source_rel_path",
        "strategy_runtime_id",
        "worldview_id",
        "bar_source",
        "initial_capital",
        "monthly_contribution",
        "bar_frequencies",
        "state_dir",
        "log_level",
        "fees_bps",
        "fees_maker_bps",
        "fee_model",
        "fee_model_by_prefix",
        "min_venue_fee_rate",
        "assumed_venue_fee_rate",
        "price_domain",
        "venue_order_rules",
        "limits",
        "slippage_bps",
        "slippage_bps_by_prefix",
        "feed_delay_seconds",
        "reconciliation_interval_seconds",
        "fill_timeout_seconds",
        "live_gap_alert_minutes",
        "feed_silence_threshold_seconds",
        "feed_silence_poll_interval_seconds",
        "nba_venue_coverage_min_share",
        "health_port",
        "backtest_start",
        "backtest_end",
        "primary_frequency",
        "start_trading_date",
        "limit_order_ttl_bars",
        "max_historical_bars",
        "record_timeline",
        "record_order_tables",
        "streaming",
        "backtest_checkpoint_identity",
        "backtest_prior_checkpoint_path",
        "backtest_checkpoint_output_path",
        "backtest_checkpoint_manifest_output_path",
        "backtest_batch_is_final",
        "backtest_batch_parent_start",
        "backtest_batch_parent_end",
        "backtest_batch_flat_at_boundary_required",
        "max_position_pct",
        "execution_policy",
        "limit_timeout_bars",
        "limit_chase_max_bars",
        "stop_fill_model",
        "fill_volume_basis",
        "limit_fill_policy",
        "partial_remainder_policy",
        "order_sizing_mark",
        "max_participation_rate",
        "max_participation_rate_by_prefix",
        "thin_bar_min_volume",
        "market_rule_policy",
        "market_rule_policy_source",
        "charge_perp_funding",
        "perp_funding_root",
        "theo_std_bps",
        "max_position_usd",
        "base_edge_bps",
        "diming_levels",
        "diming_protection_bps",
        "tick_size",
        "spread_fraction",
        "prod_sim_record_dir",
        "nba_prices_parquet_path",
        "polymarket_dense_bars",
        "polymarket_data_source",
        "alpha_definition",
        "evaluate_alpha_only",
        "record_signals",
        "prediction_universes",
        "resolved_contract_specs",
        "resolved_nba_game_specs",
        "excluded_nba_games",
        "bar_versions_read_count",
        "bar_versions_read_digest",
        "prediction_universe_preresolved",
        "skipped_scoreboard_units",
        "resolved_warmup_windows",
        "reference_instruments",
        "benchmark_instrument",
        "basket_etf_instrument_ids",
        "required_fields",
        "backtest_results_subdir",
        "user_id",
        "broker_account_id",
        "selected_execution_venue",
        "execution_venue",
        "execution_account_id",
        "venue_declaration_policy",
        "backtest_result_metadata",
        "universe_membership",
    }
) | frozenset(setting_defaults())

# Fields read only by the limit_retreat execution policy (RetreatingLimitExecutor and its
# diming extension); validate() refuses a non-default value under any other policy.
LIMIT_RETREAT_ONLY_FIELDS: Final[tuple[str, ...]] = (
    "theo_std_bps",
    "base_edge_bps",
    "diming_levels",
    "diming_protection_bps",
    "tick_size",
    "spread_fraction",
)


ENGINE_CONFIG_ENVELOPE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "strategy_id",
        "config_id",
        "created_at",
        "updated_at",
        "lease_epoch",
        "lease_worker_id",
        "polymarket_ledger_reconcile_seconds",
        "deployment_id",
        "promoted_from_backtest_id",
        # Strategy-registry record fields the catalog launch path copies into the engine config.
        "archived",
        "config_hash",
        "config_version",
        "description",
        "display_name",
        "execution_identity",
        "legacy_variant_id",
        "lifecycle_mode",
        "strategy_spec_path",
        "universe",
        "variant_id",
        "start_date",
        "end_date",
    }
)

# Keys the validator names in its refusal: static names the code itself defines, never user text.
RECOGNISED_REFUSED_CONFIG_KEYS: Final[frozenset[str]] = ENGINE_CONFIG_ENVELOPE_KEYS | frozenset(
    FROZEN_PROVENANCE_FIELD_NAMES
)

# Field names RivusConfig USED to accept and no longer does. Every previously
# persisted config dict (``to_dict`` wrote them unconditionally) still carries
# these keys, so ``from_dict`` must keep loading such a dict — but it says so out
# loud rather than dropping the key with the anonymous unknown-key filter.
#
# ``warmup_bars`` (retired): a single hardcoded scalar
# (``200``) applied to every frequency, which drove the backtest prewarm FETCH
# while streaming retention and the paper/live fetch read the strategy's own
# per-frequency ``required_warmup_bars()``. Warmup now has exactly one source of
# truth — the strategy declaration — so a config-level scalar has nothing left to
# mean: honoring it would reintroduce the disagreement, and silently letting it
# win over the declaration is the exact failure mode strategy-declared warmup removes.
#
# ``data_feed_mode`` (retired): selected between a direct
# venue WebSocket and the Redis-Stream bar-broadcast feed. The broadcast
# subsystem was removed entirely, so a direct venue WebSocket is now the only
# feed path and the selector has exactly one possible value. Listed here so a
# legacy record still carrying ``broadcast`` is named in the log rather than
# dropped anonymously — it cannot be honored, and silently ignoring it is how a
# reader concludes the engine is on a feed that no longer exists.
RETIRED_CONFIG_FIELDS: Final[frozenset[str]] = frozenset(
    {"warmup_bars", "data_feed_mode", "sandbox"}
)

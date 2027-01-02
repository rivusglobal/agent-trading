"""Constants for the fields package.

Holds the built-in BAR field-name constants (owned here because OHLCV are the
built-in fields served from bar shards, not from any external ingestion source)
and the on-disk field parquet layout constants. Field names for external
sources (options IV, fundamentals, ...) are module constants owned by their
respective ingestion source modules, not here.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import threading
from collections.abc import Iterator, Mapping
from types import MappingProxyType

from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.types import AlignmentPolicy, Carry

# ---------------------------------------------------------------------------
# Built-in BAR field names (the five OHLCV fields plus per-bar trade_count).
# ---------------------------------------------------------------------------
FIELD_CLOSE = "close"
FIELD_HIGH = "high"
FIELD_LOW = "low"
FIELD_OPEN = "open"
FIELD_VOLUME = "volume"
# Per-bar trade count. Like ``volume`` it is a per-bar flow served straight off
# the bar (:class:`rivus.core.market_data.bars.bar_builder.Bar.trade_count`); it is
# not persisted by any bar history (the ``Bar`` attribute defaults to 0 there), so it is
# readable only on the venues in ``BAR_FIELD_PARITY_VENUE_PREFIXES``, currently none.
FIELD_TRADE_COUNT = "trade_count"

# Per-bar quote-currency turnover (USDT for USDT-margined swaps). Stored in the bar
# shards as the ``quote_volume`` column. NaN, never 0, when the source did not
# carry it.
FIELD_QUOTE_VOLUME = "quote_volume"

# Per-bar base-currency volume. Stored as the
# ``base_volume`` column, independent of the bar ``volume`` unit convention
# (``volume`` is contracts for swap bars stored before the per-coin cutover). NaN, never 0,
# when the source did not carry it.
FIELD_BASE_VOLUME = "base_volume"

# True volume-weighted average price of the bar: native vendor ``vw`` (Polygon/Massive/Alpaca),
# ``quote_volume / base_volume`` for OKX bars (NaN when either is missing or base is 0; NEVER
# ``/ volume``), or trade-tape VWAP for trade-built bars. Never ``close``, ``typical_price``,
# or 0 as a stand-in.
FIELD_VWAP = "vwap"

#: Built-in bar fields whose missing values are NaN rather than a number. The
#: FieldStore raises ``FieldCoverageError`` when any bar with volume > 0 in the
#: requested window has a NaN value, so an unpopulated shard cannot pass as covered.
NAN_COVERAGE_CHECKED_BAR_FIELDS: frozenset[str] = frozenset(
    {FIELD_QUOTE_VOLUME, FIELD_BASE_VOLUME, FIELD_VWAP}
)

#: Built-in bar fields that no persisted bar source populates on ANY venue yet.
#: ``quote_volume`` / ``base_volume`` are written forward-only by crypto REST
#: seeding and read NaN on all earlier history until a backfill writes them. Campaign proposals
#: reading one are rejected before dispatch. Remove a
#: name here only once a persisted source actually writes it over the window
#: research needs. ``trade_count`` and ``vwap`` are venue-specific and live in
#: ``BAR_FIELD_PARITY_VENUE_PREFIXES`` instead.
UNPOPULATED_BUILTIN_BAR_FIELDS: frozenset[str] = frozenset({FIELD_QUOTE_VOLUME, FIELD_BASE_VOLUME})


#: The one per-venue availability table for built-in bar fields whose backtest history and
#: live feed carry the same values only where a persisted source supplies them. A field listed
#: here is readable ONLY on an instrument whose id prefix (the text before ``:``) is in its
#: set; everywhere else a read fails loud with ``BarFieldUnavailableForVenueError``.
#: ``trade_count`` has NO venue today: no persisted bar history carries it (crypto candles have no
#: trade count; the prediction-market durable parquet and the REST bar conversion write OHLCV only),
#: so backtest reads 0 while a live feed may carry real counts.
#: ``vwap`` is available only on venues with real native VWAP: OKX (``quote_volume / base_volume``)
#: and Polygon/Massive/Alpaca US equities (native vendor ``vw``). Venues without native VWAP
#: (Tiingo, YFinance, generic ``us_equity``) are refused loudly; a historical value is never
#: synthesized or proxied.
class _BarFieldParityVenueRegistry(Mapping[str, frozenset[str]]):
    """Read-only mapping view over per-field parity venue prefixes with controlled registration."""

    def __init__(self, base: Mapping[str, frozenset[str]]) -> None:
        self._lock = threading.RLock()
        self._base: tuple[tuple[str, frozenset[str]], ...] = tuple(base.items())
        self._extras: tuple[tuple[str, frozenset[str]], ...] = ()

    def _effective(self) -> dict[str, frozenset[str]]:
        merged = dict(self._base)
        for field_name, venues in self._extras:
            merged[field_name] = merged[field_name] | venues if field_name in merged else venues
        return merged

    def register(self, field_name: str, venue_prefixes: tuple[str, ...] | frozenset[str]) -> None:
        cleaned = frozenset(p.strip().rstrip(":") for p in venue_prefixes if p.strip().rstrip(":"))
        if not cleaned:
            return
        with self._lock:
            existing = dict(self._extras)
            existing[field_name] = (
                existing[field_name] | cleaned if field_name in existing else cleaned
            )
            self._extras = tuple(sorted(existing.items()))

    def unregister(self, field_name: str, venue_prefixes: tuple[str, ...] | frozenset[str]) -> None:
        cleaned = frozenset(p.strip().rstrip(":") for p in venue_prefixes if p.strip().rstrip(":"))
        if not cleaned:
            return
        with self._lock:
            existing = dict(self._extras)
            if field_name not in existing:
                return
            remaining = existing[field_name] - cleaned
            if remaining:
                existing[field_name] = remaining
            else:
                existing.pop(field_name, None)
            self._extras = tuple(sorted(existing.items()))

    def __getitem__(self, key: str) -> frozenset[str]:
        return self._effective()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._effective())

    def __len__(self) -> int:
        return len(self._effective())


_BAR_FIELD_PARITY_VENUE_REGISTRY = _BarFieldParityVenueRegistry(
    {
        FIELD_TRADE_COUNT: frozenset(),
        FIELD_VWAP: frozenset(
            {
                "okx",
                "okx_spot",
                "okx_perp",
                "okx_swap",
                "okx_futures",
                "polygon_equity",
                "massive_equity",
                "alpaca_equity",
            }
        ),
    }
)
BAR_FIELD_PARITY_VENUE_PREFIXES: Mapping[str, frozenset[str]] = _BAR_FIELD_PARITY_VENUE_REGISTRY

BUILTIN_BAR_FIELD_NAMES: tuple[str, ...] = (
    FIELD_CLOSE,
    FIELD_HIGH,
    FIELD_LOW,
    FIELD_OPEN,
    FIELD_VOLUME,
    FIELD_TRADE_COUNT,
    FIELD_QUOTE_VOLUME,
    FIELD_BASE_VOLUME,
    FIELD_VWAP,
)

#: Missing bars alpha evaluation may bridge: a bar field is forward-filled across, and an IC trail
#: window may span, at most this many missing bars. One owner for the store read, the replay trails
#: and the warmup thresholds, so the evaluation routes cannot disagree about what a hole is.
BAR_EVAL_CARRY_MAX_GAP_BARS = 1

#: Carry of every built-in bar field. The engine carries a bar field across any hole (unbounded);
#: evaluation across at most :data:`BAR_EVAL_CARRY_MAX_GAP_BARS` missing bars, so an alpha is not
#: admitted on a price forward-filled over a data hole the engine would trade through.
BUILTIN_BAR_CARRY = Carry(engine_max_gap_bars=None, eval_max_gap_bars=BAR_EVAL_CARRY_MAX_GAP_BARS)

#: Carry of an external field: observations carry forward until the next one (state-like fields)
#: or are bucketed (in-grid alignments), with no bar-count bound on any route.
UNBOUNDED_CARRY = Carry(engine_max_gap_bars=None, eval_max_gap_bars=None)

# Maps a built-in field name to the attribute on
# ``rivus.core.market_data.bars.bar_builder.Bar`` that serves it. The FieldStore
# reads the built-in fields off bars through this mapping — one explicit path,
# no attribute-name guessing.
BUILTIN_BAR_FIELD_TO_BAR_ATTR: Mapping[str, str] = {
    FIELD_CLOSE: "close",
    FIELD_HIGH: "high",
    FIELD_LOW: "low",
    FIELD_OPEN: "open",
    FIELD_VOLUME: "volume",
    FIELD_TRADE_COUNT: "trade_count",
    FIELD_QUOTE_VOLUME: "quote_volume",
    FIELD_BASE_VOLUME: "base_volume",
    FIELD_VWAP: "vwap",
}

# ---------------------------------------------------------------------------
# Options-IV field names (phase-1 registry).
# ---------------------------------------------------------------------------
# Shared field-name constants for options-IV fields. These are named here (not
# on any single ingestion module) because more than one consumer needs them:
# the ingestion job WRITES them and downstream field consumers READ them. A
# shared field-name constant lives with the field vocabulary, not with one of
# its producers/consumers. Free-typed field-name strings at call sites are
# review-rejected.
IV_25P_30D = "iv_25p_30d"  # 25-delta put implied vol, 30-day tenor.
IV_25C_30D = "iv_25c_30d"  # 25-delta call implied vol, 30-day tenor.

# ---------------------------------------------------------------------------
# Funding-rate field name (phase-2 migration).
# ---------------------------------------------------------------------------
# Perpetual-swap funding rate as an EVENT-cadence field (sparse ~8h settlements)
# aligned FFILL onto the evaluation grid — the field-platform replacement for
# the legacy ``FundingContext.get_funding`` surface. Named here (not on a single
# ingestion module) because more than one package needs it: the funding→field
# migration job WRITES it, and the funding families READ it via
# ``DataContext.get_field``. A shared field-name constant lives with the field
# vocabulary, not with one producer/consumer.
FUNDING_RATE = "funding_rate"

# ---------------------------------------------------------------------------
# L2 microstructure field names.
# ---------------------------------------------------------------------------
# Bar-level microstructure statistics ingested from a venue's public L2 orderbook
# CDN for crypto perp instruments (the cross-venue instrument mapping is owned by the
# ingestion job). Shared vocabulary between
# the ingestion job (WRITES them) and the migrated microstructure families
# (READ them via ``DataContext.get_field``) — hence they live with the field
# vocabulary, not with one producer/consumer.
DEPTH_SPREAD_MEAN = "depth_spread_mean"  # BAR cadence, LAST_IN_GRID; per-bar mean spread.
OFI = "ofi"  # BAR cadence, LAST_IN_GRID; bar-open vs bar-close book imbalance.

# ---------------------------------------------------------------------------
# Crypto perp derivatives field names. Shared vocabulary between the producer and the
# families that read them, so they live here rather than with their ingestion source.
# ---------------------------------------------------------------------------
OPEN_INTEREST_USD = "open_interest_usd"  # BAR cadence, LAST_IN_GRID; perp OI in USD.
LIQUIDATION_NOTIONAL_USD = (
    "liquidation_notional_usd"  # BAR cadence, LAST_IN_GRID; summed per 1H bucket.
)
# OKX 24/7 1h index candlestick close (BAR cadence, FFILL, bar-close availability stamped).
INDEX_PRICE = "index_price"

# ---------------------------------------------------------------------------
# WalletExplorer on-chain BTC netflow, NARROW SCOPE ONLY (see
# walletexplorer_netflow_job.py's module docstring for the full probe table).
# Covers exactly two live-verified WalletExplorer.com exchange clusters
# -- NOT market-wide exchange netflow. Sourced from an
# unofficial/undocumented third-party API with no SLA; MANUAL_ONLY.
# ---------------------------------------------------------------------------
# BAR cadence, LAST_IN_GRID; combined per-bar net BTC inflow to the union of two live-verified
# WalletExplorer exchange clusters, written under canonical instrument_id "BTC" --
# inter-cluster transfers cancel to zero; NOT market-wide exchange netflow.
WALLETEXPLORER_CLUSTER_NETFLOW_BTC = "walletexplorer_cluster_netflow_btc"

# ---------------------------------------------------------------------------
# On-disk field parquet layout.
# ---------------------------------------------------------------------------
# Root subdirectory under ``get_rivus_database_dir()/rivus-database`` where field
# parquets live: ``.../fields/<field_name>/<safe_instrument>.parquet``.
FIELDS_DIRNAME = "fields"
USER_FIELDS_DIRNAME = "user_fields"
RIVUS_DATABASE_DIRNAME = "rivus-database"
# Env var that points a sandboxed finite-run child's field store at the run's private,
# parent-staged field root instead of the canonical one.
FIELD_CACHE_ROOT_ENV = "RIVUS_FIELD_CACHE_ROOT"

# Parquet column names for a stored field series (sparse availability rows).
FIELD_PARQUET_TIMESTAMP_COL = "timestamp"
FIELD_PARQUET_VALUE_COL = "value"

# Default evaluation grid frequency used by ``DataContext.get_field``.
DEFAULT_GRID = "1h"

# Backfill hint appended to :class:`FieldCoverageError` for external fields.
FIELD_BACKFILL_HINT = (
    "run the ingestion job that owns this field to backfill its parquet "
    "under RIVUS_DATA_ROOT/rivus-database/fields/<field_name>/"
)
# Backfill hint for built-in BAR fields — these are served from bar shards, so a
# coverage gap means the bar shard is missing, not a field parquet.
BAR_FIELD_BACKFILL_HINT = (
    "built-in field served from bar shards; the bar shard for this instrument is "
    "missing — backfill bars via the DataManager/HistoricalBarProvider"
)

#: Share of traded bars (volume > 0) in a requested window that may lack
#: ``quote_volume`` / ``base_volume`` before the FieldStore raises ``FieldCoverageError`` for
#: ``$quote_volume`` / ``$vwap``. 0.0: any gap is missing data, because a
#: partial NaN window silently scores fewer bars than the alpha's lookback claims.
MAX_MISSING_SHARE_QUOTE_VOLUME = 0.0

#: Hint for a quote-volume coverage gap: the bar shards exist but predate the column.
QUOTE_VOLUME_BACKFILL_HINT = (
    "quote_volume / base_volume are written forward-only from OKX REST candles (Phase A); "
    "history written before then needs the Phase B column backfill"
)

# ---------------------------------------------------------------------------
# Paper/live start-gate staleness bounds, declared as DATA.
# ---------------------------------------------------------------------------
# Max age, in whole UTC days, between the engine's start date and a field's last
# observation stamp (the availability stamp: SEC fields are stamped at
# filing_date 20:00Z). Exactly the bound is fresh; one day more is stale. A
# cadence absent here has no age bound by cadence: BAR is refused outright and
# EVENT is decided per field in ``EVENT_FIELD_MAX_AGE_DAYS``. The values are the
# user's defaults pending confirmation; change them here and nowhere else.
QUARTERLY_FIELD_MAX_AGE_DAYS = 135
# Covers annual-only foreign private issuers (Form 20-F) plus fiscal drift, matching
# the 400-day periodic filing lookback used by sec_sic.
ANNUAL_FILING_FIELD_MAX_AGE_DAYS = 400
DAILY_FIELD_MAX_AGE_DAYS = 5
FIELD_MAX_AGE_DAYS_BY_CADENCE: Mapping[FieldCadence, int] = {
    FieldCadence.QUARTERLY: QUARTERLY_FIELD_MAX_AGE_DAYS,
    FieldCadence.DAILY: DAILY_FIELD_MAX_AGE_DAYS,
}
# Per-field start-gate max-age overrides for fields whose stored cadence stays
# unchanged (avoiding catalog re-registration conflicts) while allowing annual-only
# filers. Existence remains required (MISSING always fails).
FIELD_MAX_AGE_DAYS_BY_NAME: Mapping[str, int] = MappingProxyType(
    {
        "sic_sector": ANNUAL_FILING_FIELD_MAX_AGE_DAYS,
        "sic_industry": ANNUAL_FILING_FIELD_MAX_AGE_DAYS,
        "sic_subindustry": ANNUAL_FILING_FIELD_MAX_AGE_DAYS,
    }
)


def _load_private_event_field_max_age_days() -> Mapping[str, int | None]:
    private = sys.modules.get("rivus.core.market_data.fields.private_constants")
    if private is None:
        # Literal names, so static import guards follow this edge into the extension.
        if importlib.util.find_spec("rivus.core.market_data.fields.private_constants") is None:
            return {}
        private = importlib.import_module("rivus.core.market_data.fields.private_constants")
    extra: Mapping[str, int | None] = private.PRIVATE_EVENT_FIELD_MAX_AGE_DAYS
    return extra


# One explicit entry per ingested EVENT-cadence external field. ``None`` means
# existence is the only criterion (never a pass for a missing file): event series
# are legitimately sparse (a name with no Form 4 in 400 days is normal), so an age
# bound would either false-alarm or detect nothing. Consequence, stated here:
# the death of an EVENT field's ingestion is NOT detected by the start gate.
_BASE_EVENT_FIELD_MAX_AGE_DAYS: Mapping[str, int | None] = {
    "ashare_northbound_hold_ratio": None,
    "ashare_northbound_hold_shares": None,
    "espn_odds_close_away_moneyline": None,
    "espn_odds_close_home_implied_prob": None,
    "espn_odds_close_home_moneyline": None,
    "espn_odds_close_home_spread": None,
    "espn_odds_close_total": None,
    "espn_odds_open_away_moneyline": None,
    "espn_odds_open_home_implied_prob": None,
    "espn_odds_open_home_moneyline": None,
    "espn_odds_open_home_spread": None,
    "espn_odds_open_total": None,
    "funding_rate": None,
    "intrinio_article_count": None,
    "intrinio_sentiment_score": None,
    "kalshi_pregame_t10m_home_prob": None,
    "kalshi_pregame_t2m_home_prob": None,
    "kalshi_pregame_t30m_home_prob": None,
    "macro_actual": None,
    "macro_is_unscheduled": None,
    "macro_ref_period": None,
    "macro_surprise_z": None,
    "nba_away_blk": None,
    "nba_away_bonus": None,
    "nba_away_efg_pct": None,
    "nba_away_ftr": None,
    "nba_away_games_in_4_nights": None,
    "nba_away_is_b2b": None,
    "nba_away_max_player_fouls": None,
    "nba_away_on_court_max_fouls": None,
    "nba_away_on_court_plus_minus": None,
    "nba_away_orb_pct": None,
    "nba_away_prev_starter_plus_minus": None,
    "nba_away_quarter_fouls": None,
    "nba_away_rest_days": None,
    "nba_away_starters_on_court": None,
    "nba_away_stl": None,
    "nba_away_timeouts_remaining": None,
    "nba_away_timeouts_used": None,
    "nba_away_tov_pct": None,
    "nba_home_blk": None,
    "nba_home_bonus": None,
    "nba_home_efg_pct": None,
    "nba_home_ftr": None,
    "nba_home_games_in_4_nights": None,
    "nba_home_is_b2b": None,
    "nba_home_max_player_fouls": None,
    "nba_home_on_court_max_fouls": None,
    "nba_home_on_court_plus_minus": None,
    "nba_home_orb_pct": None,
    "nba_home_possession": None,
    "nba_home_prev_starter_plus_minus": None,
    "nba_home_quarter_fouls": None,
    "nba_home_rest_days": None,
    "nba_home_starters_on_court": None,
    "nba_home_stl": None,
    "nba_home_timeouts_remaining": None,
    "nba_home_timeouts_used": None,
    "nba_home_tov_pct": None,
    "nfl_away_completions": None,
    "nfl_away_def_out": None,
    "nfl_away_is_post_bye": None,
    "nfl_away_is_short_week": None,
    "nfl_away_net_pass_yards": None,
    "nfl_away_ol_out": None,
    "nfl_away_pass_attempts": None,
    "nfl_away_penalty_yards": None,
    "nfl_away_q1_3m_qb_confirmed": None,
    "nfl_away_qb_changed": None,
    "nfl_away_qb_out": None,
    "nfl_away_qb_questionable": None,
    "nfl_away_qb_started": None,
    "nfl_away_rest_days": None,
    "nfl_away_rush_attempts": None,
    "nfl_away_rush_yards": None,
    "nfl_away_sacks_taken": None,
    "nfl_away_skill_out": None,
    "nfl_away_timeouts_remaining": None,
    "nfl_away_timeouts_used": None,
    "nfl_away_total_doubtful": None,
    "nfl_away_total_out": None,
    "nfl_away_total_questionable": None,
    "nfl_away_turnovers": None,
    "nfl_forecast_lead_hours": None,
    "nfl_forecast_precip_pct": None,
    "nfl_forecast_temp_f": None,
    "nfl_forecast_wind_gust_mph": None,
    "nfl_forecast_wind_mph": None,
    "nfl_home_completions": None,
    "nfl_home_def_out": None,
    "nfl_home_is_post_bye": None,
    "nfl_home_is_short_week": None,
    "nfl_home_net_pass_yards": None,
    "nfl_home_ol_out": None,
    "nfl_home_pass_attempts": None,
    "nfl_home_penalty_yards": None,
    "nfl_home_q1_3m_qb_confirmed": None,
    "nfl_home_qb_changed": None,
    "nfl_home_qb_out": None,
    "nfl_home_qb_questionable": None,
    "nfl_home_qb_started": None,
    "nfl_home_rest_days": None,
    "nfl_home_rush_attempts": None,
    "nfl_home_rush_yards": None,
    "nfl_home_sacks_taken": None,
    "nfl_home_skill_out": None,
    "nfl_home_timeouts_remaining": None,
    "nfl_home_timeouts_used": None,
    "nfl_home_total_doubtful": None,
    "nfl_home_total_out": None,
    "nfl_home_total_questionable": None,
    "nfl_home_turnovers": None,
    "nfl_is_neutral_site": None,
    "nfl_roof_type": None,
    "nfl_surface": None,
    "sec_13f_institutional_holder_count": None,
    "sec_13f_institutional_shares_held": None,
    "sec_8k_accession_filer": None,
    "sec_8k_accession_sequence": None,
    "sec_8k_item_mask": None,
    "sec_earnings_8k_filing_ordinal": None,
    "sec_form4_insider_buyer_count": None,
    "sec_form4_insider_seller_count": None,
    "sec_form4_net_insider_notional": None,
    "sec_form4_officer_notional_share": None,
    "short_interest_shares": None,
    "tennis_best_of": None,
    "tennis_feed_delay_s": None,
    "tennis_final_set_tiebreak_points": None,
    "tennis_games_p1": None,
    "tennis_games_p2": None,
    "tennis_in_tiebreak": None,
    "tennis_is_backfill": None,
    "tennis_is_indoor": None,
    "tennis_is_qualifying": None,
    "tennis_p1_last_match_games": None,
    "tennis_p1_last_match_sets": None,
    "tennis_p1_prior_games_7d": None,
    "tennis_p1_prior_matches_7d": None,
    "tennis_p1_seed": None,
    "tennis_p2_last_match_games": None,
    "tennis_p2_last_match_sets": None,
    "tennis_p2_prior_games_7d": None,
    "tennis_p2_prior_matches_7d": None,
    "tennis_p2_seed": None,
    "tennis_round_to_final": None,
    "tennis_server": None,
    "tennis_set_no": None,
    "tennis_sets_won_p1": None,
    "tennis_sets_won_p2": None,
    "tennis_status": None,
    "tennis_surface": None,
    "tennis_tiebreak_p1": None,
    "tennis_tiebreak_p2": None,
    "tennis_tier": None,
}
EVENT_FIELD_MAX_AGE_DAYS: Mapping[str, int | None] = MappingProxyType(
    {**_BASE_EVENT_FIELD_MAX_AGE_DAYS, **_load_private_event_field_max_age_days()}
)

# Alignments that need an observation INSIDE the live bar bucket. A daily-refreshed
# file never has one, so such a field reads NaN on the live bar: not live capable.
IN_GRID_ALIGNMENTS: frozenset[AlignmentPolicy] = frozenset(
    {AlignmentPolicy.LAST_IN_GRID, AlignmentPolicy.SUM_IN_GRID}
)

# One claim per canonical series serializes the read-derive-rename of its file across processes
# (pk of the coordination store; the sort key is ``<field>:<instrument>``). A writer that finds
# the claim held polls for it, and gives up with a retryable error after the wait budget: the
# critical section is one parquet read and one rename, so a longer hold is a stuck peer.
FIELD_SERIES_CLAIM_PK = "field-series-write"
FIELD_SERIES_CLAIM_POLL_SECONDS = 0.5
FIELD_SERIES_CLAIM_MAX_WAIT_SECONDS = 30.0
# A killed writer leaves a full-size temp file beside its series; the ingestion run deletes it
# once it is this old.
FIELD_SERIES_TEMP_MAX_AGE_SECONDS = 86400.0

# Set to "1" in a Batch task whose ``RIVUS_DATA_ROOT`` is the task's own node-local working
# directory (the sandboxed posture never mounts the shared data share). Its canonical field
# root is then an empty private directory that vanishes with the task, so it must never
# write a canonical series: the file would exist nowhere else while the catalog describes it.
# Only the sandbox posture sets it; every other process without the share is caught by the
# filesystem check in ``series_root_is_shared``.
NODE_LOCAL_DATA_ROOT_ENV = "RIVUS_DATA_ROOT_NODE_LOCAL"

# ``nfs`` / ``nfs4``: how the data share appears in the mount table.
SHARED_SHARE_FILESYSTEM_PREFIX = "nfs"
MOUNT_TABLE_PATH = "/proc/mounts"

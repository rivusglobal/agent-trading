"""Named constants for order lifetime."""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from types import MappingProxyType
from typing import Final, Mapping

# Default starting capital for prediction-market engines (paper, live, backtest)
# and simulated exchange adapters.
DEFAULT_PREDICTION_CAPITAL = Decimal("1000")


# A pending order with ``ttl_bars == 0`` never ages out: GTC, retried on every own bar.
GTC_TTL_BARS = 0
# The fill-timeout MARKET rule never gives an order fewer attempts than this.
MIN_FILL_TIMEOUT_TTL_BARS = 1
# A STOP is re-submitted by its strategy every bar with an updated level.
STOP_ORDER_TTL_BARS = 1
# ``PendingOrderQueue`` default LIMIT TTL for a queue built without one (the engine always passes
# ``limit_order_ttl_bars``). Written into the queue checkpoint, so a restore checks it.
DEFAULT_LIMIT_ORDER_TTL_BARS = 4
# How far past its own expiry a retired, flat contract must be before it is
# even eligible for pruning from ``_published_specs``/engine ``_contract_specs``.
# Safety here does not come from this horizon — it comes from evicting the
# instrument's reconciliation baseline (``prune_reconciliation_baseline``) in
# the same step that drops the spec, which makes gap reconciliation defer the
# instrument regardless of remaining history. This horizon is conservative
# padding against settlement-timing jitter and the ~30s refresh cadence, not a
# load-bearing correctness input.
#
# Also imported by ``UnifiedBacktestEngine._sweep_retired_instruments``
# (``rivus/application/backtesting/backtest/unified_backtest_engine.py``) as the same
# horizon for its retired-instrument bar-history eviction — check both call
# sites before changing this value.
RETIRED_SPEC_PRUNE_HORIZON = timedelta(hours=24)

# Cache-provenance token of trade-aggregated bars; part of cache filenames and durable payloads.
TRADE_BAR_SOURCE_VERSION: Final = "polymarket-trade-ohlcv-v1"

# Bounded venue-indexing allowance added on top of a stream's own
# ``bucket_delta`` to determine how long a just-opened contract window stays
# ``NASCENT`` (see ``contract_window_phase.classify_contract_window``). A
# rolling Polymarket direction contract's real trade history can only exist
# from its effective window start onward — a window that opened moments ago
# is arithmetically guaranteed to have zero bars regardless of retry count
# (``PolymarketBarSource.fetch_window`` clamps and drops any bucket before the
# window start). This constant is NOT a data fallback and NOT configurable —
# it is fixed timing geometry: 30s comfortably exceeds observed Gamma
# contract-indexing lag while staying well inside even the shortest (15
# minute) rolling window (3.3%). Do not widen it to paper over a real gap and
# do not make it a tunable/env-driven value.
PREDICTION_WARMUP_NASCENT_GRACE: Final[timedelta] = timedelta(seconds=30)

PREDICTION_FREQUENCY_DELTAS: Final[Mapping[str, timedelta]] = MappingProxyType(
    {
        frequency: timedelta(seconds=stage_frequency_seconds)
        for frequency, stage_frequency_seconds in {
            "1s": 1,
            "5s": 5,
            "15s": 15,
            "60s": 60,
            "1m": 60,
            "5m": 5 * 60,
            "15m": 15 * 60,
            "30m": 30 * 60,
            "1h": 60 * 60,
            "2h": 2 * 60 * 60,
            "6h": 6 * 60 * 60,
            "1d": 24 * 60 * 60,
        }.items()
    }
)

# Stamped on NBA bars whose OHLC is trade prints, not the venue's retired 1-minute price series.
NBA_TRADE_BAR_SOURCE_VERSION: Final = "polymarket-nba-trade-ohlc-v1"

# Source-version identity for the OPT-IN ``/prices-history`` baseline bar producer. It is
# DELIBERATELY distinct from ``TRADE_BAR_SOURCE_VERSION`` so a degenerate baseline bar can never be
# read back from cache as if it were a real trade-aggregated bar, and vice versa (cache
# provenance). Never promote a baseline-sourced result to a real strategy evaluation.
CLOB_BASELINE_SOURCE_VERSION: Final = "polymarket-clob-baseline-v1"

# ``RivusConfig.polymarket_data_source`` selector values. ``live`` wires the plain trade bar source
# (scratch cache then Data API on miss); ``rivus`` wires the durable-cache-first source;
# ``clob_baseline`` wires the OPT-IN degenerate baseline source (approximate, clearly labeled, NOT
# for real strategy evaluation). Single source of truth for the config enum-membership check and
# any module that names a value explicitly.
BAR_DATA_SOURCE_LIVE: Final = "live"
BAR_DATA_SOURCE_RIVUS: Final = "rivus"
BAR_DATA_SOURCE_CLOB_BASELINE: Final = "clob_baseline"
VALID_BAR_DATA_SOURCES: Final[tuple[str, str, str]] = (
    BAR_DATA_SOURCE_LIVE,
    BAR_DATA_SOURCE_RIVUS,
    BAR_DATA_SOURCE_CLOB_BASELINE,
)

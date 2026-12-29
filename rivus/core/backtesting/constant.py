"""Constants for the backtest result diagnostics."""

# What a strategy reported through ``consume_evaluation_diagnostics``, one row per evaluation.
STRATEGY_DIAGNOSTICS_ARTIFACT: str = "diagnostics.json"
# Result summary key: ``{"recorded": n, "omitted": m}``.
STRATEGY_DIAGNOSTICS_SUMMARY_KEY: str = "strategy_diagnostics"
MAX_BACKTEST_DIAGNOSTICS_BYTES: int = 2 * 1024 * 1024

# Trailing primary-frequency bars the beta-weighted net exposure diagnostic
# estimates each name's beta over. Equal to ``ConstructedBookStrategy``'s
# ``beta_lookback_bars`` default, so for a book built with beta neutrality at
# that default the diagnostic measures the same beta construction balanced.
BETA_NET_LOOKBACK_BARS: int = 60

# Per-snapshot series, written next to trades.json / round_trips.json.
BETA_NET_EXPOSURE_ARTIFACT: str = "beta_net_exposure.parquet"

# Every scalar ``beta_net_exposure_summary_fields`` can write into the result
# summary. The projection adapter copies exactly these keys.
BETA_NET_EXPOSURE_SUMMARY_KEYS: tuple[str, ...] = (
    "beta_net_lookback_bars",
    "beta_net_exposure_bars",
    "beta_net_exposure_mean",
    "beta_net_exposure_max_abs",
    "beta_net_exposure_last",
    "dollar_net_exposure_mean",
    "dollar_net_exposure_max_abs",
)

# Fewest aligned snapshots the benchmark return/beta needs (two returns for a sample variance).
BENCHMARK_MIN_SNAPSHOTS: int = 3

# Every scalar ``benchmark_summary_fields`` can write into the result summary.
# The projection adapter copies exactly these keys.
BENCHMARK_SUMMARY_KEYS: tuple[str, ...] = (
    "benchmark_instrument",
    "benchmark_total_return_pct",
    "benchmark_beta",
    "benchmark_beta_adjusted_return_pct",
    "benchmark_unavailable_reason",
)

# Random bytes (hex-encoded, so twice as many characters) appended to the
# per-run result-key timestamp so same-second runs under one scope get distinct
# prefixes.
RESULT_KEY_SUFFIX_BYTES: int = 3

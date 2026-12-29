"""Constants for the write-through recording package.

Engine memory must be O(working set), never O(bars elapsed): anything that has
to persist per bar goes to a sink, not to a Python list. These constants name
the sizes and on-disk layout that bound is expressed in.
"""

# Rows buffered per stream before a sink flushes one Parquet part.
#
# Row-group boundaries must stay a pure function of row count -- there is no
# time-based flush -- or the byte-equivalence assertion in
# ``tests/v3/backtest/test_backtest_timeline_streaming.py`` goes
# nondeterministic.
#
# 10_000 rather than the 20_000 this started at: a spilled sink rotates one
# file per flush, so this value is simultaneously the peak buffer residency
# and the upper bound on rows a SIGKILL can destroy. Halving it halves both.
# ``TIMELINE_ROW_GROUP_SNAPSHOTS`` derives from this constant so that a spilled
# timeline and a serialized in-memory timeline keep producing identical
# row-group boundaries; the published timeline artifact's row groups therefore
# halve with it, which is a size change, not a content change.
DEFAULT_FLUSH_ROWS: int = 10_000

# Subdirectory holding every run's spill, resolved under the sandbox scratch
# root when one exists and under the Rivus runtime dir otherwise. It is a
# SIBLING of ``artifacts/``, never a child: ``persist_strategy_manifest``
# re-uploads everything under ``<scratch>/artifacts`` as result artifacts, and
# the spill is private and must never be published.
RECORDING_SUBDIR: str = "recording"

# Rows retained per stream by a paper/live engine's BOUNDED_MEMORY sinks.
#
# Paper/live share ``TradingEngine`` with backtest but run indefinitely and
# never call ``_finalize``, so an IN_MEMORY sink is never drained: at a 1s
# primary frequency ``SIGNAL_SCORES`` alone grows by ~86,400 rows per day for
# the life of the process. They cannot spill either -- a realtime process has
# no per-job scratch directory the way a sandboxed backtest child does.
#
# 20_000 is a retention window, NOT a flush buffer, so it is deliberately a
# separate constant from ``DEFAULT_FLUSH_ROWS``: changing Parquet row-group
# size must not silently change how much live history a paper engine keeps.
# The two started out sharing a value and no longer do -- ``DEFAULT_FLUSH_ROWS``
# was halved to halve crash loss, which is not a reason to shorten retention. At 1s bars this is
# ~5.5 hours of scores; at 15m bars, ~208 days. Nothing in production reads these streams from a
# realtime engine (``UnifiedRealtimeEngine.get_result`` has no production
# caller), so the window exists for diagnostics, not for correctness.
REALTIME_RETENTION_ROWS: int = 20_000

# Per-run directory name prefix. The owning process id is embedded so a later
# run can positively identify (via ``os.kill(pid, 0)``) which sibling run
# directories belong to dead processes and reclaim them -- an OOM kill is
# SIGKILL and runs no ``finally``.
RUN_DIR_PREFIX: str = "run_"

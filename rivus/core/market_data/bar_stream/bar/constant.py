"""Constants of ``rivus.core.market_data.bar_stream.bar``."""

from __future__ import annotations

from typing import Final

# The seeder writes under the first epoch of a subject; the streaming producer's claim reads it
# from the last entry and takes the next one.
SEED_PRODUCER_EPOCH: Final[int] = 1
# A consumer accepts the producer's first claim after the seed marker only when it follows the
# seeded horizon by at most this many buckets of the stream's frequency: the producer drops its
# partial first bucket (one bucket) and starts within the next, so a wider hole is a takeover.
SEED_HANDOFF_MAX_BARS: Final[int] = 2
# Warm-up depth. The per-subject retention cap is about 500 messages and also holds the seeder's
# two claims and the producer's first claim, so the seed stays safely below it.
SEED_DEPTH_BARS: Final[int] = 480
# The frequencies a producer publishes today.
SEEDABLE_FREQUENCIES: Final[frozenset[str]] = frozenset({"1m", "5m", "15m", "1h"})
# Vendor fetch: bounded attempts, then a loud failure (no negative cache).
SEED_FETCH_MAX_ATTEMPTS: Final[int] = 3
SEED_FETCH_RETRY_SECONDS: Final[float] = 5.0

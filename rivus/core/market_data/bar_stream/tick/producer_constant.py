"""Constants of the bar stream producer."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Final

from rivus.core.market_data.bar_stream.types import NumericKind

EARLIEST_START: Final[datetime] = datetime(1970, 1, 1, tzinfo=timezone.utc)
# Longest the shard may go without an event or a keepalive before its feed counts as dead.
FEED_MAX_SILENCE_SECONDS: Final[float] = 20.0
# Buckets stay open this long past their end: the venue stamps a trade at the exchange and it
# reaches the producer 0.05-0.3 s later, so a hold of 0 rejects the last prints of every bucket
# and the published bar misses them (close, high, low, volume). Watermarks lag by the same hold.
BUCKET_HOLD_SECONDS: Final[int] = 2
# Dead-feed budget (spec PRODUCER_ALERTING_SPEC section 4): the venue runner calls ``keepalive``
# at least this often, so the evidence a publish starts from is at most this old.
KEEPALIVE_INTERVAL_SECONDS: Final[float] = 5.0
# A publish shorter than this is not called a block when a feed is found dead after it.
PUBLISH_BLOCK_MIN_SECONDS: Final[float] = 1.0
# A retired stream's late prints are counted always and logged once per this many.
RETIRED_DROP_LOG_EVERY: Final[int] = 1000
# A feed coming back sooner than this after the last recovery stays dead (anti-flapping).
MIN_RECOVERY_DWELL_SECONDS: Final[float] = 60.0
# This many recoveries inside the window latch the producer: the feed is flapping.
MAX_RECOVERIES_PER_WINDOW: Final[int] = 5
RECOVERY_WINDOW_SECONDS: Final[float] = 3600.0
# Most recent restart gaps kept in memory; ``recovery_count`` keeps counting.
GAP_LOG_SIZE: Final[int] = 100
# A producer stuck dead (dwell block, future-dated recovery) warns at most this often.
STUCK_WARNING_INTERVAL_SECONDS: Final[float] = 30.0
# Most consecutive claims a successor walks back over to find a stream's last bar. Each
# restart that dies before its first bar leaves one; a longer run is a crash loop to surface.
MAX_CLAIM_WALK_STEPS: Final[int] = 1000
# Tick bars are float: the venue feed's prices and sizes are screened and folded as floats.
TICK_BAR_NUMERIC_KIND: Final[NumericKind] = NumericKind.FLOAT
# (instrument, event id) pairs the producer remembers to refuse a replayed duplicate print, oldest
# forgotten first; cleared when a recovery replaces the fold (the venue replays what that fold
# held). At 1000 prints/s the window covers only ~100 s, close to the ~80 s replay bound behind
# MAX_TRADE_PAST_SKEW_SECONDS; a replay older than the window can still be folded into an OPEN
# bucket, while closed buckets stay protected by behind_published_bars and the builders' late
# check. A retired instrument's pairs just age out. Liveness is bounded separately: only a print
# stamped within FEED_MAX_SILENCE_SECONDS of the clock is evidence.
DEDUP_WINDOW_EVENTS: Final[int] = 100_000
# Event ids from MarketEvent.compute_event_id are 16-hex content hashes; a longer id is refused
# (malformed_payload) so 100k remembered ids cannot hold unbounded memory. screen_trade now also
# requires the id to EQUAL that hash of the print's content (so this cap is a second guard on the
# memory bound, not the only one). NOT every adapter fits:
# a prediction venue's trade stable_identity (its bar source's event_id) is ~280 chars and
# would be refused if those trades were ever wired to TickBarProducer; decide that id scheme
# (e.g. hash it) before wiring.
EVENT_ID_MAX_CHARS: Final[int] = 128

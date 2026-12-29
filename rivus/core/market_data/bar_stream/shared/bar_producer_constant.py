"""Constants for the trade-print ingest screen (kept for bar stream producers)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Final

# A trade is folded only inside these bounds. They are chosen so that, for any bucket
# of fewer than 1e12 trades, every sum the fold computes (volume, price*size, their
# quotient) stays finite, nonzero and inside the float range, and a Decimal never
# overflows: max notional 1e12 * 1e15 = 1e27, min notional 1e-9 * 1e-12 = 1e-21.
MIN_TRADE_PRICE: Final[float] = 1e-9
MAX_TRADE_PRICE: Final[float] = 1e12
MIN_TRADE_SIZE: Final[float] = 1e-12
MAX_TRADE_SIZE: Final[float] = 1e15
# An int wider than this is refused before conversion (float(10**400) raises).
MAX_TRADE_INTEGER_BITS: Final[int] = 1000

# Bounds on the payload that is hashed into the event id, so hashing cannot be made to raise or
# to burn time: a print carries price, size and a few vendor fields, never more than this.
MAX_TRADE_PAYLOAD_KEYS: Final[int] = 16
MAX_TRADE_PAYLOAD_TEXT_CHARS: Final[int] = 256

# A Decimal with more digits than this is refused at ingest (Decimal's default precision).
MAX_TRADE_DECIMAL_DIGITS: Final[int] = 28
# A trade stamped further than this ahead of the producer's clock is refused: one such
# trade would move the bar builder's watermark, seal the current bucket early, and make
# every later trade in it look late. It must stay well below the 1 m bar; 5 s matches
# the repo's other clock-skew bound (MAX_HEARTBEAT_FUTURE_SKEW_SECONDS). OPERATIONS: if the
# producer host clock lags the venue by more than this, EVERY print is quarantined as
# TIMESTAMP_TOO_FAR_AHEAD while the process heartbeat stays healthy, so the host must run
# NTP and quarantined_by_reason[TIMESTAMP_TOO_FAR_AHEAD] needs an alert before go-live.
# The value has no real-feed evidence yet (the crypto fixture stamps arrival == timestamp).
# Skew versus the producer's bucket hold (BUCKET_HOLD_SECONDS, 2 s): a print stamped +5 s can
# still seal the current bar early, but ONLY when it arrives in the last 3 s of that bar; the
# genuine trades it then refuses are counted in the status record (behind_published_bars for a
# single-frequency instrument, late_trades_rejected when it has other frequencies, as
# _is_behind_published_bars needs ALL its streams), NOT alerted: an alert is a follow-up before
# go-live. Zero skew would instead quarantine every print on a host clock lagging the venue by a
# few ms.
MAX_TRADE_FUTURE_SKEW_SECONDS: Final[float] = 5.0
# A trade stamped further than this BEHIND the producer's clock is refused: on a fresh fold
# (start or recovery) one such print opens a bogus bucket that the next clock seal publishes.
# Live prints are stamped within seconds of arrival, and a venue replay after an outage short
# enough to recover is bounded by FEED_MAX_SILENCE_SECONDS + MIN_RECOVERY_DWELL_SECONDS (80 s).
# 300 s is a GUESS with no real-feed evidence (like MAX_TRADE_FUTURE_SKEW_SECONDS): shorten it
# once real arrival lag is measured. A print older
# than this is quarantined as TIMESTAMP_TOO_FAR_BEHIND, never folded, never fatal; a
# timestamp_too_far_behind / ahead ALERT must exist before go-live.
MAX_TRADE_PAST_SKEW_SECONDS: Final[float] = 300.0
# A trade whose UTC instant is before this is refused: bucketing a timestamp near
# datetime.min raises OverflowError in the bar builder. Far above any real venue print.
MIN_TRADE_TIMESTAMP: Final[datetime] = datetime(2000, 1, 1, tzinfo=timezone.utc)

# Quarantine logging: the first N per reason, then one line per EVERY. Counters stay exact.
QUARANTINE_LOG_FIRST_PER_REASON: Final[int] = 5
QUARANTINE_LOG_EVERY: Final[int] = 1000
MAX_LOG_FIELD_CHARS: Final[int] = 64
# A caught exception's own text or a configured list: long enough to keep the reason readable.
MAX_LOG_DETAIL_CHARS: Final[int] = 256
# A rendered traceback keeps this many innermost frames per exception; deeper ones are dropped.
MAX_LOG_TRACEBACK_FRAMES: Final[int] = 40
# A rendered exception chain shows this many exceptions (the newest) and counts the rest.
MAX_LOG_CHAIN_LINKS: Final[int] = 16

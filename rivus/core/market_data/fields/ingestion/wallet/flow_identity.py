"""Wallet address validation and the bounds of the wallet-positions reads and staging."""

from __future__ import annotations

import re

# Least time between two snapshot reads, and the age past which a read still in flight is a
# stalled worker (logged once per interval; single-flight stays, the previous snapshot holds).
VENUE_WALLET_POSITIONS_INTERVAL_SECONDS = 60


VENUE_WALLET_POSITIONS_STALL_SECONDS = 1800


# A snapshot older than this (from its read start) is not used to trade: ``fresh_snapshot``
# returns ``None`` and a consumer buys nothing. Five read intervals.
VENUE_WALLET_POSITIONS_MAX_AGE_SECONDS = 300


# Consecutive failed (or stalled) reads that latch the producer (``FieldProducerFailedError``),
# mirroring ``WALLET_FLOW_DISCOVERY_MAX_CONSECUTIVE_FAILURES``.
VENUE_WALLET_POSITIONS_MAX_CONSECUTIVE_FAILURES = 5


# An undated/skipped market is asked again after this long, so a market Gamma later dates or
# un-skips is not unmapped for the life of the engine.
VENUE_WALLET_POSITIONS_UNMAPPABLE_TTL_SECONDS = 3600


# Input bounds on one read (not a universe limit): Gamma is asked about at most this many
# not-yet-known markets per read (the rest are resolved on the following reads and counted as
# unmapped meanwhile); a wallet reporting more rows than the row bound fails the read loudly.
VENUE_WALLET_POSITIONS_MAX_NEW_CONDITIONS_PER_READ = 200


# A warning (logged once per producer), NEVER a limit: the followed universe has no ceiling;
# the line tells an operator the subscription count has grown large.
VENUE_WALLET_POSITIONS_FOLLOWED_ALARM_COUNT = 1000


# A wallet address as it appears in a field name and a stored series path: lowercase hex.
VENUE_WALLET_ADDRESS_PATTERN = r"0x[0-9a-f]{40}"


# Bar the wallet's fills are summed over AND the wallet-follow strategy's decision
# grid -- the one definition both share. 60s divides a UTC day, so the job's
# one-day fetch windows stay bar-aligned.
VENUE_WALLET_FLOW_GRID = "1m"


# The strategy parameter naming the first UTC day of the wallet's trusted flow (ISO date): where
# a run-owned research ingest starts, as the operator backfill's first window does.
VENUE_WALLET_FLOW_HISTORY_PARAM = "history_complete_from"


# Bounds of one run-owned research ingest: each UTC day is at least one
# data-api
# call (a day of the measured wallet is 300 to 1,700 fills, so one to four 500-row pages), and
# every wallet repeats the whole window. 120 days covers the 90-day default backtest window plus a
# 30-day trusted-history lead; 5 wallets is a followed set, not a scan. Paced by the run's
# JobRequestGovernor under the job's own deadline, so the worst case is 5 x 120 x ~4 = 2,400 calls.
VENUE_WALLET_FLOW_RUN_MAX_SPAN_DAYS = 120


VENUE_WALLET_FLOW_RUN_MAX_WALLETS = 5


# Each bar's observation is stamped at bar close PLUS this delay: the Data API
# timestamps a fill at on-chain settlement, ~3s after the CLOB match
# (the venue's trade-bar backfill runbook, "Known limitation"), so a
# bar's flow is not knowable at the bar close itself. A strategy deciding at the
# next bar close sees it; one deciding at this bar's close cannot.
VENUE_WALLET_FLOW_PUBLISH_DELAY_SECONDS = 3


# The manual backfill fails if more than this share of the window's fills land in
# markets Gamma did not return or ``_parse_spec`` rejected (UNMAPPED). Specs are
# resolved by the fills' own condition ids (open and closed). A market Gamma returned
# without an ``endDate`` is NOT unmapped: no instrument can ever exist for it, so its
# fills are ineligible (counted and logged, never stored) and outside this share.
# Anything above 1% unmapped means the flow is materially understated.
# Manual backfill ONLY: it has no followed set (its instrument is the wallet), so the
# share over all the wallet's markets is its one completeness signal. The engine
# producer instead maps every FOLLOWED market from the engine's own specs and only
# counts the rest.
VENUE_WALLET_FLOW_MAX_UNMAPPED_FILL_SHARE = 0.01


_ADDRESS = re.compile(VENUE_WALLET_ADDRESS_PATTERN)


def is_wallet_address(address: str) -> bool:
    """True iff ``address`` is a canonical (lowercase ``0x`` + 40 hex) wallet address."""
    return _ADDRESS.fullmatch(address) is not None

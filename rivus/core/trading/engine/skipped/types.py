"""Small value types and enums of ``rivus.core.trading.engine.skipped``."""

from __future__ import annotations

from enum import StrEnum


class SkippedItemKind(StrEnum):
    """Which engine path skipped the item; published verbatim in engine status."""

    WARMUP = "warmup"
    RECONCILE_GAP = "reconcile_gap"
    RESOLUTION_RECORD = "resolution_record"
    # A held market whose contract or result the venue does not give yet: the position stays.
    MARKET_UNSETTLED = "market_unsettled"
    WAL_REPLAY_LINE = "wal_replay_line"
    # A followed wallet whose positions activation A cannot be claimed yet
    # (item_id and instrument_id are the wallet); its default positions read is skipped.
    WALLET_POSITIONS_ACTIVATION = "wallet_positions_activation"
    # A held market in no followed wallet's post-activation rows after a
    # positions A was claimed while holding (item_id and instrument_id are the market).
    WALLET_POSITIONS_UNFOLLOWED = "wallet_positions_unfollowed"
    # D2 r4 (N1): a share-target reduction (a copier's exit of only the shares it copied) below
    # the venue minimum: never widened into unrelated shares, so it cannot be placed; retried
    # every tick (item_id and instrument_id are the market). Not entry-blocking.
    COPIED_EXIT_BELOW_VENUE_MIN = "copied_exit_below_venue_min"
    # Stored daily bars for one instrument are behind or stopped (delisted / renamed / late):
    # healthy instruments keep receiving bars while this symbol is left out and named on the page.
    STALE_MARKET_DATA = "stale_market_data"

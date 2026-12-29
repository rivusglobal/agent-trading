"""Constants for the stored NBA season schedule."""

from enum import StrEnum

# Durable-store key of one season's schedule: the single owner every reader and the writer share.
NBA_SCHEDULE_KEY_PREFIX = "nba/schedule"

NBA_SCHEDULE_ET_ZONE = "America/New_York"


class NbaGameStatus(StrEnum):
    """NBA CDN ``gameStatus`` (1 / 2 / 3)."""

    SCHEDULED = "scheduled"
    IN_PROGRESS = "in_progress"
    FINAL = "final"


# CDN gameStatus integer -> status.
NBA_CDN_STATUS_BY_CODE = {
    1: NbaGameStatus.SCHEDULED,
    2: NbaGameStatus.IN_PROGRESS,
    3: NbaGameStatus.FINAL,
}


class NbaGameType(StrEnum):
    """Season segment, from the 3rd-5th chars of the 10-digit NBA game id (``00`` + 3 digits)."""

    PRESEASON = "preseason"
    REGULAR = "regular"
    ALL_STAR = "all_star"
    PLAYOFF = "playoff"
    PLAY_IN = "playin"  # the spelling the id-prefix map (and its readers) use
    CUP_FINAL = "cup_final"


def game_type_name_for_id(game_id: str, game_type_name: str | None) -> str:
    """The segment name. A slug must carry one. A 10-digit id's prefix is its segment."""
    if game_type_name:
        return str(game_type_name)
    prefix = game_id[:3]
    if len(game_id) == 10 and game_id.isdigit() and prefix in NBA_GAME_TYPE_BY_ID_PREFIX:
        return NBA_GAME_TYPE_BY_ID_PREFIX[prefix].value
    raise ValueError(f"NBA game {game_id!r} has no game_type")


# Game-id prefix (first 3 chars, e.g. "002") -> segment.
NBA_GAME_TYPE_BY_ID_PREFIX = {
    "001": NbaGameType.PRESEASON,
    "002": NbaGameType.REGULAR,
    "003": NbaGameType.ALL_STAR,
    "004": NbaGameType.PLAYOFF,
    "005": NbaGameType.PLAY_IN,
    "006": NbaGameType.CUP_FINAL,
}

# Segment name (``NbaGameType`` value) -> game-id prefix: the inverse of the map above, and the
# one place a game type NAME becomes a discoverable id prefix. Every reader that turns a configured
# game type into a prefix (the backtest universe filter, the live feed's `nba_feed_game_types`)
# resolves it here rather than keeping a second, shorter list.
NBA_ID_PREFIX_BY_GAME_TYPE = {t.value: prefix for prefix, t in NBA_GAME_TYPE_BY_ID_PREFIX.items()}

"""The NBA game id is the venue event slug: away, home, and the Eastern date.

That triple is unique (those two teams play at most once on that date) and it is
already how the venue names the contract, ``nba-{away}-{home}-{YYYY-MM-DD}``.
The scoreboard event id is only the handle on the summary URL. It is not the instrument.
"""

from __future__ import annotations

import re

_SLUG = re.compile(
    r"nba-(?P<away>[a-z]{2,5})-(?P<home>[a-z]{2,5})-(?P<date>[0-9]{4}-[0-9]{2}-[0-9]{2})"
)


def _compose(away: str, home: str, et_date: str) -> str:
    return f"nba-{away.strip().lower()}-{home.strip().lower()}-{et_date}"


def game_slug(away: str, home: str, et_date: str) -> str:
    """``nba-<away>-<home>-<ET date as YYYY-MM-DD>``, lower-cased."""
    slug = _compose(away, home, et_date)
    if _SLUG.fullmatch(slug) is None:
        raise ValueError(f"not an NBA game slug: {slug!r}")
    return slug


def forms_game_slug(away: str, home: str, et_date: str) -> bool:
    """True when ``game_slug(away, home, et_date)`` would not raise."""
    return _SLUG.fullmatch(_compose(away, home, et_date)) is not None


def is_game_slug(value: str) -> bool:
    return _SLUG.fullmatch(value) is not None


def parse_game_slug(slug: str) -> tuple[str, str, str]:
    """``(away, home, et_date)`` in NBA tricodes, uppercased."""
    match = _SLUG.fullmatch(slug)
    if match is None:
        raise ValueError(f"not an NBA game slug: {slug!r}")
    return match["away"].upper(), match["home"].upper(), match["date"]

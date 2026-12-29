"""Constants of ``rivus.adapters.polymarket.game_markets``."""

from __future__ import annotations

from datetime import timedelta
from typing import Final

from rivus.core.prediction_markets.game_market.constant import GAMMA_HOST

VENUE_HOST: Final[str] = "site.api.espn.com"


VENUE_SPORTS_BASE_URL: Final[str] = f"https://{VENUE_HOST}/apis/site/v2/sports"


# The only hosts a fetch may go to (with ``constant.FETCH_ALLOWED_SCHEMES``).
FETCH_ALLOWED_HOSTS: Final[frozenset[str]] = frozenset({GAMMA_HOST, VENUE_HOST})


# The unavailable-day streak breaker, applied to ESPN scoreboard days: after this many consecutive
# unavailable days the rest of the window is marked unavailable with no request.
VENUE_UNAVAILABLE_DAY_BREAKER: Final[int] = 5


# A Polymarket-only (tennis) game is retired once its kickoff is this far past, closed or not: a
# postponed or never-started match stays open on Gamma and would otherwise be tracked forever. A
# match lasts hours, so a day past Gamma's ``gameStartTime`` is no longer a live game.
VENUE_ONLY_STALE_AFTER_KICKOFF: Final[timedelta] = timedelta(hours=24)


# The most games one Polymarket-only league may track at once, in days of its ``max_games_per_day``
# (the pre-game window plus the stale window span at most this many slug dates). Past it the feed
# raises rather than grow without bound.
VENUE_ONLY_MAX_TRACKED_DAYS: Final[int] = 3

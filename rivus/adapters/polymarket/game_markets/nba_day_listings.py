"""The ET-day Gamma listings fetched so far in ONE job (a slate of N games lists each day once).

``nba_game_event_resolver.resolve_game_event`` reads the listing of the game's ET day. A closure
materializer resolves a whole slate, so it installs one ``NbaDayListings`` for its run (see
``ACTIVE_DAY_LISTINGS``); every game of a day then shares one listing. Only a listing that was
fetched in full is kept, so a failed page is asked again, and ``on_request`` is called before every
page request (the job's request governor charges it).
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Callable

GammaGet = Callable[[str, dict], object]


class NbaDayListings:
    def __init__(
        self,
        fetch_day: Callable[[str, GammaGet], tuple[dict, ...]],
        on_request: Callable[[], None],
    ) -> None:
        self._fetch_day = fetch_day
        self._on_request = on_request
        self._by_date: dict[str, tuple[dict, ...]] = {}

    def events(self, et_date: str, gamma_get: GammaGet) -> tuple[dict, ...]:
        if et_date not in self._by_date:

            def charged_get(path: str, params: dict) -> object:
                self._on_request()
                return gamma_get(path, params)

            self._by_date[et_date] = self._fetch_day(et_date, charged_get)
        return self._by_date[et_date]


ACTIVE_DAY_LISTINGS: ContextVar[NbaDayListings | None] = ContextVar(
    "ACTIVE_DAY_LISTINGS", default=None
)

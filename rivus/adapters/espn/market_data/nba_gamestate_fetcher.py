"""ESPN NBA play-by-play: the stored input of the NBA bars, fetched like every other client's data.

``EspnNbaGamestateClient.write_finished_plays`` is the one fetch-and-store of a finished game's real
ESPN event times. Nothing here synthesizes a time: a game that is not finished, or that ESPN does
not list, or whose play list ESPN's data refuses to store (a refusal or a wallclock gap), is
EMPTY (NOT_YET while unfinished) for that game alone and is asked again on the next call.
A transport error is FAILED for that game alone.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Iterator, Sequence

import requests

from rivus.adapters.espn.market_data.constant import ESPN_MIN_REQUEST_INTERVAL_SECONDS
from rivus.adapters.espn.market_data.errors import EspnRequestError
from rivus.adapters.espn.market_data.nba_gamestate_client import (
    EspnNbaGamestateClient,
    NbaGameNotOnScoreboardError,
)
from rivus.adapters.polymarket.discovery.nba_universe_filter import NBA_INSTRUMENT_PREFIX
from rivus.adapters.polymarket.game_markets.nba_pbp_cache import pbp_cache_key
from rivus.adapters.polymarket.game_markets.nba_pbp_errors import (
    NbaPbpRefusedError,
    NbaRealTimeUnavailableError,
)
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.bar_stamp import content_version_id
from rivus.core.market_data.bars.ensure.constant import CLIENT_VENUE_NBA_GAMESTATE
from rivus.core.market_data.bars.ensure.fetcher import Dataset
from rivus.core.market_data.bars.ensure.outcome import (
    Outcome,
    OutcomeStatus,
    fetch_failed_outcome,
)
from rivus.core.market_data.bars.ensure.vendor_text import clean_vendor_text
from rivus.core.market_data.paths import get_storage_backend
from rivus.core.prediction_markets.game_market.nba_slug import is_game_slug


def _slug(request: BarEnsureRequest) -> str:
    return request.instrument_id.removeprefix(NBA_INSTRUMENT_PREFIX)


class EspnNbaGamestateFetcher:
    # An unfinished game finishes later: an empty result is never remembered.
    dataset = Dataset(CLIENT_VENUE_NBA_GAMESTATE, lag_guarded=False, remembers_empty=False)

    @staticmethod
    def _stored_result(
        request: BarEnsureRequest, status: OutcomeStatus, fetched_at: datetime | None, detail: str
    ) -> Outcome:
        blob = get_storage_backend().read_bytes(pbp_cache_key(_slug(request)))
        return Outcome(request, status, content_version_id(blob), fetched_at, detail)

    def find_stored(self, request: BarEnsureRequest) -> Outcome | None:
        if not is_game_slug(_slug(request)):
            return None
        if not get_storage_backend().exists(pbp_cache_key(_slug(request))):
            return None
        return self._stored_result(request, OutcomeStatus.PRESENT, None, "stored object")

    def fetch_and_store(
        self, batch: Sequence[BarEnsureRequest], as_of: datetime
    ) -> Iterator[Outcome]:
        for position, request in enumerate(batch):
            if position:
                time.sleep(ESPN_MIN_REQUEST_INTERVAL_SECONDS)
            yield self._fetch_one(request, as_of)

    def _fetch_one(self, request: BarEnsureRequest, as_of: datetime) -> Outcome:
        slug = _slug(request)
        if not is_game_slug(slug):
            return Outcome(
                request,
                OutcomeStatus.EMPTY,
                None,
                as_of,
                f"{clean_vendor_text(slug)} is not an NBA game slug",
            )
        try:
            written = EspnNbaGamestateClient.write_finished_plays(slug)
        except (requests.RequestException, EspnRequestError) as exc:
            return fetch_failed_outcome(request, as_of, exc)
        except (
            NbaGameNotOnScoreboardError,
            NbaRealTimeUnavailableError,
            NbaPbpRefusedError,
        ) as exc:
            return Outcome(
                request,
                OutcomeStatus.EMPTY,
                None,
                as_of,
                clean_vendor_text(str(exc)),
            )
        if not written:
            return Outcome(request, OutcomeStatus.NOT_YET, None, as_of, f"{slug} is not finished")
        return self._stored_result(request, OutcomeStatus.FETCHED, as_of, "fetched")

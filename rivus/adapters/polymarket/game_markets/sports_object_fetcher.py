"""Sports game objects (bars, ESPN play rows): produce the missing games in the trusted parent.

Games are produced one at a time so the shared deadline can stop between them; later games are
FETCH_FAILED and a next resolve resumes.
Games already written stay stored.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Callable, Iterable, Sequence

import requests

from rivus.adapters.espn.errors import EspnNflFetchError
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import slug_day
from rivus.adapters.polymarket.game_markets.sports_bar_types import (
    SportsBarDropReason,
    SportsBarIngestResult,
)
from rivus.adapters.polymarket.game_markets.sports_ensure_types import SportsObjectSpec
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.deadline import EnsureDeadline
from rivus.core.market_data.bars.ensure.fetcher import Dataset
from rivus.core.market_data.bars.ensure.outcome import (
    Outcome,
    OutcomeStatus,
    fetch_failed_outcome,
)
from rivus.core.market_data.bars.ensure.stored_objects import (
    stamp_stored_objects,
    stored_objects_outcome,
)
from rivus.core.market_data.bars.ensure.vendor_text import clean_vendor_text
from rivus.core.market_data.closure.object import is_object_filename, source_prefix
from rivus.core.market_data.closure.types import ClosureObjectRequirement, SkipCause
from rivus.core.prediction_markets.data.errors import DataApiRetriesExhaustedError
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.game_slug_league import (
    game_slug,
    is_line_market_slug,
    league_of_slug,
)

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend

# One game's ingest: the single slug's own result (produced, or one typed drop).
SportsProduce = Callable[[str], SportsBarIngestResult]

# Failures of the API itself: a later run asks again (FAILED), never a "no data" verdict.
_TRANSPORT_ERRORS = (
    requests.RequestException,
    EspnNflFetchError,
    GameMarketFetchError,
    DataApiRetriesExhaustedError,
)
# Drops that may change on a later resolve (the game finishes, ESPN lists its plays, the market
# is listed): SOURCE_EMPTY but not remembered as a negative result.
_RETRIED_DROPS = (
    SportsBarDropReason.NOT_FINAL,
    SportsBarDropReason.NO_PLAYS,
    SportsBarDropReason.SPEC_UNRESOLVED,
    SportsBarDropReason.NOT_CLOSED,
    SportsBarDropReason.NO_WINNER_MARKET,
)


def game_date_outside_window(request: BarEnsureRequest, game_date: date) -> str | None:
    """Why ``game_date`` cannot be served by ``request``, else ``None`` (one day of slack for the
    UTC spill of an evening game)."""
    if request.window_start.date() - timedelta(days=1) <= game_date <= request.window_end.date():
        return None
    return (
        f"game date {game_date.isoformat()} is outside the requested window "
        f"[{request.window_start.isoformat()}, {request.window_end.isoformat()})"
    )


class SportsObjectFetcher:
    def __init__(
        self,
        spec: SportsObjectSpec,
        backend: "StorageBackend",
        produce: SportsProduce,
        deadline: EnsureDeadline,
    ) -> None:
        self.dataset = Dataset(
            spec.client, lag_guarded=True, remembers_empty=True, empty_version=spec.empty_version
        )
        self._kind = spec.kind
        self._source = spec.source
        self._backend = backend
        self._produce = produce
        self._deadline = deadline

    def _requirement(self, request: BarEnsureRequest) -> ClosureObjectRequirement:
        return ClosureObjectRequirement(self._kind, request.instrument_id, request.frequency)

    def _keys(self, request: BarEnsureRequest) -> list[str]:
        requirement = self._requirement(request)
        return sorted(
            key
            for key in self._backend.list_keys(source_prefix(requirement))
            if is_object_filename(requirement, key.rsplit("/", 1)[-1])
        )

    def find_stored(self, request: BarEnsureRequest) -> Outcome | None:
        keys = self._keys(request)
        return stored_objects_outcome(self._backend, request, keys) if keys else None

    @staticmethod
    def _unservable_reason(request: BarEnsureRequest, slug: str) -> str | None:
        """Why the ingest cannot serve ``request``, else ``None``."""
        table_frequency = league_of_slug(slug).bar_frequency.value
        if is_line_market_slug(slug):
            return (
                "line market bars are produced by sports-line-bars (manual ingest only), "
                "not fetched on demand"
            )
        if request.frequency != table_frequency:
            return (
                f"the league table produces {table_frequency} objects only, not {request.frequency}"
            )
        return game_date_outside_window(request, slug_day(slug))

    def fetch_and_store(
        self, batch: Sequence[BarEnsureRequest], as_of: datetime
    ) -> Iterable[Outcome]:
        return (self._ensure_one(request, as_of) for request in batch)

    def _ensure_one(self, request: BarEnsureRequest, as_of: datetime) -> Outcome:
        slug = game_slug(request.instrument_id)
        unservable = self._unservable_reason(request, slug)
        if unservable is not None:
            return Outcome(request, OutcomeStatus.EMPTY, None, as_of, unservable)
        if self._deadline.expired():
            return Outcome(
                request,
                OutcomeStatus.FAILED,
                None,
                as_of,
                "deadline",
                skip_cause=SkipCause.FETCH_FAILED,
            )
        try:
            result = self._produce(slug)
        except _TRANSPORT_ERRORS as exc:
            return fetch_failed_outcome(request, as_of, exc)
        if slug in result.produced_slugs:
            return self._stamp_produced(request, as_of)
        drops = [drop for drop in result.dropped if drop.slug == slug]
        if len(drops) != 1:
            raise RuntimeError(
                f"the ingest reported {slug!r} neither produced nor dropped exactly once: {drops}"
            )
        drop = drops[0]
        shown = f"{drop.reason.value}: {drop.detail}"
        if drop.reason is SportsBarDropReason.ESPN_DAY_UNAVAILABLE:
            return fetch_failed_outcome(request, as_of, RuntimeError(shown))
        status = OutcomeStatus.NOT_YET if drop.reason in _RETRIED_DROPS else OutcomeStatus.EMPTY
        return Outcome(request, status, None, as_of, clean_vendor_text(shown))

    def _stamp_produced(self, request: BarEnsureRequest, as_of: datetime) -> Outcome:
        keys = self._keys(request)
        if not keys:
            raise RuntimeError(
                f"the ingest reported {request.instrument_id} produced but no {self._kind.value} "
                "object exists for it"
            )
        return stamp_stored_objects(self._backend, request, keys, self._source, as_of)


# The connection and timeout failures a ``requests`` call raises; installed as the framework's
# HTTP transport error types.
REQUESTS_TRANSPORT_ERRORS: tuple[type[Exception], ...] = (
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
)


def requests_http_status(cause: BaseException) -> int | None:
    """The HTTP status a ``requests`` error carries; installed as ``vendor_text``'s reader."""
    if isinstance(cause, requests.HTTPError) and cause.response is not None:
        return int(cause.response.status_code)
    return None

"""NBA per-game bars: produce the missing games in the trusted parent with the ingest job's code."""

from __future__ import annotations

import logging
import time
from datetime import date, datetime
from typing import TYPE_CHECKING, Callable, Iterable, Sequence

import requests

from rivus.adapters.polymarket.discovery.nba_universe_filter import (
    NBA_BAR_KEY_PREFIX,
    NBA_INSTRUMENT_PREFIX,
)
from rivus.adapters.polymarket.game_markets.nba_bar_ingest_result import NbaBarIngestResult
from rivus.adapters.polymarket.game_markets.nba_game_fee_capture import NbaGameFeeScheduleError
from rivus.adapters.polymarket.game_markets.nba_types import NbaBarIngestRequest
from rivus.adapters.polymarket.game_markets.sports_object_fetcher import game_date_outside_window
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.bar_stamp_store import (
    read_honoured_sentinel,
    write_empty_sentinel,
)
from rivus.core.market_data.bars.ensure.constant import (
    CLIENT_VENUE_NBA,
    CLIENT_VENUE_NBA_GAMESTATE,
    NBA_BARS_SOURCE,
    NBA_INGEST_CLAIM_PK,
    NBA_INGEST_CLAIM_POLL_SECONDS,
)
from rivus.core.market_data.bars.ensure.fetcher import Dataset
from rivus.core.market_data.bars.ensure.outcome import (
    Outcome,
    OutcomeStatus,
    circuit_open_outcome,
    fetch_failed_outcome,
)
from rivus.core.market_data.bars.ensure.stored_objects import (
    stamp_stored_objects,
    stored_objects_outcome,
)
from rivus.core.market_data.bars.ensure.vendor_text import clean_vendor_text, transport_label
from rivus.core.market_data.bars.period import frequency_to_seconds
from rivus.core.market_data.closure.constant import ENSURE_CONSECUTIVE_FETCH_FAILURE_LIMIT
from rivus.core.market_data.constant import (
    NBA_DROP_LOG_MAX_CHARS,
    NBA_INGEST_GAME_TYPE_VALUES,
    NbaBarDropReason,
)
from rivus.core.market_data.fetch.coalescer import (
    ClaimOutcome,
    FetchClaimUnavailableError,
    fetch_claim,
)
from rivus.core.prediction_markets.data.constant import GameMarketSkipReason
from rivus.core.prediction_markets.data.errors import DataApiRetriesExhaustedError
from rivus.core.prediction_markets.data.nba_game_date import et_game_date
from rivus.core.prediction_markets.data.nba_schedule_constant import NbaGameType
from rivus.core.prediction_markets.game_market.nba_bar_file_span import (
    nba_game_spans,
    nba_span_inside_window,
)

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend

logger = logging.getLogger(__name__)

_GAME_TYPES = tuple(NbaGameType(value) for value in NBA_INGEST_GAME_TYPE_VALUES)

# Market-resolution skips that mean "the API failed", not "Polymarket has no such market".
_TRANSPORT_SKIP_REASONS = (
    GameMarketSkipReason.EVENT_FETCH_ERROR,
    GameMarketSkipReason.CLOB_MARKET_ERROR,
)
# The trade-tape stage reports a failed fetch as ``f"{type(exc).__name__}: {exc}"`` for exactly
# these exception types (polymarket_nba_trade_fetch._fetch_one), so the class-name prefix is the
# marker.
_REQUEST_EXCEPTION_TYPES: tuple[type[BaseException], ...] = tuple(
    c
    for c in vars(requests.exceptions).values()
    if isinstance(c, type) and issubclass(c, requests.RequestException)
)
_TRANSPORT_EXCEPTION_TYPES: tuple[type[BaseException], ...] = (
    DataApiRetriesExhaustedError,
) + _REQUEST_EXCEPTION_TYPES
_TRANSPORT_TAPE_PREFIXES = tuple(
    f"tape fetch failed: {cls.__name__}:" for cls in _TRANSPORT_EXCEPTION_TYPES
)

_NO_PRICE_HISTORY = "no Polymarket trades for any of"
# Drops that depend on the game's PBP input being stored (ensured first, ``Dataset.inputs``): not
# a verdict about the source.
_INPUT_PENDING_DROPS = (
    NbaBarDropReason.MISSING_PBP,
    NbaBarDropReason.REAL_TIME_UNAVAILABLE,
)

IngestRun = Callable[[NbaBarIngestRequest], NbaBarIngestResult]


def _slug(request: BarEnsureRequest) -> str:
    return request.instrument_id.removeprefix(NBA_INSTRUMENT_PREFIX)


def is_transport_drop_detail(detail: str) -> bool:
    """True when an ingest drop's detail says an API call failed rather than the source being
    empty."""
    if any(
        f"tape fetch failed: market unresolved: {reason.value}" in detail
        for reason in _TRANSPORT_SKIP_REASONS
    ):
        return True
    return any(prefix in detail for prefix in _TRANSPORT_TAPE_PREFIXES)


class NbaBarFetcher:
    """``ingest`` is the ingest job's library entry (``run_nba_bar_ingest``): ESPN scoreboard,
    Polymarket trade tapes, the producer, denylist and quality rules, all unchanged."""

    # A game missing only because another job has not produced its inputs yet (``input_pending``)
    # is re-asked next call.
    dataset = Dataset(
        CLIENT_VENUE_NBA,
        lag_guarded=True,
        remembers_empty=True,
        inputs=(CLIENT_VENUE_NBA_GAMESTATE,),
    )

    def __init__(self, backend: "StorageBackend", ingest: IngestRun) -> None:
        self._backend = backend
        self._ingest = ingest

    def _game_keys(self, slug: str, frequency: str) -> list[str]:
        return sorted(
            key
            for key in self._backend.list_keys(f"{NBA_BAR_KEY_PREFIX}{slug}_")
            if slug in nba_game_spans([key], frequency)
        )

    def find_stored(self, request: BarEnsureRequest) -> Outcome | None:
        slug = _slug(request)
        keys = self._game_keys(slug, request.frequency)
        if not keys:
            return None
        span = nba_game_spans(keys, request.frequency)[slug]
        if not nba_span_inside_window(span, request.window_start, request.window_end):
            return None
        return stored_objects_outcome(self._backend, request, keys)

    @staticmethod
    def _unservable_reason(request: BarEnsureRequest) -> str | None:
        """Why the ingest cannot serve ``request``, else ``None``.

        The game's Eastern date must lie in the request's own window, which bounds the date span
        an ingest call can reach.
        """
        return game_date_outside_window(request, date.fromisoformat(et_game_date(_slug(request))))

    def fetch_and_store(
        self, batch: Sequence[BarEnsureRequest], as_of: datetime
    ) -> Iterable[Outcome]:
        results: dict[BarEnsureRequest, Outcome] = {}
        servable: list[BarEnsureRequest] = []
        for request in batch:
            unservable = self._unservable_reason(request)
            if unservable is None:
                servable.append(request)
            else:
                results[request] = Outcome(request, OutcomeStatus.EMPTY, None, as_of, unservable)
        results.update(self._fetch_shared(servable, as_of))
        return tuple(results[request] for request in batch)

    def _fetch_shared(
        self, batch: Sequence[BarEnsureRequest], as_of: datetime
    ) -> dict[BarEnsureRequest, Outcome]:
        """Ingest one claimed game week at a time, taking the weeks no other job holds first.

        Jobs started together on an empty store (one campaign loop's evals) would otherwise each
        ingest the whole window. A claim expires, so a dead holder's week is taken over.
        """
        waiting: dict[str, list[BarEnsureRequest]] = {}
        for request in batch:
            week = date.fromisoformat(et_game_date(_slug(request))).isocalendar()
            claim_key = f"{request.frequency}:{week.year}-W{week.week:02d}"
            waiting.setdefault(claim_key, []).append(request)
        out: dict[BarEnsureRequest, Outcome] = {}
        no_fee: dict[BarEnsureRequest, NbaGameFeeScheduleError] = {}
        while waiting:
            held: dict[str, list[BarEnsureRequest]] = {}
            for claim_key, week_batch in waiting.items():
                with fetch_claim(NBA_INGEST_CLAIM_PK, claim_key) as claim:
                    if claim is ClaimOutcome.STORE_UNREACHABLE:
                        raise FetchClaimUnavailableError(
                            NBA_INGEST_CLAIM_PK, claim_key, "claim store unreachable"
                        )
                    if claim is ClaimOutcome.HELD_BY_PEER:
                        held[claim_key] = week_batch
                        continue
                    out.update(self._fetch_unresolved(week_batch, as_of, no_fee))
            if len(held) == len(waiting):
                time.sleep(NBA_INGEST_CLAIM_POLL_SECONDS)
            waiting = held
        # The ingest fails when none of its games has a fee schedule: that stays true of the whole
        # batch, never of one week of it.
        if no_fee and len(no_fee) == len(batch):
            raise next(iter(no_fee.values()))
        out.update({r: fetch_failed_outcome(r, as_of, exc) for r, exc in no_fee.items()})
        return out

    def _fetch_unresolved(
        self,
        batch: Sequence[BarEnsureRequest],
        as_of: datetime,
        no_fee: dict[BarEnsureRequest, NbaGameFeeScheduleError],
    ) -> dict[BarEnsureRequest, Outcome]:
        """``batch`` under its claim: what a peer stored while this job waited is not re-asked."""
        out: dict[BarEnsureRequest, Outcome] = {}
        missing: list[BarEnsureRequest] = []
        for request in batch:
            stored = self.find_stored(request)
            if stored is not None:
                out[request] = stored
                continue
            sentinel = read_honoured_sentinel(
                self._backend, request, as_of, self.dataset.empty_version
            )
            if sentinel is None:
                missing.append(request)
            else:
                out[request] = Outcome(request, OutcomeStatus.EMPTY, None, as_of, sentinel.detail)
        try:
            fetched = self._fetch_all(missing, as_of)
        except NbaGameFeeScheduleError as exc:
            no_fee.update(dict.fromkeys(missing, exc))
            return out
        # Written before the claim is released, so a waiting job reads the verdict.
        for request, outcome in fetched.items():
            if outcome.status is OutcomeStatus.EMPTY:
                write_empty_sentinel(
                    self._backend,
                    request,
                    as_of,
                    clean_vendor_text(outcome.detail),
                    self.dataset.empty_version,
                )
        return out | fetched

    def _fetch_all(
        self, batch: Sequence[BarEnsureRequest], as_of: datetime
    ) -> dict[BarEnsureRequest, Outcome]:
        if not batch:
            return {}
        slugs = tuple(_slug(r) for r in batch)
        dates = [date.fromisoformat(et_game_date(slug)) for slug in slugs]
        ingest_request = NbaBarIngestRequest(
            min(dates), max(dates), _GAME_TYPES, slugs, frequency_to_seconds(batch[0].frequency)
        )
        try:
            result = self._ingest(ingest_request)
        except (requests.RequestException, DataApiRetriesExhaustedError) as exc:
            return self._transport_failed(batch, as_of, exc)
        except RuntimeError as exc:
            # The ingest's own "nothing priced" failure; every other RuntimeError is a real bug.
            # Bound once: Cython refuses an ``except`` name inside a nested scope.
            message = str(exc)
            if not message.startswith(_NO_PRICE_HISTORY):
                raise
            if is_transport_drop_detail(message):
                return self._transport_failed(batch, as_of, exc)
            detail = clean_vendor_text(message)
            return {r: Outcome(r, OutcomeStatus.EMPTY, None, as_of, detail) for r in batch}
        except LookupError as exc:
            if len(batch) > 1:
                # A batch where NO game is scheduled or priced raises: ask per game.
                return self._ask_per_game(batch, as_of)
            return {
                batch[0]: Outcome(
                    batch[0],
                    OutcomeStatus.EMPTY,
                    None,
                    as_of,
                    clean_vendor_text(str(exc)),
                )
            }
        produced = set(result.report.produced_game_ids)
        drops = {drop.game_id: drop for drop in result.report.dropped}
        out: dict[BarEnsureRequest, Outcome] = {}
        for request in batch:
            slug = _slug(request)
            if slug in produced:
                out[request] = self._stamp_produced(request, as_of)
                continue
            if slug not in drops:
                out[request] = Outcome(
                    request,
                    OutcomeStatus.EMPTY,
                    None,
                    as_of,
                    "the ingest neither produced nor dropped the game",
                )
                continue
            drop = drops[slug]
            if drop.reason is NbaBarDropReason.ALREADY_STORED:
                out[request] = self._kept_outcome(request, as_of, drop.detail)
                continue
            # the detail carries Gamma/API text: escaped and capped in every message built from it
            shown = f"{drop.reason.value}: {safe_log_text(drop.detail, NBA_DROP_LOG_MAX_CHARS)}"
            if drop.reason is NbaBarDropReason.FEE_FETCH_ERROR or is_transport_drop_detail(
                drop.detail
            ):
                out[request] = fetch_failed_outcome(request, as_of, RuntimeError(shown))
                continue
            pending = drop.reason in _INPUT_PENDING_DROPS
            status = OutcomeStatus.NOT_YET if pending else OutcomeStatus.EMPTY
            out[request] = Outcome(request, status, None, as_of, clean_vendor_text(shown))
        return out

    def _kept_outcome(self, request: BarEnsureRequest, as_of: datetime, detail: str) -> Outcome:
        """The game's stored bars; FAILED (never EMPTY) when only a sidecar blocks them."""
        keys = self._game_keys(_slug(request), request.frequency)
        if not keys:
            return fetch_failed_outcome(request, as_of, RuntimeError(clean_vendor_text(detail)))
        return stored_objects_outcome(self._backend, request, keys)

    def _transport_failed(
        self, batch: Sequence[BarEnsureRequest], as_of: datetime, cause: BaseException
    ) -> dict[BarEnsureRequest, Outcome]:
        """One game: FAILED. Several: the one batch call cannot say which game failed, so ask again
        one game at a time and keep what the others return."""
        if len(batch) == 1:
            return {batch[0]: fetch_failed_outcome(batch[0], as_of, cause)}
        logger.warning(
            "closure_object_ensure_retry_per_request",
            extra={"requested": len(batch), "cause": transport_label(cause)},
        )
        return self._ask_per_game(batch, as_of)

    def _ask_per_game(
        self, batch: Sequence[BarEnsureRequest], as_of: datetime
    ) -> dict[BarEnsureRequest, Outcome]:
        """Ask each game alone; after ``ENSURE_CONSECUTIVE_FETCH_FAILURE_LIMIT`` failures in a row
        the rest are FAILED without a call."""
        merged: dict[BarEnsureRequest, Outcome] = {}
        consecutive_failures = 0
        for request in batch:
            if consecutive_failures >= ENSURE_CONSECUTIVE_FETCH_FAILURE_LIMIT:
                merged[request] = circuit_open_outcome(request, as_of)
                continue
            try:
                merged.update(self._fetch_all([request], as_of))
            except NbaGameFeeScheduleError as exc:
                merged[request] = fetch_failed_outcome(request, as_of, exc)
            failed = merged[request].status is OutcomeStatus.FAILED
            consecutive_failures = consecutive_failures + 1 if failed else 0
        return merged

    def _stamp_produced(self, request: BarEnsureRequest, as_of: datetime) -> Outcome:
        keys = self._game_keys(_slug(request), request.frequency)
        if not keys:
            raise RuntimeError(
                f"the ingest reported {request.instrument_id} produced but no bar key exists for it"
            )
        return stamp_stored_objects(self._backend, request, keys, NBA_BARS_SOURCE, as_of)

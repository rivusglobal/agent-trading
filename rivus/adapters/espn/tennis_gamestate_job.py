"""FieldStore ingestion job for ESPN tennis game/set state.

Request vocabulary (``RequestKey.SOURCE_OWNED``, ``owned_scope=("atp", "wta")``):
- Empty ``instruments`` or a tour: Polymarket Gamma lists the tour's singles slugs over
  ``[start, end]``; each is joined to ESPN by surname and date.
- Explicit ``polymarket_sports:(atp|wta)-<p1>-<p2>-<YYYY-MM-DD>`` slugs.
- Anything else raises :class:`SourceCannotServeInstrumentError`.

Slugs dated before today (UTC) are backfilled from ``?dates=`` scoreboards: only a final state
is written, stamped when fetched and flagged ``tennis_is_backfill``. The scheduled daily run only
ever backfills: it plans tour requests, and a discovered slug dated today or later is skipped.
Live polling is the dedicated mode of an explicit slug dated today or later (30 s while a joined
match is in play, 60 s otherwise), bounded to ``ESPN_TENNIS_LIVE_MAX_RUNTIME_SECONDS`` so it
exits inside the pod deadline; it is not run by the scheduler.

:func:`run_espn_tennis_live_job` is the scheduled live mode (a cron container job, not the daily
ingestion): it discovers every ATP/WTA slug dated within a day of today from Gamma, resumes from
the stored series, and polls for at most ``ESPN_TENNIS_LIVE_WINDOW_SECONDS``, ending early once no
joined match is in play or about to start.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_TENNIS_GAMESTATE,
    ESPN_TENNIS_FEED_DELAY_S,
    ESPN_TENNIS_GAMESTATE_FIELD_NAMES,
    ESPN_TENNIS_IDLE_POLL_SECONDS,
    ESPN_TENNIS_IS_BACKFILL,
    ESPN_TENNIS_JOIN_DAY_TOLERANCE,
    ESPN_TENNIS_LIVE_DISCOVERY_DAYS,
    ESPN_TENNIS_LIVE_FLUSH_EVERY_POLLS,
    ESPN_TENNIS_LIVE_MAX_RUNTIME_SECONDS,
    ESPN_TENNIS_LIVE_POLL_SECONDS,
    ESPN_TENNIS_LIVE_START_HORIZON_SECONDS,
    ESPN_TENNIS_LIVE_WINDOW_SECONDS,
    ESPN_TENNIS_MAX_CONSECUTIVE_FETCH_FAILURES,
    ESPN_TENNIS_OWNED_SCOPE,
    ESPN_TENNIS_STATE_FIELD_NAMES,
    ESPN_TENNIS_STATUS,
)
from rivus.adapters.espn.tennis_gamestate_source import espn_tennis_gamestate_field_definitions
from rivus.adapters.espn.tennis_scoreboard import (
    TennisMatchState,
    TennisStatus,
    fetch_tennis_scoreboard,
    join_slug,
    state_values,
)
from rivus.adapters.kalshi.market_data.sports_matcher import parse_polymarket_tennis_slug
from rivus.adapters.kalshi.market_data.types import ParsedTennisSlug
from rivus.adapters.polymarket.game_markets.bounded_json_get import bounded_json_get
from rivus.adapters.polymarket.game_markets.memoized_json_get import memoized_json_get
from rivus.adapters.polymarket.game_markets.read_polymarket_only_game import (
    venue_only_game_window,
)
from rivus.adapters.polymarket.instrument_prefix import SPORTS_PREFIX
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.store import FieldStore
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    read_full_series,
    write_field_series,
)
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
    windowed_job_scope,
)
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_table import venue_only_league_spec

logger = logging.getLogger(__name__)

_STATUS_FIELD = ESPN_TENNIS_STATUS
_STATE_FIELDS = ESPN_TENNIS_STATE_FIELD_NAMES


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class EspnTennisGamestatePorts:
    get_json: JsonGet = bounded_json_get
    now: Callable[[], datetime] = _utc_now
    sleep: Callable[[float], None] = time.sleep


@dataclass(frozen=True)
class EspnTennisGamestateRunResult:
    targets_discovered: int
    instruments_written: tuple[str, ...]
    unjoined: tuple[str, ...]
    deferred_live: int
    observations_written: int
    polls: int
    dry_run: bool


def discover_tennis_slugs(
    instruments: Sequence[str], window: tuple[date, date], get_json: JsonGet
) -> tuple[tuple[ParsedTennisSlug, ...], frozenset[str]]:
    """The slugs of the request and the explicitly requested ones among them."""
    start, end = window
    if end < start:
        raise ValueError(f"espn tennis window end {end} precedes start {start}")
    tours: set[str] = set(ESPN_TENNIS_OWNED_SCOPE) if not instruments else set()
    chosen: dict[str, ParsedTennisSlug] = {}
    explicit: set[str] = set()
    for raw_id in sorted(set(instruments)):
        if raw_id in ESPN_TENNIS_OWNED_SCOPE:
            tours.add(raw_id)
            continue
        try:
            parsed = parse_polymarket_tennis_slug(raw_id)
        except ValueError as exc:
            raise SourceCannotServeInstrumentError(
                CLIENT_ESPN_TENNIS_GAMESTATE,
                raw_id,
                f"{CLIENT_ESPN_TENNIS_GAMESTATE} scope is strictly ATP/WTA singles",
            ) from exc
        chosen[parsed.slug] = parsed
        explicit.add(parsed.slug)
    for tour in sorted(tours):
        slugs, _ = venue_only_game_window(venue_only_league_spec(tour), start, end, get_json)
        for slug in slugs:
            chosen.setdefault(slug, parse_polymarket_tennis_slug(slug))
    return tuple(chosen[slug] for slug in sorted(chosen)), frozenset(explicit)


_Buffer = dict[tuple[str, str], list[FieldObservation]]


def _buffer_state(
    buffer: _Buffer,
    instrument_id: str,
    ts: datetime,
    match: TennisMatchState,
    extras: dict[str, float],
) -> int:
    values = {**state_values(match), **extras}
    for name, value in values.items():
        buffer.setdefault((instrument_id, name), []).append(
            FieldObservation(timestamp=ts, value=value)
        )
    return len(values)


def _flush(scope: FieldJobScope, buffer: _Buffer) -> None:
    for (instrument_id, name), observations in buffer.items():
        write_field_series(scope.store, instrument_id, name, observations, mode=scope.write_mode)
    buffer.clear()


def _write_state(
    scope: FieldJobScope,
    instrument_id: str,
    ts: datetime,
    match: TennisMatchState,
    extras: dict[str, float],
) -> int:
    buffer: _Buffer = {}
    count = _buffer_state(buffer, instrument_id, ts, match, extras)
    _flush(scope, buffer)
    return count


def _write_availability(
    scope: FieldJobScope,
    instrument_ids: Sequence[str],
    *,
    mark_empty_unavailable: bool = False,
) -> None:
    for instrument_id in instrument_ids:
        for name in ESPN_TENNIS_GAMESTATE_FIELD_NAMES:
            series = read_full_series(scope.store, instrument_id, name)
            if not series and not mark_empty_unavailable:
                continue
            write_availability(
                scope.catalog,
                AvailabilityWrite(
                    field_name=name,
                    instrument_id=instrument_id,
                    client=CLIENT_ESPN_TENNIS_GAMESTATE,
                    earliest_obs=series[0].timestamp.date() if series else None,
                    latest_obs=series[-1].timestamp.date() if series else None,
                    status=AvailabilityStatus.CACHED if series else AvailabilityStatus.UNAVAILABLE,
                    fetch_field_id=f"{CLIENT_ESPN_TENNIS_GAMESTATE}:{name}",
                ),
            )


def _is_final(scope: FieldJobScope, instrument_id: str) -> bool:
    """True when the stored status series already ends at a final (post-match) row."""
    series = read_full_series(scope.store, instrument_id, _STATUS_FIELD)
    return bool(series) and series[-1].value == float(TennisStatus.POST)


def _backfill(
    scope: FieldJobScope,
    targets: Sequence[ParsedTennisSlug],
    ports: EspnTennisGamestatePorts,
    get_json: JsonGet,
) -> tuple[list[str], list[str], int]:
    days = {
        (t.tour_code, t.match_date + timedelta(days=offset))
        for t in targets
        for offset in range(-ESPN_TENNIS_JOIN_DAY_TOLERANCE, ESPN_TENNIS_JOIN_DAY_TOLERANCE + 1)
    }
    board: dict[tuple[str, date], tuple[TennisMatchState, ...]] = {}
    for key in sorted(days):
        try:
            board[key] = fetch_tennis_scoreboard(key[0], key[1], get_json)
        except OSError as exc:
            logger.warning(
                "espn_tennis_backfill_day_unavailable",
                extra={"tour": key[0], "day": key[1].isoformat(), "error": type(exc).__name__},
            )
    written: list[str] = []
    unjoined: list[str] = []
    total = 0
    for target in targets:
        instrument_id = f"{SPORTS_PREFIX}{target.slug}"
        if _is_final(scope, instrument_id):
            continue
        candidates = [
            m
            for (tour, day), matches in board.items()
            if tour == target.tour_code
            and abs(day - target.match_date) <= timedelta(days=ESPN_TENNIS_JOIN_DAY_TOLERANCE)
            for m in matches
        ]
        by_competition = {m.competition_id: m for m in candidates}
        match = join_slug(target, list(by_competition.values()))
        if match is None or match.status is not TennisStatus.POST:
            unjoined.append(instrument_id)
            continue
        total += _write_state(
            scope, instrument_id, ports.now(), match, {ESPN_TENNIS_IS_BACKFILL: 1.0}
        )
        written.append(instrument_id)
    return written, unjoined, total


@dataclass(frozen=True)
class LivePollPlan:
    """How long one live run polls and what keeps it alive.

    ``start_horizon_seconds`` is how far ahead a joined pre-match start keeps the run polling;
    ``None`` keeps it polling until every joined match is final (the explicit-slug mode).
    """

    max_runtime_seconds: float
    start_horizon_seconds: float | None


EXPLICIT_SLUG_PLAN = LivePollPlan(ESPN_TENNIS_LIVE_MAX_RUNTIME_SECONDS, None)
SCHEDULED_LIVE_PLAN = LivePollPlan(
    ESPN_TENNIS_LIVE_WINDOW_SECONDS, ESPN_TENNIS_LIVE_START_HORIZON_SECONDS
)


def _signature(values: dict[str, float]) -> tuple[float | None, ...]:
    return tuple(None if math.isnan(values[name]) else values[name] for name in _STATE_FIELDS)


def _stored_signature(scope: FieldJobScope, instrument_id: str) -> tuple[float | None, ...] | None:
    """The newest stored value of every state field, or ``None`` when any field is unwritten."""
    tails = [read_full_series(scope.store, instrument_id, name) for name in _STATE_FIELDS]
    if not all(tails):
        return None
    return tuple(None if math.isnan(t[-1].value) else t[-1].value for t in tails)


def _keeps_polling(match: TennisMatchState, now: datetime, plan: LivePollPlan) -> bool:
    if match.status is TennisStatus.POST:
        return False
    if match.status is TennisStatus.IN or plan.start_horizon_seconds is None:
        return True
    return (match.start_utc - now).total_seconds() <= plan.start_horizon_seconds


class _LiveRun:
    """The mutable state of one live run: what was last seen and the writes not yet flushed."""

    def __init__(self, scope: FieldJobScope, live: Sequence[ParsedTennisSlug]) -> None:
        self.scope = scope
        self.live = live
        self.last_signature = {
            _instrument_id(t): _stored_signature(scope, _instrument_id(t)) for t in live
        }
        self.last_poll: dict[str, datetime] = {}
        self.joined: set[str] = set()
        self.finished: set[str] = set()
        self.never_joined = {_instrument_id(t) for t in live}
        self.buffer: _Buffer = {}
        self.written = 0

    def observe(
        self,
        boards: dict[str, tuple[TennisMatchState, ...]],
        observed_at: datetime,
        plan: LivePollPlan,
    ) -> tuple[bool, bool]:
        """Buffer every changed state; return whether any match keeps the run going / is in play."""
        pending = any_live = False
        for target in self.live:
            instrument_id = _instrument_id(target)
            if instrument_id in self.finished:
                continue
            match = join_slug(target, boards[target.tour_code])
            if match is None:
                continue
            self.never_joined.discard(instrument_id)
            self.joined.add(instrument_id)
            signature = _signature(state_values(match))
            if self.last_signature[instrument_id] != signature:
                extras = {ESPN_TENNIS_IS_BACKFILL: 0.0}
                if instrument_id in self.last_poll:
                    delay = (observed_at - self.last_poll[instrument_id]).total_seconds()
                    extras[ESPN_TENNIS_FEED_DELAY_S] = delay
                self.written += _buffer_state(
                    self.buffer, instrument_id, observed_at, match, extras
                )
                self.last_signature[instrument_id] = signature
            self.last_poll[instrument_id] = observed_at
            if match.status is TennisStatus.POST:
                self.finished.add(instrument_id)
            pending = pending or _keeps_polling(match, observed_at, plan)
            any_live = any_live or match.status is TennisStatus.IN
        return pending, any_live

    def close(self) -> None:
        _flush(self.scope, self.buffer)
        _write_availability(
            self.scope, sorted(self.joined - self.finished), mark_empty_unavailable=False
        )
        _write_availability(
            self.scope, sorted(self.joined & self.finished), mark_empty_unavailable=True
        )


def _instrument_id(target: ParsedTennisSlug) -> str:
    return f"{SPORTS_PREFIX}{target.slug}"


def _live_poll(
    scope: FieldJobScope,
    targets: Sequence[ParsedTennisSlug],
    ports: EspnTennisGamestatePorts,
    plan: LivePollPlan,
) -> tuple[list[str], list[str], int, int]:
    live = [t for t in targets if not _is_final(scope, _instrument_id(t))]
    deadline = ports.now() + timedelta(seconds=plan.max_runtime_seconds)
    tours = sorted({t.tour_code for t in live})
    run = _LiveRun(scope, live)
    polls = failures = 0
    try:
        while tours:
            observed_at = ports.now()
            polls += 1
            pending = any_live = False
            try:
                boards = {
                    tour: fetch_tennis_scoreboard(tour, None, ports.get_json) for tour in tours
                }
            except OSError as exc:
                failures += 1
                if failures >= ESPN_TENNIS_MAX_CONSECUTIVE_FETCH_FAILURES:
                    raise
                logger.warning(
                    "espn_tennis_poll_fetch_failed",
                    extra={"consecutive": failures, "error": type(exc).__name__},
                )
                pending = True
            else:
                failures = 0
                pending, any_live = run.observe(boards, observed_at, plan)
            if polls % ESPN_TENNIS_LIVE_FLUSH_EVERY_POLLS == 0:
                _flush(scope, run.buffer)
            remaining = (deadline - ports.now()).total_seconds()
            if not pending or remaining <= 0:
                break
            interval = ESPN_TENNIS_LIVE_POLL_SECONDS if any_live else ESPN_TENNIS_IDLE_POLL_SECONDS
            ports.sleep(min(interval, remaining))
    finally:
        run.close()
    return sorted(run.joined), sorted(run.never_joined), run.written, polls


def run_espn_tennis_gamestate_job(
    *,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: EspnTennisGamestatePorts | None = None,
) -> EspnTennisGamestateRunResult:
    """Backfill finished slugs and live-poll today's over ``scope``."""
    resolved = ports or EspnTennisGamestatePorts()
    get_json = memoized_json_get(resolved.get_json)
    targets, explicit = discover_tennis_slugs(scope.instruments, (scope.start, scope.end), get_json)
    if dry_run:
        done: dict[str, object] = {
            "event": "espn_tennis_gamestate_dry_run",
            "client": CLIENT_ESPN_TENNIS_GAMESTATE,
            "targets": len(targets),
            "writes": 0,
        }
        logger.info("espn_tennis_gamestate_dry_run", extra=done)
        if events is not None:
            events.append(done)
        return EspnTennisGamestateRunResult(len(targets), (), (), 0, 0, 0, True)

    register_definitions(scope.catalog, list(espn_tennis_gamestate_field_definitions()))
    today = resolved.now().date()
    past = [t for t in targets if t.match_date < today]
    current = [t for t in targets if t.match_date >= today and t.slug in explicit]
    deferred_live = sum(1 for t in targets if t.match_date >= today) - len(current)
    written: list[str] = []
    unjoined: list[str] = []
    total = polls = 0
    if past:
        w, u, n = _backfill(scope, past, resolved, get_json)
        _write_availability(scope, w, mark_empty_unavailable=True)
        written += w
        unjoined += u
        total += n
    if current:
        w, u, n, polls = _live_poll(scope, current, resolved, EXPLICIT_SLUG_PLAN)
        written += w
        unjoined += u
        total += n
    done = {
        "event": "espn_tennis_gamestate_job_done",
        "client": CLIENT_ESPN_TENNIS_GAMESTATE,
        "targets": len(targets),
        "instruments_written": len(written),
        "unjoined": len(unjoined),
        "deferred_live": deferred_live,
        "observations_written": total,
        "polls": polls,
    }
    logger.info("espn_tennis_gamestate_job_done", extra=done)
    if events is not None:
        events.append(done)
    return EspnTennisGamestateRunResult(
        len(targets), tuple(written), tuple(unjoined), deferred_live, total, polls, False
    )


def run_espn_tennis_live_job(
    *,
    store: FieldStore,
    catalog: FieldCatalogStore,
    ports: EspnTennisGamestatePorts | None = None,
    plan: LivePollPlan = SCHEDULED_LIVE_PLAN,
) -> EspnTennisGamestateRunResult:
    """One scheduled live run: every ATP/WTA slug within a day of today, polled for ``plan``.

    Each run resumes from the stored series (a state already stored is not rewritten; a slug whose
    status is final is skipped), so successive runs of the cron job continue one another.
    """
    resolved = ports or EspnTennisGamestatePorts()
    today = resolved.now().date()
    margin = timedelta(days=ESPN_TENNIS_LIVE_DISCOVERY_DAYS)
    scope = FieldJobScope(
        store=store, catalog=catalog, instruments=[], start=today - margin, end=today + margin
    )
    targets, _ = discover_tennis_slugs(
        (), (scope.start, scope.end), memoized_json_get(resolved.get_json)
    )
    register_definitions(catalog, list(espn_tennis_gamestate_field_definitions()))
    written, unjoined, total, polls = _live_poll(scope, targets, resolved, plan)
    done: dict[str, object] = {
        "event": "espn_tennis_live_job_done",
        "client": CLIENT_ESPN_TENNIS_GAMESTATE,
        "targets": len(targets),
        "instruments_written": len(written),
        "unjoined": len(unjoined),
        "observations_written": total,
        "polls": polls,
    }
    logger.info("espn_tennis_live_job_done", extra=done)
    return EspnTennisGamestateRunResult(
        len(targets), tuple(written), tuple(unjoined), 0, total, polls, False
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """``IngestionSource`` runner entrypoint for ``espn_tennis_gamestate``."""
    scope = windowed_job_scope(
        CLIENT_ESPN_TENNIS_GAMESTATE, request, ctx, write_mode=ctx.write_mode
    )
    result = run_espn_tennis_gamestate_job(scope=scope, dry_run=ctx.dry_run, events=ctx.events)
    if result.dry_run:
        return IngestionOutcome(
            client=CLIENT_ESPN_TENNIS_GAMESTATE,
            field_names=ESPN_TENNIS_GAMESTATE_FIELD_NAMES,
            instruments_ingested=(),
            observations_written=0,
        )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_ESPN_TENNIS_GAMESTATE,
        field_names=ESPN_TENNIS_GAMESTATE_FIELD_NAMES,
        instruments=result.instruments_written,
    )

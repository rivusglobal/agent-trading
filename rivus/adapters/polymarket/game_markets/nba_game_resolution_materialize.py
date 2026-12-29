"""Stage each game's venue resolution into the child's scratch and register its identity.

A held per-game moneyline settles from the venue's resolution, not the last mark. The
net-isolated child cannot fetch it, so this trusted-parent step resolves the condition id,
home YES token and resolution record for every ``polymarket_nba:<slug>`` and
``polymarket_sports:<slug>`` instrument and writes ``config.resolved_nba_game_specs``.

Durable caches come first: resolved game specs are read from ``GameSpecStore`` and venue
resolutions from ``VenueResolutionStore`` before any live Gamma HTTP request. Uncached sports
specs are fetched in governed, retried Gamma ``/events`` batches (with HTTP 429 rate-limit
backoff honoring ``Retry-After``) and persisted back into ``GameSpecStore``; uncached venue
resolutions are fetched in governed ``/markets?condition_ids=`` batches through the sole
writer ``ingest_polymarket_resolutions``.

A game with no venue resolution (postponed, unmappable, not a game slug) is dropped with a
logged reason, never mark-settled. Transient venue errors are retried a bounded number of
times; a still-unreachable game is dropped as "unreachable", never "absent". HTTP 401/403
fails the run on the NBA token lookup only; on the ``polymarket_sports`` path it is
venue-unreachable at the Gamma join/spec fetch and the resolution fetch, so it counts against
the coverage floor. After enough consecutive unreachable venue requests the rest are not
attempted (own reason).

The run fails when under ``nba_venue_coverage_min_share`` (default 0.8) of reachable plus
venue-unreachable games are reachable (normal skips do not count), or nothing usable remains.
"""

from __future__ import annotations

import asyncio
import logging
import re
import ssl
import time
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

import requests

from rivus.adapters.espn.nba_game_event_resolver import fetch_day_events
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.descriptor import POLYMARKET_BUCKET, POLYMARKET_VENUE_ID
from rivus.adapters.polymarket.game_markets.bounded_json_get import (
    bounded_json_get,
    bounded_json_get_pairs,
)
from rivus.adapters.polymarket.game_markets.fetch_failure import describe_fetch_failure
from rivus.adapters.polymarket.game_markets.fetch_gamma_event import fetch_gamma_events_batch
from rivus.adapters.polymarket.game_markets.game_join_types import MatchedGame
from rivus.adapters.polymarket.game_markets.league_window_join import join_league_window
from rivus.adapters.polymarket.game_markets.memoized_json_get import memoized_json_get
from rivus.adapters.polymarket.game_markets.nba_day_listings import (
    ACTIVE_DAY_LISTINGS,
    NbaDayListings,
)
from rivus.adapters.polymarket.game_markets.nba_errors import (
    NbaEventResolutionError,
    NbaListingMalformedError,
    NbaMarketUnmappableError,
)
from rivus.adapters.polymarket.game_markets.nba_helpers import (
    NbaTokenResolution,
    resolve_home_token,
)
from rivus.adapters.polymarket.game_markets.nba_slate_venue import NbaSlateVenue
from rivus.adapters.polymarket.game_markets.spec_resolver import (
    parse_game_market_spec,
    parse_venue_only_game_market_spec,
)
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import slug_day
from rivus.adapters.polymarket.game_markets.sports_line_bars_job import line_market_spec
from rivus.adapters.polymarket.market_data import client as polymarket_data_client
from rivus.adapters.polymarket.market_data.constant import (
    POLYMARKET_GAMMA_CONDITION_IDS_BATCH_SIZE,
)
from rivus.adapters.polymarket.market_data.venue_resolution_ingest import (
    ingest_polymarket_resolutions,
)
from rivus.adapters.polymarket.resolution_stage import (
    DURABLE_CACHE_WRITE_ERRORS,
    VenueResolutionMaterializeIncompleteError,
    _durable_store_or_none,
    is_readonly_storage_denial,
    stage_durable_resolutions,
    warm_durable_resolutions,
)
from rivus.core.infra.storage.base import (
    ConditionalWriteBackend,
    StorageBackend,
    StorageWriteConflictError,
)
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bars.ensure.vendor_text import clean_vendor_text
from rivus.core.market_data.closure.constant import (
    NBA_EXCLUSION_REASON_MAX_CHARS,
    NBA_EXCLUSION_RESOLUTION_UNREACHABLE,
    NBA_EXCLUSION_VENUE_UNREACHABLE,
    NBA_MARKET_ABSENT_HTTP_STATUSES,
    NBA_VENUE_CONSECUTIVE_UNREACHABLE_LIMIT,
    NBA_VENUE_COVERAGE_MIN_SHARE,
    NBA_VENUE_LOOKUP_ATTEMPTS,
    NBA_VENUE_TRANSIENT_HTTP_STATUSES,
    PARENT_TYPED_EXCLUSION_REASONS,
)
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fetch.errors import (
    TransientVenueError,
    VenueHTTPError,
    VenueRateLimitError,
)
from rivus.core.market_data.fetch.governor import JobRequestGovernor, retry_policy_for_bucket
from rivus.core.market_data.fetch.retry import (
    HTTP_STATUS_TOO_MANY_REQUESTS,
    RETRY_AFTER_HEADER,
    RetryHooks,
    parse_retry_after_seconds,
    raise_for_venue_status,
    retry_transient,
)
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.types import PredictionContractSubtype
from rivus.core.prediction_markets.contracts.venue_resolution import VenueResolution
from rivus.core.prediction_markets.contracts.venue_resolution_lookup import (
    VenueResolutionLookup,
    VenueResolutionLookupStatus,
)
from rivus.core.prediction_markets.data.venue_resolution_store import VenueResolutionStore
from rivus.core.prediction_markets.discovery.game_spec_store import GameSpecStore
from rivus.core.prediction_markets.discovery.prediction_contract_serialization import spec_to_row
from rivus.core.prediction_markets.game_market.constant import (
    GAME_MARKET_MAX_DAY,
    GAME_MARKET_MAX_RANGE_DAYS,
    GAME_MARKET_MIN_DAY,
    GAMMA_BASE_URL,
    GAMMA_EVENTS_SLUG_BATCH_SIZE,
)
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.game_slug_league import (
    base_game_slug,
    game_slug,
    is_line_market_slug,
    league_of_slug,
)
from rivus.core.prediction_markets.game_market.json_get import JsonGet, JsonGetPairs
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.types import CoverageStep, FetchFailureKind
from rivus.core.prediction_markets.game_market.unit_coverage import UnitCoverage
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec
from rivus.core.prediction_markets.instrument_convention import (
    instrument_slug,
    is_game_state_instrument,
    is_per_game_bar_instrument,
)

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig

_T = TypeVar("_T")


logger = logging.getLogger(__name__)

_AUTH_HTTP_STATUSES = frozenset({401, 403})
_UNREACHABLE_REASONS = frozenset(
    {NBA_EXCLUSION_VENUE_UNREACHABLE, NBA_EXCLUSION_RESOLUTION_UNREACHABLE}
)


class NbaVenueAuthError(RuntimeError):
    """Polymarket answered 401 or 403. That is an auth failure, not an unreachable game."""


def nba_venue_circuit_open_reason(
    limit: int = NBA_VENUE_CONSECUTIVE_UNREACHABLE_LIMIT,
) -> str:
    """Reason for a game not looked up after the venue circuit opened."""
    return f"not attempted: venue circuit open after {limit} consecutive failures"


# Only the fetch-failure kind ``unavailable``, or an HTTP 401/403 (an auth failure on the sports
# path is the venue refusing us, not a normal skip), is a venue outage. ``join unavailable:`` is the
# step name and is followed by ``invalid_payload:`` for a bad body. A moneyline spec that is
# ``not_closed``, ``event_not_one`` or rejected, or any other 4xx, is a normal skip.
_SPORTS_UNAVAILABLE_KIND = re.compile(
    r"(?:join unavailable|moneyline spec): "
    r"(?:unavailable:|config_error: [A-Za-z_]\w* HTTP 40[13](?!\d))"
)


def venue_exclusion_is_outage(reason: str) -> bool:
    """True when a drop is venue-unreachable and counts against the coverage floor.

    One classification for the circuit streak and the 0.8 share: constant unreachable
    reasons, games not attempted after the circuit opens, and a sports fetch whose
    failure type is ``unavailable`` or that got HTTP 401/403. ``invalid_payload``, ``not_closed``,
    ``event_not_one`` and rejected markets are normal skips.
    """
    return (
        reason in _UNREACHABLE_REASONS
        or reason.startswith("not attempted: venue circuit open after ")
        or _SPORTS_UNAVAILABLE_KIND.search(reason) is not None
    )


def _malformed_slug_reason(instrument_id: str) -> str | None:
    """A local slug rejection, or None when the id is shaped like a game.

    Applied only after the circuit is already open, so a bad slug is a normal
    skip and does not count as another unreachable drop.
    """
    if is_per_game_bar_instrument(instrument_id):
        slug = instrument_slug(instrument_id)
        if _GAME_SLUG.fullmatch(slug) is None:
            return "not an nba-<away>-<home>-<YYYY-MM-DD> game slug"
        return None
    if not is_game_state_instrument(instrument_id):
        return None
    try:
        slug = game_slug(instrument_id)
        league_of_slug(slug)
        day = slug_day(slug)
    except ValueError:
        return "not a league-table game slug"
    if not GAME_MARKET_MIN_DAY <= day <= GAME_MARKET_MAX_DAY:
        return f"slug date {day} is outside the supported game-market range"
    return None


NBA_GAME_UNDERLYING = "NBA"
_GAME_SLUG = re.compile(
    r"nba-(?P<away>[a-z]{2,4})-(?P<home>[a-z]{2,4})-(?P<date>\d{4}-\d{2}-\d{2})", re.ASCII
)


def _default_spec_store(durable_store: VenueResolutionStore | None) -> GameSpecStore | None:
    if durable_store is None or not isinstance(durable_store.backend, StorageBackend):
        return None
    return GameSpecStore(durable_store.backend)


def materialize_nba_game_resolutions(
    config: "RivusConfig",
    scratch_dir: Path,
    *,
    governor: JobRequestGovernor | None = None,
    client: "polymarket_data_client.PolymarketDataClient | None" = None,
    venue: NbaSlateVenue | None = None,
) -> None:
    """Stage every game's resolution into scratch and set ``config.resolved_nba_game_specs``.

    The parent owns ``resolved_nba_game_specs``: it is reset first, so a value a caller supplied
    is never trusted. Games with no resolution, or that stay unreachable after the retry budget,
    are removed from ``config.instruments`` with a typed reason. Raises
    ``VenueResolutionMaterializeIncompleteError`` when coverage falls below
    ``nba_venue_coverage_min_share`` or every game in the universe was dropped.
    """
    config.resolved_nba_game_specs = []
    # The parent owns this list, but earlier steps already dropped games (no stored object at
    # staging, no bars / ESPN day unavailable at resolve time; SO-13): those typed rows are kept,
    # every other row is this function's to recompute.
    stage_exclusions = [
        row for row in config.excluded_nba_games if row["reason"] in PARENT_TYPED_EXCLUSION_REASONS
    ]
    config.excluded_nba_games = list(stage_exclusions)
    instruments = sorted(
        {
            i
            for i in config.instruments
            if is_per_game_bar_instrument(i) or is_game_state_instrument(i)
        }
    )
    if not instruments:
        return
    if venue is None:
        scratch_store = VenueResolutionStore(
            backend=LocalStorageBackend(root_dir=scratch_dir / "artifacts")
        )
        durable_store = _durable_store_or_none()
        venue = NbaSlateVenue(
            scratch_store=scratch_store,
            durable_store=durable_store,
            governor=governor if governor is not None else JobRequestGovernor(),
            client=client,
            spec_store=_default_spec_store(durable_store),
        )
    specs: list[PredictionContractSpec] = []
    excluded: dict[str, str] = {}
    try:
        asyncio.run(_materialize_games(instruments, specs, excluded, venue))
    except NbaVenueAuthError:
        _commit_game_universe(config, stage_exclusions, specs, excluded)
        raise
    _commit_game_universe(config, stage_exclusions, specs, excluded)
    unreachable = {i: reason for i, reason in excluded.items() if venue_exclusion_is_outage(reason)}
    normal = {i: reason for i, reason in excluded.items() if i not in unreachable}
    coverage = UnitCoverage(
        step=CoverageStep.VENUE,
        requested_games=len(instruments),
        dropped=excluded,
        other_usable=len([i for i in config.instruments if i not in set(instruments)]),
        venue_unreachable_count=len(unreachable),
        normal_skip_count=len(normal),
    )
    reachable = len(specs)
    considered = reachable + len(unreachable)
    floor = float(config.nba_venue_coverage_min_share)
    if considered and reachable / considered < floor:
        raise VenueResolutionMaterializeIncompleteError(
            f"NBA venue coverage {reachable}/{considered} "
            f"({reachable / considered:.0%}) is below the {floor:.0%} minimum; "
            f"{len(unreachable)} venue-unreachable and {len(normal)} other skips "
            f"(other skips do not count toward the minimum): {coverage.listing}"
        )
    if not coverage.has_usable:
        raise VenueResolutionMaterializeIncompleteError(
            f"none of the {len(instruments)} NBA games in the universe has a venue resolution: "
            f"{coverage.listing}"
        )
    for instrument_id, reason in excluded.items():
        logger.warning(
            "nba_game_excluded_no_resolution",
            extra={
                "instrument_id": instrument_id,
                "slug": instrument_slug(instrument_id),
                "reason": reason,
            },
        )
    coverage.report(logger)
    if floor < NBA_VENUE_COVERAGE_MIN_SHARE:
        logger.warning(
            "nba_venue_coverage_floor_lowered_via_config_overrides",
            extra={
                "default_share": NBA_VENUE_COVERAGE_MIN_SHARE,
                "applied_share": floor,
            },
        )
    logger.info(
        "nba_game_resolutions_materialized",
        extra={"n_games": len(specs), "n_excluded": len(excluded)},
    )


def _commit_game_universe(
    config: "RivusConfig",
    stage_exclusions: list[dict[str, str]],
    specs: list[PredictionContractSpec],
    excluded: dict[str, str],
) -> None:
    """Write the skip rows before any failure so a failed job still has a skip count."""
    config.instruments = [i for i in config.instruments if i not in excluded]
    config.resolved_nba_game_specs = [spec_to_row(spec) for spec in specs]
    config.excluded_nba_games = [
        *stage_exclusions,
        *(
            {"instrument_id": instrument_id, "reason": reason[:NBA_EXCLUSION_REASON_MAX_CHARS]}
            for instrument_id, reason in sorted(excluded.items())
        ),
    ]


def open_nba_game_spec(instrument_id: str) -> PredictionContractSpec:
    """Identity of a still-unresolved game a paper/live engine holds (sync network lookup).

    The backtest path above only registers games the venue already resolved; a realtime engine
    holds games before they resolve. ``expiry`` is a nominal end of the game's UTC date + 1 day
    (used only for the stuck-settlement alert age): settlement time comes from the venue
    resolution's own ``resolved_at``. Raises ``requests.RequestException`` / ``RuntimeError``
    (unmappable market); the caller retries.
    """
    slug = instrument_slug(instrument_id)
    match = _GAME_SLUG.fullmatch(slug)
    if match is None:
        raise RuntimeError(f"{instrument_id} is not an nba-<away>-<home>-<YYYY-MM-DD> game slug")
    token = resolve_home_token(match["home"], match["away"], match["date"])
    game_date = datetime.strptime(match["date"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return PredictionContractSpec(
        instrument_id=instrument_id,
        venue=POLYMARKET_VENUE_ID,
        condition_id=token.condition_id.lower(),
        yes_token_id=token.home_token_id,
        no_token_id=token.away_token_id,
        underlying=NBA_GAME_UNDERLYING,
        strike_usd=None,
        expiry=game_date + timedelta(days=2),
        contract_subtype=PredictionContractSubtype.GENERIC_EVENT,
        slug=slug,
        tick_size=Decimal(token.tick_size),
        neg_risk=token.neg_risk,
    )


_sleep = time.sleep  # looked up at call time so tests can patch the backoff
_TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
    TransientVenueError,
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
)


def _exception_label(exc: BaseException) -> str:
    """Exception type and HTTP status only: the message can
    carry URLs, query strings, vendor text.
    """
    if isinstance(exc, (TransientVenueError, VenueHTTPError)):
        return f"HTTPError {exc}"
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return f"{stored_class_name(exc)} HTTP {exc.response.status_code}"
    return stored_class_name(exc)


def _classify_http_error(exc: requests.HTTPError) -> None:
    """Re-raise a lookup HTTP error as the venue-fault type the shared retry understands.

    404/410 and an HTTPError with no response propagate unchanged; 429 and 5xx become the rate-limit
    and transient faults (Retry-After kept), 408/425 transient, any other status the permanent
    ``VenueHTTPError``.
    """
    response = exc.response
    if response is None or response.status_code in NBA_MARKET_ABSENT_HTTP_STATUSES:
        raise exc
    status = response.status_code
    message = f"HTTP {status}"
    if status in NBA_VENUE_TRANSIENT_HTTP_STATUSES - {429}:
        raise TransientVenueError(message) from None
    try:
        raise_for_venue_status(
            message,
            status,
            retry_after_seconds=parse_retry_after_seconds(response.headers.get(RETRY_AFTER_HEADER)),
        )
    except (TransientVenueError, VenueHTTPError) as converted:
        raise converted from None


def _retry_game_market_fetch(
    call: Callable[[], _T],
    governor: JobRequestGovernor,
    *,
    label: str,
    charge_polymarket: bool,
) -> _T:
    """Run one game-market HTTP call on Polymarket's governed retry policy.

    HTTP 429 becomes ``VenueRateLimitError`` (10s/30s/60s/120s backoff + ``Retry-After``); other
    ``UNAVAILABLE`` failures (5xx, timeout, transport) use the shorter transient backoff.
    Non-transient ``GameMarketFetchError`` (``INVALID_PAYLOAD``, ``CONFIG_ERROR``) propagates
    immediately. Exhaustion re-raises the original ``GameMarketFetchError``.
    """
    policy = retry_policy_for_bucket(POLYMARKET_BUCKET)
    last_fetch_error: list[GameMarketFetchError] = []

    def attempt_call() -> _T:
        try:
            return call()
        except GameMarketFetchError as exc:
            if exc.kind is not FetchFailureKind.UNAVAILABLE:
                raise
            last_fetch_error[:] = [exc]
            if exc.status == HTTP_STATUS_TOO_MANY_REQUESTS:
                raise VenueRateLimitError(
                    f"HTTP {exc.status}",
                    retry_after_seconds=exc.retry_after_seconds,
                    http_status=exc.status,
                ) from exc
            raise TransientVenueError(
                f"HTTP {exc.status}" if exc.status is not None else "unavailable",
                http_status=exc.status,
            ) from exc

    def charge(_attempt: int) -> None:
        if charge_polymarket:
            governor.charge(POLYMARKET_BUCKET)

    def log_retry(attempt: int, exc: BaseException, delay: float) -> None:
        logger.warning(
            "sports_gamma_fetch_retry",
            extra={
                "label": label,
                "attempt": attempt,
                "error": _exception_label(exc),
                "delay_seconds": delay,
            },
        )

    def on_exhausted(_attempts: int, exc: BaseException) -> BaseException:
        return last_fetch_error[0] if last_fetch_error else exc

    return retry_transient(
        attempt_call,
        policy=policy,
        transient_errors=(TransientVenueError,),
        on_exhausted=on_exhausted,
        hooks=RetryHooks(
            before_attempt=charge, on_retry=log_retry, sleep=lambda delay: _sleep(delay)
        ),
    )


def _governed_json_get(base_get: JsonGet, governor: JobRequestGovernor) -> JsonGet:
    """Memoized, rate-governed, 429-retried ``JsonGet`` for a single materialization slate."""

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        return _retry_game_market_fetch(
            lambda: base_get(url, params),
            governor,
            label=url.rsplit("/", 1)[-1],
            charge_polymarket=url.startswith(GAMMA_BASE_URL),
        )

    return memoized_json_get(get_json)


def _governed_json_get_pairs(
    base_get_pairs: JsonGetPairs, governor: JobRequestGovernor
) -> JsonGetPairs:
    """Rate-governed, 429-retried ``JsonGetPairs`` for batched Gamma ``/events`` lookups."""

    def get_pairs(
        url: str, params: Sequence[tuple[str, str]]
    ) -> dict[str, JsonValue] | list[JsonValue]:
        return _retry_game_market_fetch(
            lambda: base_get_pairs(url, params),
            governor,
            label="events_batch",
            charge_polymarket=url.startswith(GAMMA_BASE_URL),
        )

    return get_pairs


def _resolve_token_with_retry(
    instrument_id: str, match: re.Match[str], governor: JobRequestGovernor
) -> NbaTokenResolution:
    """``resolve_home_token`` on the shared Polymarket retry policy, capped at 3 attempts.

    Blocking (runs in a worker thread): both lookups are charged to the governor before every
    attempt, Retry-After is honoured, and a permanent error is not retried. An exhausted
    transient error is re-raised; any other ``requests`` error is re-raised as its class name
    only, with no vendor URL or response text on the message or the cause chain.
    """
    policy = replace(
        retry_policy_for_bucket(POLYMARKET_BUCKET), max_attempts=NBA_VENUE_LOOKUP_ATTEMPTS
    )

    def call() -> NbaTokenResolution:
        try:
            return resolve_home_token(match["home"], match["away"], match["date"])
        except requests.exceptions.SSLError:
            # A requests ConnectionError subclass, but a certificate/TLS fault is not an outage.
            # Builtin SSLError is not retried; the vendor URL stays off the message and the chain.
            raise ssl.SSLError("SSLError") from None
        except requests.HTTPError as exc:
            _classify_http_error(exc)
            raise
        except _TRANSIENT_ERRORS:
            raise
        except requests.RequestException as exc:
            # Bad URL, redirects, decode errors: fail the job without the vendor URL or body.
            raise requests.RequestException(stored_class_name(exc)) from None

    def charge(_attempt: int) -> None:
        # The Gamma listing is charged per page by the job's NbaDayListings; this is the CLOB read.
        governor.charge(POLYMARKET_BUCKET)

    def log_retry(attempt: int, exc: BaseException, delay: float) -> None:
        logger.warning(
            "nba_venue_lookup_retry",
            extra={
                "instrument_id": instrument_id,
                "attempt": attempt,
                "error": _exception_label(exc),
                "delay_seconds": delay,
            },
        )

    return retry_transient(
        call,
        policy=policy,
        transient_errors=_TRANSIENT_ERRORS,
        on_exhausted=lambda _attempts, exc: exc,
        hooks=RetryHooks(
            before_attempt=charge, on_retry=log_retry, sleep=lambda delay: _sleep(delay)
        ),
    )


async def _lookup_token(
    instrument_id: str,
    match: re.Match[str],
    excluded: dict[str, str],
    governor: JobRequestGovernor,
) -> tuple[NbaTokenResolution | None, bool]:
    """``(token or None, True if the drop was an exhausted outage)``; a drop fills ``excluded``.

    Only the allowlisted transient errors are retried and then dropped as unreachable. A
    permanent HTTP refusal is its own drop; 404/410 is market absence; every other error
    (bad URL, TLS, programming error) propagates and fails the job loudly.
    """
    try:
        token = await asyncio.to_thread(_resolve_token_with_retry, instrument_id, match, governor)
        return token, False
    except _TRANSIENT_ERRORS as exc:
        label = _exception_label(exc)
        excluded[instrument_id] = NBA_EXCLUSION_VENUE_UNREACHABLE
        logger.warning(
            "nba_game_excluded_venue_unreachable",
            extra={
                "instrument_id": instrument_id,
                "attempts": NBA_VENUE_LOOKUP_ATTEMPTS,
                "error": label,
            },
        )
        return None, True
    except VenueHTTPError as exc:
        if exc.http_status in _AUTH_HTTP_STATUSES:
            raise NbaVenueAuthError(
                f"Polymarket auth failed (HTTP {exc.http_status}) for {instrument_id}; "
                "refusing to drop the game as unreachable"
            ) from None
        excluded[instrument_id] = NBA_EXCLUSION_VENUE_UNREACHABLE
        logger.warning(
            "nba_game_excluded_venue_unreachable",
            extra={"instrument_id": instrument_id, "attempts": 1, "error": _exception_label(exc)},
        )
        return None, True
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code in NBA_MARKET_ABSENT_HTTP_STATUSES:
            excluded[instrument_id] = f"venue rejected the market lookup: {_exception_label(exc)}"
            return None, False
        raise requests.HTTPError(_exception_label(exc)) from None
    except NbaEventResolutionError as exc:
        excluded[instrument_id] = exc.reason.value
        logger.warning(
            "nba_game_event_unresolved",
            extra={
                "instrument_id": instrument_id,
                "reason": exc.reason.value,
                "slugs": list(exc.slugs),
            },
        )
        return None, False
    except (NbaMarketUnmappableError, NbaListingMalformedError) as exc:
        excluded[instrument_id] = f"no mappable moneyline market: {stored_class_name(exc)}"
        return None, False


def _venue_looks_down(consecutive_unreachable: int, already_down: bool) -> bool:
    """True once enough venue requests in a row stayed unreachable: skip the rest."""
    if not already_down and consecutive_unreachable >= NBA_VENUE_CONSECUTIVE_UNREACHABLE_LIMIT:
        logger.warning(
            "nba_venue_looks_down_remaining_games_skipped",
            extra={"consecutive_unreachable": consecutive_unreachable},
        )
    return already_down or consecutive_unreachable >= NBA_VENUE_CONSECUTIVE_UNREACHABLE_LIMIT


@dataclass
class _CircuitState:
    consecutive_unreachable: int = 0
    venue_down: bool = False
    circuit_reason: str = nba_venue_circuit_open_reason()

    def record_outage(self) -> None:
        self.consecutive_unreachable += 1
        self.venue_down = _venue_looks_down(self.consecutive_unreachable, self.venue_down)

    def record_reached(self) -> None:
        self.consecutive_unreachable = 0


@dataclass
class _SlateRun:
    resolved_specs: dict[str, PredictionContractSpec]
    pending_nba_tokens: dict[str, NbaTokenResolution]
    specs: list[PredictionContractSpec]
    excluded: dict[str, str]
    circuit: _CircuitState


def _split_day_windows(
    items: Sequence[tuple[str, str, date]],
) -> list[list[tuple[str, str, date]]]:
    """Partition ``(instrument_id, slug, day)`` into <= GAME_MARKET_MAX_RANGE_DAYS windows."""
    ordered = sorted(items, key=lambda entry: (entry[2], entry[0]))
    windows: list[list[tuple[str, str, date]]] = []
    current: list[tuple[str, str, date]] = []
    window_start: date | None = None
    for entry in ordered:
        day = entry[2]
        if window_start is None or (day - window_start).days > GAME_MARKET_MAX_RANGE_DAYS:
            current = [entry]
            windows.append(current)
            window_start = day
        else:
            current.append(entry)
    return windows


def _event_not_one_reason(slug: str) -> str:
    err = GameMarketFetchError(
        f"gamma /events?slug={slug!r} is not exactly that one event", check="event_not_one"
    )
    return f"no resolvable moneyline spec: {describe_fetch_failure(err)}"


async def _fetch_sports_event_batches(
    items: Sequence[tuple[str, str]],
    parse_spec: Callable[[str, Mapping[str, JsonValue]], PredictionContractSpec],
    governed_pairs: JsonGetPairs,
    run: _SlateRun,
) -> None:
    """Fetch Gamma ``/events`` in batches of ``GAMMA_EVENTS_SLUG_BATCH_SIZE`` and parse specs.

    If a multi-slug batch hits ``body_size`` despite ``FETCH_MAX_BODY_BYTES`` headroom, bisect it
    so one prop-heavy league never poisons every game in the batch; single-slug ``body_size``
    failures still exclude loudly.
    """
    pending = deque(
        items[start : start + GAMMA_EVENTS_SLUG_BATCH_SIZE]
        for start in range(0, len(items), GAMMA_EVENTS_SLUG_BATCH_SIZE)
    )
    while pending:
        batch = pending.popleft()
        if run.circuit.venue_down:
            for instrument_id, _slug in batch:
                run.excluded[instrument_id] = run.circuit.circuit_reason
            continue
        batch_slugs = list(dict.fromkeys(base_game_slug(slug) for _iid, slug in batch))
        try:
            events_by_slug = await asyncio.to_thread(
                fetch_gamma_events_batch, batch_slugs, governed_pairs
            )
        except GameMarketFetchError as exc:
            if exc.check == "body_size" and len(batch) > 1:
                mid = len(batch) // 2
                pending.appendleft(batch[mid:])
                pending.appendleft(batch[:mid])
                continue
            reason = f"no resolvable moneyline spec: {describe_fetch_failure(exc)}"[
                :NBA_EXCLUSION_REASON_MAX_CHARS
            ]
            for instrument_id, _slug in batch:
                run.excluded[instrument_id] = reason
            if venue_exclusion_is_outage(reason):
                run.circuit.record_outage()
            continue
        run.circuit.record_reached()
        for instrument_id, slug in batch:
            event = events_by_slug.get(base_game_slug(slug))
            if event is None:
                run.excluded[instrument_id] = _event_not_one_reason(base_game_slug(slug))[
                    :NBA_EXCLUSION_REASON_MAX_CHARS
                ]
                continue
            try:
                run.resolved_specs[instrument_id] = parse_spec(slug, event)
            except GameMarketFetchError as exc:
                run.excluded[instrument_id] = (
                    f"no resolvable moneyline spec: {describe_fetch_failure(exc)}"[
                        :NBA_EXCLUSION_REASON_MAX_CHARS
                    ]
                )


def _parse_joined_event(
    league: LeagueSpec,
    homes: Mapping[str, str],
    matches: Mapping[str, MatchedGame],
    slug: str,
    event: Mapping[str, JsonValue],
) -> PredictionContractSpec:
    base = base_game_slug(slug)
    if is_line_market_slug(slug):
        raw_markets = event.get("markets")
        market = next(
            (
                m
                for m in (raw_markets if isinstance(raw_markets, list) else [])
                if isinstance(m, dict) and m.get("slug") == slug
            ),
            None,
        )
        if market is None:
            raise GameMarketFetchError(
                f"{slug!r}: line market not present in Gamma event {base!r}",
                check="line_market_absent",
            )
        return line_market_spec(league, matches[base], dict(event), market)
    return parse_game_market_spec(league, slug, homes[base], event)


def _group_sports_by_league(
    uncached_sports: Sequence[str], excluded: dict[str, str]
) -> dict[str, list[tuple[str, str, date]]]:
    by_league: dict[str, list[tuple[str, str, date]]] = defaultdict(list)
    for instrument_id in uncached_sports:
        try:
            slug = game_slug(instrument_id)
            league_code = league_of_slug(slug).code
            day = slug_day(slug)
        except ValueError as exc:
            excluded[instrument_id] = (
                f"not a league-table game slug: {clean_vendor_text(str(exc))}"[
                    :NBA_EXCLUSION_REASON_MAX_CHARS
                ]
            )
            continue
        if not GAME_MARKET_MIN_DAY <= day <= GAME_MARKET_MAX_DAY:
            excluded[instrument_id] = f"slug date {day} is outside the supported game-market range"[
                :NBA_EXCLUSION_REASON_MAX_CHARS
            ]
            continue
        by_league[league_code].append((instrument_id, slug, day))
    return by_league


async def _resolve_joined_league_specs(
    league: LeagueSpec,
    league_items: Sequence[tuple[str, str, date]],
    governed_get: JsonGet,
    governed_pairs: JsonGetPairs,
    run: _SlateRun,
) -> None:
    for window_items in _split_day_windows(league_items):
        if run.circuit.venue_down:
            for instrument_id, _slug, _day in window_items:
                run.excluded[instrument_id] = run.circuit.circuit_reason
            continue
        first_day = window_items[0][2]
        last_day = window_items[-1][2]
        try:
            joined, homes = await asyncio.to_thread(
                join_league_window, league, first_day, last_day, governed_get
            )
        except GameMarketFetchError as exc:
            reason = (f"{league.code} game-market join unavailable: {describe_fetch_failure(exc)}")[
                :NBA_EXCLUSION_REASON_MAX_CHARS
            ]
            for instrument_id, _slug, _day in window_items:
                run.excluded[instrument_id] = reason
            if venue_exclusion_is_outage(reason):
                run.circuit.record_outage()
            continue
        run.circuit.record_reached()
        no_match = {g.slug: g.reason.value for g in joined.excluded}
        has_line_slugs = any(is_line_market_slug(slug) for _, slug, _ in window_items)
        matches = {m.slug: m for m in joined.matched} if has_line_slugs else {}
        matched_items: list[tuple[str, str]] = []
        for instrument_id, slug, _day in window_items:
            base = base_game_slug(slug)
            if base not in homes:
                run.excluded[instrument_id] = (
                    f"game-market join: {no_match.get(base, 'no Gamma event with that slug')}"[
                        :NBA_EXCLUSION_REASON_MAX_CHARS
                    ]
                )
                continue
            matched_items.append((instrument_id, slug))
        await _fetch_sports_event_batches(
            matched_items,
            partial(_parse_joined_event, league, homes, matches),
            governed_pairs,
            run,
        )


async def _resolve_uncached_sports_specs(
    uncached_sports: Sequence[str], venue: NbaSlateVenue, run: _SlateRun
) -> None:
    """Resolve uncached ``polymarket_sports:`` specs in governed Gamma batches."""
    if not uncached_sports:
        return
    by_league = _group_sports_by_league(uncached_sports, run.excluded)
    base_get = bounded_json_get if venue.get_json is None else venue.get_json
    base_pairs = bounded_json_get_pairs if venue.get_json_pairs is None else venue.get_json_pairs
    governed_get = _governed_json_get(base_get, venue.governor)
    governed_pairs = _governed_json_get_pairs(base_pairs, venue.governor)

    for league_items in by_league.values():
        league = league_of_slug(league_items[0][1])
        if isinstance(league, VenueOnlyLeagueSpec):
            await _fetch_sports_event_batches(
                [(iid, slug) for iid, slug, _day in league_items],
                partial(parse_venue_only_game_market_spec, league),
                governed_pairs,
                run,
            )
            continue
        await _resolve_joined_league_specs(league, league_items, governed_get, governed_pairs, run)


async def _resolve_uncached_nba_tokens(
    uncached_nba: Sequence[str], venue: NbaSlateVenue, run: _SlateRun
) -> None:
    """Resolve uncached ``polymarket_nba:`` token identities via ``NbaDayListings``."""
    for instrument_id in uncached_nba:
        if run.circuit.venue_down:
            malformed = _malformed_slug_reason(instrument_id)
            run.excluded[instrument_id] = (
                run.circuit.circuit_reason
                if malformed is None
                else malformed[:NBA_EXCLUSION_REASON_MAX_CHARS]
            )
            continue
        slug = instrument_slug(instrument_id)
        match = _GAME_SLUG.fullmatch(slug)
        if match is None:
            run.excluded[instrument_id] = "not an nba-<away>-<home>-<YYYY-MM-DD> game slug"
            continue
        token, outage = await _lookup_token(instrument_id, match, run.excluded, venue.governor)
        if token is None:
            if outage:
                run.circuit.record_outage()
            continue
        run.circuit.record_reached()
        run.pending_nba_tokens[instrument_id] = token


def _build_nba_spec(
    instrument_id: str, token: NbaTokenResolution, resolution: VenueResolution
) -> PredictionContractSpec:
    return PredictionContractSpec(
        instrument_id=instrument_id,
        venue=POLYMARKET_VENUE_ID,
        condition_id=token.condition_id.lower(),
        yes_token_id=token.home_token_id,
        no_token_id=token.away_token_id,
        underlying=NBA_GAME_UNDERLYING,
        strike_usd=None,
        expiry=resolution.resolved_at,
        contract_subtype=PredictionContractSubtype.GENERIC_EVENT,
        slug=instrument_slug(instrument_id),
        tick_size=Decimal(token.tick_size),
        neg_risk=token.neg_risk,
    )


def _split_cached_resolutions(
    candidates: Sequence[tuple[str, str]], venue: NbaSlateVenue
) -> tuple[dict[str, VenueResolution], list[str]]:
    unique_conditions = list(
        dict.fromkeys(condition_id for _instrument_id, condition_id in candidates)
    )
    staged = stage_durable_resolutions(
        [(POLYMARKET_VENUE_ID, condition_id) for condition_id in unique_conditions],
        venue.scratch_store,
        venue.durable_store,
    )
    resolutions_by_condition: dict[str, VenueResolution] = {}
    missing_conditions: list[str] = []
    for condition_id in unique_conditions:
        key = (POLYMARKET_VENUE_ID, condition_id)
        if key in staged:
            resolutions_by_condition[condition_id] = staged[key]
        else:
            missing_conditions.append(condition_id)
    return resolutions_by_condition, missing_conditions


async def _fetch_missing_resolutions_batched(
    missing_conditions: Sequence[str], venue: NbaSlateVenue, circuit: _CircuitState
) -> tuple[dict[str, VenueResolutionLookup], set[str]]:
    lookups: dict[str, VenueResolutionLookup] = {}
    circuit_open_conditions: set[str] = set()
    if not missing_conditions:
        return lookups, circuit_open_conditions
    owns_client = venue.client is None
    client = polymarket_data_client.PolymarketDataClient() if venue.client is None else venue.client
    if owns_client:
        await client.connect()
    try:
        durable_writable = venue.durable_store is not None
        batch_size = POLYMARKET_GAMMA_CONDITION_IDS_BATCH_SIZE
        for start in range(0, len(missing_conditions), batch_size):
            chunk = missing_conditions[start : start + batch_size]
            if circuit.venue_down:
                circuit_open_conditions.update(chunk)
                continue
            venue.governor.charge(POLYMARKET_BUCKET)
            chunk_lookups = await ingest_polymarket_resolutions(client, venue.scratch_store, chunk)
            lookups.update(chunk_lookups)
            if durable_writable:
                durable_writable = warm_durable_resolutions(
                    venue.durable_store,
                    [
                        item.resolution
                        for item in chunk_lookups.values()
                        if item.resolution is not None
                    ],
                )
            if chunk_lookups and all(
                item.status is VenueResolutionLookupStatus.UNREACHABLE
                for item in chunk_lookups.values()
            ):
                circuit.record_outage()
            else:
                circuit.record_reached()
    finally:
        if owns_client:
            await client.disconnect()
    return lookups, circuit_open_conditions


def _finalize_staged_resolutions(
    candidates: Sequence[tuple[str, str]],
    cached_resolutions: Mapping[str, VenueResolution],
    fetched: tuple[Mapping[str, VenueResolutionLookup], set[str]],
    run: _SlateRun,
) -> None:
    lookups, circuit_open_conditions = fetched
    for instrument_id, condition_id in candidates:
        if condition_id in cached_resolutions:
            resolution = cached_resolutions[condition_id]
        elif condition_id in circuit_open_conditions:
            run.excluded[instrument_id] = run.circuit.circuit_reason
            continue
        else:
            lookup = lookups[condition_id]
            if lookup.status is VenueResolutionLookupStatus.UNREACHABLE:
                run.excluded[instrument_id] = NBA_EXCLUSION_RESOLUTION_UNREACHABLE
                continue
            if lookup.resolution is None:
                run.excluded[instrument_id] = "venue has not resolved the market"
                continue
            resolution = lookup.resolution
        if instrument_id in run.resolved_specs:
            run.specs.append(run.resolved_specs[instrument_id])
        else:
            token = run.pending_nba_tokens[instrument_id]
            run.specs.append(_build_nba_spec(instrument_id, token, resolution))


async def _stage_resolutions_batched(
    instruments: Sequence[str], venue: NbaSlateVenue, run: _SlateRun
) -> None:
    """Stage venue resolutions into scratch: durable cache first, then batched Gamma ingest."""
    candidates: list[tuple[str, str]] = []
    for instrument_id in instruments:
        if instrument_id in run.resolved_specs:
            candidates.append(
                (instrument_id, run.resolved_specs[instrument_id].condition_id.lower())
            )
        elif instrument_id in run.pending_nba_tokens:
            candidates.append(
                (instrument_id, run.pending_nba_tokens[instrument_id].condition_id.lower())
            )
    if not candidates:
        return
    cached_resolutions, missing_conditions = _split_cached_resolutions(candidates, venue)
    fetched = await _fetch_missing_resolutions_batched(missing_conditions, venue, run.circuit)
    _finalize_staged_resolutions(candidates, cached_resolutions, fetched, run)


def _persist_new_game_specs(
    spec_store: GameSpecStore | None, cached_ids: frozenset[str], run: _SlateRun
) -> None:
    if spec_store is None or not isinstance(spec_store.storage, ConditionalWriteBackend):
        return
    to_persist: dict[str, PredictionContractSpec] = {
        iid: spec for iid, spec in run.resolved_specs.items() if iid not in cached_ids
    }
    for spec in run.specs:
        if spec.instrument_id not in cached_ids:
            to_persist[spec.instrument_id] = spec
    if not to_persist:
        return
    try:
        persisted = spec_store.insert_new(list(to_persist.values()))
    except StorageWriteConflictError as exc:
        logger.warning(
            "game_specs_durable_cache_write_skipped",
            extra={
                "reason": "cas_conflict",
                "n_newly_resolved": len(to_persist),
                "error": _exception_label(exc),
            },
        )
        return
    except DURABLE_CACHE_WRITE_ERRORS as exc:
        if not is_readonly_storage_denial(exc):
            raise
        logger.warning(
            "game_specs_durable_cache_write_skipped",
            extra={
                "reason": "readonly_storage",
                "n_newly_resolved": len(to_persist),
                "error": _exception_label(exc),
            },
        )
        return
    logger.info(
        "game_specs_cached_durably",
        extra={
            "n_cached_hits": len(cached_ids),
            "n_newly_resolved": len(to_persist),
            "n_persisted": persisted,
        },
    )


async def _materialize_games(
    instruments: list[str],
    specs: list[PredictionContractSpec],
    excluded: dict[str, str],
    venue: NbaSlateVenue,
) -> None:
    """One Gamma listing per ET day for the whole slate, each page charged to the governor."""
    governor = venue.governor
    listings = NbaDayListings(fetch_day_events, lambda: governor.charge(POLYMARKET_BUCKET))
    token = ACTIVE_DAY_LISTINGS.set(listings)
    try:
        await _materialize_slate(instruments, specs, excluded, venue)
    finally:
        ACTIVE_DAY_LISTINGS.reset(token)


async def _materialize_slate(
    instruments: list[str],
    specs: list[PredictionContractSpec],
    excluded: dict[str, str],
    venue: NbaSlateVenue,
) -> None:
    cached_specs = venue.spec_store.load_by_ids(instruments) if venue.spec_store is not None else {}
    cached_ids = frozenset(cached_specs)
    run = _SlateRun(
        resolved_specs=dict(cached_specs),
        pending_nba_tokens={},
        specs=specs,
        excluded=excluded,
        circuit=_CircuitState(),
    )
    uncached_sports = [
        i for i in instruments if is_game_state_instrument(i) and i not in cached_ids
    ]
    uncached_nba = [
        i for i in instruments if not is_game_state_instrument(i) and i not in cached_ids
    ]
    await _resolve_uncached_sports_specs(uncached_sports, venue, run)
    await _resolve_uncached_nba_tokens(uncached_nba, venue, run)
    await _stage_resolutions_batched(instruments, venue, run)
    _persist_new_game_specs(venue.spec_store, cached_ids, run)

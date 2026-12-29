"""Ensure the declared closure objects exist in the store before they are staged (call site
B)."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.constant import (
    CLIENT_VENUE_NBA,
    CLIENT_VENUE_SPORTS,
    CLIENT_VENUE_SPORTS_BARS,
)
from rivus.core.market_data.bars.ensure.ensure import ensure_iter
from rivus.core.market_data.bars.ensure.fetcher import Fetcher
from rivus.core.market_data.bars.ensure.outcome import Outcome, OutcomeStatus, circuit_open_outcome
from rivus.core.market_data.bars.ensure.types import Outcomes
from rivus.core.market_data.bars.ensure.vendor_text import clean_vendor_text
from rivus.core.market_data.closure.constant import ENSURE_CONSECUTIVE_FETCH_FAILURE_LIMIT
from rivus.core.market_data.closure.object import stored_object_keys_by_requirement
from rivus.core.market_data.closure.types import (
    BarRequirement,
    ClosureObjectKind,
    ClosureObjectRequirement,
)

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend

logger = logging.getLogger(__name__)

_CLIENT_BY_KIND = {
    ClosureObjectKind.NBA_GAME_BARS: CLIENT_VENUE_NBA,
    # Bars and gamestate come from the same producer run; the ensurer checks the bars key, so a game
    # whose bars exist but whose gamestate does not is PRESENT here and fails at staging as before.
    ClosureObjectKind.NBA_GAME_GAMESTATE: CLIENT_VENUE_NBA,
    ClosureObjectKind.SPORTS_GAME_BARS: CLIENT_VENUE_SPORTS_BARS,
    ClosureObjectKind.SPORTS_GAME_GAMESTATE: CLIENT_VENUE_SPORTS,
}


_SPORTS_OBJECT_KINDS = frozenset(
    {ClosureObjectKind.SPORTS_GAME_BARS, ClosureObjectKind.SPORTS_GAME_GAMESTATE}
)


def ensure_closure_objects(
    bar_requirements: Sequence[BarRequirement],
    object_requirements: Iterable[ClosureObjectRequirement],
    backend: "StorageBackend",
    ensurers: Mapping[str, Fetcher],
    as_of: datetime,
) -> Outcomes:
    """Ensure every declared object the store lacks, over the replay span of its bar requirement.

    Standing order 13: an object the source cannot supply is a per-game outcome in the report
    (SOURCE_EMPTY / UNSUPPORTED / FETCH_FAILED), not an exception; ``stage_closure_objects`` is the
    final authority and skips the game or, when no game is usable, fails the job.
    """
    requests, known_absent = _unstored_requests(bar_requirements, object_requirements, backend)
    return _ensure_with_circuit(requests, ensurers, backend, as_of, known_absent=known_absent)


def _unstored_requests(
    bar_requirements: Sequence[BarRequirement],
    object_requirements: Iterable[ClosureObjectRequirement],
    backend: "StorageBackend",
) -> tuple[list[BarEnsureRequest], frozenset[BarEnsureRequest]]:
    windows = {(r.instrument_id, r.frequency): (r.start, r.end) for r in bar_requirements}
    req_list = list(object_requirements)
    stored = stored_object_keys_by_requirement(backend, req_list)
    requests: dict[tuple[str, str, str], BarEnsureRequest] = {}
    known_absent: set[BarEnsureRequest] = set()
    for requirement in req_list:
        if stored[requirement]:
            continue
        client = _CLIENT_BY_KIND[requirement.kind]
        start, end = windows[(requirement.instrument_id, requirement.frequency)]
        req = BarEnsureRequest(client, requirement.instrument_id, requirement.frequency, start, end)
        requests[(client, requirement.instrument_id, requirement.frequency)] = req
        if requirement.kind in _SPORTS_OBJECT_KINDS:
            known_absent.add(req)
    return list(requests.values()), frozenset(known_absent)


def _ensure_with_circuit(
    requests_: Sequence[BarEnsureRequest],
    ensurers: Mapping[str, Fetcher],
    backend: "StorageBackend",
    as_of: datetime,
    *,
    known_absent: frozenset[BarEnsureRequest] = frozenset(),
) -> Outcomes:
    """``ensure_iter`` that stops fetching after a run of failures.

    A transport/API failure is one unit's FAILED outcome, so the others keep their results. After
    ``ENSURE_CONSECUTIVE_FETCH_FAILURE_LIMIT`` consecutive FAILED outcomes the source is treated as
    down: the requests not yet resolved are FAILED without a call. Everything else stays loud:
    ``BarWindowInLagError`` (the window itself is not final), a missing ensurer, a result count
    mismatch and any integrity error the stamp/marker code raises are about the run's inputs, not
    about one game's availability.
    """
    resolved: dict[BarEnsureRequest, Outcome] = {}
    consecutive_failures = 0
    for outcome in ensure_iter(requests_, ensurers, backend, as_of, known_absent=known_absent):
        resolved[outcome.request] = outcome
        consecutive_failures = (
            consecutive_failures + 1 if outcome.status is OutcomeStatus.FAILED else 0
        )
        if consecutive_failures >= ENSURE_CONSECUTIVE_FETCH_FAILURE_LIMIT:
            break
    return Outcomes(
        tuple(
            resolved[request] if request in resolved else circuit_open_outcome(request, as_of)
            for request in requests_
        )
    )


def unsupplied_by_game(report: Outcomes) -> dict[str, str]:
    """``{instrument_id: reason}`` for every game the ensure left without a declared object.

    Logged once per game; the reason is what the staging skip prefixes to its absent-object text.
    ``detail`` can carry vendor text (a URL with a token, forged log lines), so the reason has its
    query strings removed, registered secrets masked and control characters blanked.
    """
    parts: dict[str, list[str]] = {}
    for result in report.failed():
        request = result.request
        parts.setdefault(request.instrument_id, []).append(
            clean_vendor_text(f"ensure {request.client} {result.status.value}: {result.detail}")
        )
    reasons = {game: "; ".join(texts) for game, texts in parts.items()}
    for game, reason in reasons.items():
        logger.warning(
            "closure_object_ensure_game_unsupplied",
            extra={"instrument_id": game, "reason": reason},
        )
    return reasons

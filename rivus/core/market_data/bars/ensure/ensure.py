"""``ensure``: fill missing stored data from each client's source, before the coverage gates.

Runs in the trusted parent only. The gates (``bar_covered``, ``stage_closure_objects``) stay
unchanged and run afterwards; they remain the final authority on whether the stored bars satisfy
the window. No flag turns this off: a window already stored never fetches.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Iterator, Mapping, Sequence

from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.bar_stamp_store import (
    read_honoured_sentinel,
    sentinel_key,
    write_empty_sentinel,
)
from rivus.core.market_data.bars.ensure.bar_window_in_lag_error import BarWindowInLagError
from rivus.core.market_data.bars.ensure.constant import EMPTY_SENTINEL_PREFIX
from rivus.core.market_data.bars.ensure.fetcher import Fetcher
from rivus.core.market_data.bars.ensure.outcome import Outcome, OutcomeStatus
from rivus.core.market_data.bars.ensure.types import Outcomes
from rivus.core.market_data.bars.ensure.vendor_text import clean_vendor_text
from rivus.core.market_data.bars.freshness import BAR_COMPLETENESS_LAG
from rivus.core.market_data.hooks.live_fetch_hook import process_egress

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend

logger = logging.getLogger(__name__)


def _reject_inputs_cycle(
    client: str,
    fetchers: Mapping[str, Fetcher],
    path: tuple[str, ...],
    done: set[str],
) -> None:
    """Raise when ``client``'s ``inputs`` chain loops back on itself (a self-input included).

    ``done`` holds clients already walked without finding a cycle, so a shared dependency is
    walked once.
    """
    if client in path:
        loop = " -> ".join((*path[path.index(client) :], client))
        raise ValueError(f"fetcher inputs cycle: {loop}")
    if client in done:
        return
    for required_client in fetchers[client].dataset.inputs:
        if required_client in fetchers:
            _reject_inputs_cycle(required_client, fetchers, (*path, client), done)
    done.add(client)


def _ensure_inputs(
    explicit: Sequence[BarEnsureRequest],
    to_fetch: Mapping[str, list[BarEnsureRequest]],
    fetchers: Mapping[str, Fetcher],
    backend: "StorageBackend",
    as_of: datetime,
) -> dict[BarEnsureRequest, Outcome]:
    """Ensure each ``inputs`` client's output for the requests that still need a fetch.

    The input request is the dependent's own (same instrument, frequency and window). Input
    outcomes are not yielded; the FAILED ones are returned by request, so a dependent is never
    fetched over an input that failed to fetch.
    """
    required: dict[BarEnsureRequest, None] = {}
    walked: set[str] = set()
    for client, pending in to_fetch.items():
        _reject_inputs_cycle(client, fetchers, (), walked)
        for request in pending:
            for required_client in fetchers[client].dataset.inputs:
                derived = replace(request, client=required_client)
                if derived not in explicit:
                    required[derived] = None
    if not required:
        return {}
    report = ensure(list(required), fetchers, backend, as_of)
    return {r.request: r for r in report.results if r.status is OutcomeStatus.FAILED}


def _split_by_failed_input(
    pending: Sequence[BarEnsureRequest],
    inputs: Sequence[str],
    failed_inputs: Mapping[BarEnsureRequest, Outcome],
    as_of: datetime,
) -> tuple[list[BarEnsureRequest], list[Outcome]]:
    """The requests still to fetch, and the FAILED outcomes of those whose input failed."""
    to_fetch: list[BarEnsureRequest] = []
    blocked: list[Outcome] = []
    for request in pending:
        failed = next(
            (
                failed_inputs[derived]
                for derived in (replace(request, client=client) for client in inputs)
                if derived in failed_inputs
            ),
            None,
        )
        if failed is None:
            to_fetch.append(request)
        else:
            detail = f"input {failed.request.client} failed: {failed.detail}"
            blocked.append(
                Outcome(
                    request,
                    OutcomeStatus.FAILED,
                    None,
                    as_of,
                    detail,
                    skip_cause=failed.skip_cause,
                    failure_kind=failed.failure_kind,
                )
            )
    return to_fetch, blocked


@dataclass(frozen=True)
class _EnsureBatchContext:
    known_absent: frozenset[BarEnsureRequest]
    client_counts: Mapping[str, int]
    sentinel_cache: dict[str, frozenset[str]]


def _known_sentinels_for(
    client: str,
    context: _EnsureBatchContext,
    backend: "StorageBackend",
) -> frozenset[str] | None:
    if client not in context.client_counts or context.client_counts[client] <= 1:
        return None
    known = context.sentinel_cache.get(client)
    if known is None:
        known = frozenset(backend.list_keys(f"{EMPTY_SENTINEL_PREFIX}{client}/"))
        context.sentinel_cache[client] = known
    return known


def _resolve_without_fetch(
    request: BarEnsureRequest,
    fetcher: Fetcher,
    backend: "StorageBackend",
    as_of: datetime,
    context: _EnsureBatchContext,
) -> Outcome | None:
    """The stored or stored-negative result for ``request``, or None when it needs a fetch."""
    stored = None if request in context.known_absent else fetcher.find_stored(request)
    if stored is not None:
        return stored
    if fetcher.dataset.lag_guarded and request.window_end > as_of - BAR_COMPLETENESS_LAG:
        raise BarWindowInLagError(
            request.describe(), request.window_end, as_of, BAR_COMPLETENESS_LAG
        )
    if not fetcher.dataset.remembers_empty:
        return None
    known_sentinels = _known_sentinels_for(request.client, context, backend)
    if known_sentinels is not None and sentinel_key(request) not in known_sentinels:
        return None
    sentinel = read_honoured_sentinel(backend, request, as_of, fetcher.dataset.empty_version)
    if sentinel is None:
        return None
    return Outcome(
        request,
        OutcomeStatus.EMPTY,
        None,
        sentinel.stamp.fetched_at,
        f"stored negative result: {clean_vendor_text(sentinel.detail)}",
    )


def ensure_iter(
    requests: Sequence[BarEnsureRequest],
    fetchers: Mapping[str, Fetcher],
    backend: "StorageBackend",
    as_of: datetime,
    *,
    known_absent: frozenset[BarEnsureRequest] = frozenset(),
) -> Iterator[Outcome]:
    """Yield one ``Outcome`` per request as it is resolved: stored and remembered-empty ones
    first, then each client's fetches in turn (a client another pending client lists in its
    ``Dataset.inputs`` first). A caller whose policy trips (a skip threshold) stops iterating and
    the remaining fetches are never made.

    Raises ``BarWindowInLagError`` when a window that still needs a fetch ends inside the
    completeness lag. A transport/API failure of one unit is a FAILED outcome, never a raise.
    """
    process_egress().require("ensure")
    client_counts = Counter(request.client for request in requests)
    context = _EnsureBatchContext(known_absent, client_counts, {})
    to_fetch: dict[str, list[BarEnsureRequest]] = {}
    for request in requests:
        if request.client not in fetchers:
            raise ValueError(
                f"no fetcher registered for client {request.client!r}: {request.describe()}"
            )
        resolved = _resolve_without_fetch(
            request, fetchers[request.client], backend, as_of, context
        )
        if resolved is None:
            to_fetch.setdefault(request.client, []).append(request)
        else:
            yield resolved

    failed_inputs = _ensure_inputs(requests, to_fetch, fetchers, backend, as_of)
    input_clients = {
        input_client for client in to_fetch for input_client in fetchers[client].dataset.inputs
    }
    for client in sorted(to_fetch, key=lambda name: name not in input_clients):
        pending, blocked = _split_by_failed_input(
            to_fetch[client], fetchers[client].dataset.inputs, failed_inputs, as_of
        )
        yield from blocked
        if not pending:
            continue
        produced = iter(fetchers[client].fetch_and_store(pending, as_of))
        for request in pending:
            outcome = next(produced, None)
            if outcome is None:
                raise RuntimeError(f"fetcher {client!r} returned fewer outcomes than requests")
            if outcome.request != request:
                raise RuntimeError(f"fetcher {client!r} returned outcomes out of request order")
            if outcome.status is OutcomeStatus.EMPTY and fetchers[client].dataset.remembers_empty:
                write_empty_sentinel(
                    backend,
                    request,
                    as_of,
                    clean_vendor_text(outcome.detail),
                    fetchers[client].dataset.empty_version,
                )
            yield outcome
        if next(produced, None) is not None:
            raise RuntimeError(f"fetcher {client!r} returned more outcomes than requests")


def ensure(
    requests: Sequence[BarEnsureRequest],
    fetchers: Mapping[str, Fetcher],
    backend: "StorageBackend",
    as_of: datetime,
) -> Outcomes:
    """Ensure every request; the outcomes are in request order.

    Never raises for EMPTY / NOT_YET / DEFERRED / FAILED (the caller excludes a game or fails the
    job via ``Outcomes.require_all``); the raises are those of :func:`ensure_iter`.
    """
    by_request: dict[BarEnsureRequest, list[Outcome]] = {}
    for outcome in ensure_iter(requests, fetchers, backend, as_of):
        by_request.setdefault(outcome.request, []).append(outcome)
    report = Outcomes(tuple(by_request[request].pop(0) for request in requests))
    logger.info(
        "ensure_done",
        extra={
            "requested": len(requests),
            **{status.value: report.count(status) for status in OutcomeStatus},
            "with_skipped_rows": [
                r.describe() for r in report.results if r.detail.startswith("skipped_rows=")
            ][:10],
        },
    )
    return report

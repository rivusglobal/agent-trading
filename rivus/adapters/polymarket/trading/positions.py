"""Read the configured funder's open Polymarket positions from the data API."""

from __future__ import annotations

import json
import logging
import os
import time
from decimal import Decimal
from functools import partial
from typing import TYPE_CHECKING, Any

from rivus.adapters.local.abandonable_http_adapter import AbandonableHTTPAdapter
from rivus.adapters.local.bounded_caller import BoundedCaller
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.trading.execution.call_abandonment import CallAbandonment
from rivus.core.trading.execution.types import HttpCallBudget, PositionsPageQuery

if TYPE_CHECKING:
    import requests


from typing import ClassVar

from rivus.core.market_data.errors.code import CodedError


class PolymarketPositionsUnavailableError(CodedError, RuntimeError):
    """The positions API did not answer — the caller's position state is unknown."""

    code: ClassVar[str] = "PolymarketPositionsUnavailable"


class PolymarketPositionsSaturatedError(PolymarketPositionsUnavailableError):
    """``POSITIONS_MAX_ABANDONED_READS`` workers are still alive (blocked on the
    network), so no read was attempted. Distinct from a read that failed: until
    a blocked worker ends, EVERY positions read is refused this way, so an
    instrument holding a position stays unmanaged for that long."""

    code: ClassVar[str] = "PolymarketPositionsSaturated"


__all__ = [
    "PolymarketPositionsSaturatedError",
    "PolymarketPositionsUnavailableError",
    "fetch_funder_positions",
    "fetch_open_positions",
    "new_positions_reads",
]

logger = logging.getLogger(__name__)

_DATA_API_BASE = "https://data-api.polymarket.com/v2"

# Pagination: the v2 API is cursor-only. Request pages of this many records and
# follow ``pagination.next_cursor`` until ``has_more`` is false. A read that
# would need more than this many records is refused as unreadable.
# Neither number is measured against the live API (still on the pre-live checklist).
POSITIONS_PAGE_LIMIT = 500
POSITIONS_MAX_RECORDS = 10000
# Request cap, independent of record counts: bounds a read whose pages keep
# coming back short (a server clamping the page size hard) at 100 requests.
POSITIONS_MAX_PAGES = 100

# Startup can afford the slow read; mid-run reads (a rolling successor or an NBA
# game registering) run on the event thread, so they are capped short.
POSITIONS_READ_TIMEOUT_STARTUP_SECONDS = 15.0
POSITIONS_READ_TIMEOUT_MIDRUN_SECONDS = 3.0
# ``requests`` applies connect and read timeouts separately (a single number is
# used for each, so one request can take about twice it). Connecting is capped
# on its own, short; the caller's ``timeout_seconds`` is the read timeout.
POSITIONS_CONNECT_TIMEOUT_SECONDS = 2.0
# Overall budget: the WHOLE paginated read must finish within this many times
# the read timeout; every request gets at most the time remaining.
POSITIONS_READ_DEADLINE_FACTOR = 2.0
# Each page's whole HTTP exchange (DNS, connect, status line, headers, body)
# runs in a ``BoundedCaller`` worker that the caller waits on for at most the
# remaining budget: that is what bounds a socket stall at ANY layer.
# Inside the worker the body is read in ordinary chunks (a 1-byte loop cost
# 1.8 us/byte of CPU) with the deadline checked per chunk, and a body larger
# than the cap is refused (memory bound).
POSITIONS_STREAM_CHUNK_BYTES = 8192
POSITIONS_MAX_BODY_BYTES = 16 * 1024 * 1024
# Positions-read workers alive at once PER CALLER'S LANE (each exchange adapter
# owns one): in flight, or abandoned and still blocked. An abandoned
# worker's socket is shut when the caller gives up, so it normally ends within
# one receive; a worker still inside ``getaddrinfo`` (which nothing can
# interrupt) lives until the resolver answers. Past this many, new reads on that
# lane are refused at once (``PolymarketPositionsSaturatedError``).
POSITIONS_MAX_ABANDONED_READS = 3


def new_positions_reads() -> BoundedCaller:
    """A positions-read lane. Each owner builds its own, so one engine's
    blocked reads cannot refuse another engine's."""
    return BoundedCaller(
        name="polymarket-positions-read",
        max_live_workers=POSITIONS_MAX_ABANDONED_READS,
        unavailable=PolymarketPositionsUnavailableError,
        saturated=PolymarketPositionsSaturatedError,
    )


def _read_body_before(response: requests.Response, deadline: float) -> bytes:
    """The response body, streamed, refusing once the monotonic ``deadline``
    passes. ``requests``' read timeout applies per socket receive, so a server
    dripping a byte a second never trips it; this bounds the WHOLE body."""
    body = bytearray()
    for chunk in response.iter_content(chunk_size=POSITIONS_STREAM_CHUNK_BYTES):
        if time.monotonic() > deadline:
            raise PolymarketPositionsUnavailableError(
                "Polymarket positions response body did not arrive before the read "
                "deadline; refusing a partial read"
            )
        body.extend(chunk)
        if len(body) > POSITIONS_MAX_BODY_BYTES:
            raise PolymarketPositionsUnavailableError(
                f"Polymarket positions response body exceeded {POSITIONS_MAX_BODY_BYTES} bytes"
            )
    return bytes(body)


def _optional_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.split())
    return cleaned or None


def _optional_market_title(raw: dict[str, Any]) -> str | None:
    for key in ("title", "market_title", "question"):
        found = _optional_text(raw.get(key))
        if found is not None:
            return found
    market = raw.get("market")
    if isinstance(market, dict):
        for key in ("question", "title"):
            found = _optional_text(market.get(key))
            if found is not None:
                return found
    return None


def _parse_page(payload: object) -> tuple[list[dict[str, Any]], str | None]:
    """Venue v2 page -> (records in the key shape the reconcilers read, next cursor).

    The only place that knows the v2 wire names (``token_id``, ``current_size``, ``avg_price``,
    ``current_value``).
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise PolymarketPositionsUnavailableError(
            "Polymarket positions response has no data array; holdings unreadable"
        )
    records: list[dict[str, Any]] = []
    for raw in payload["data"]:
        if not isinstance(raw, dict):
            raise PolymarketPositionsUnavailableError(
                f"Polymarket positions record is not a JSON object: {type(raw).__name__}"
            )
        try:
            record: dict[str, Any] = {
                "asset": raw["token_id"],
                "size": raw["current_size"],
                "avgPrice": raw["avg_price"],
                "currentValue": raw["current_value"],
            }
        except KeyError:
            raise PolymarketPositionsUnavailableError(
                "Polymarket positions record is missing a v2 field; holdings unreadable"
            ) from None
        title = _optional_market_title(raw)
        if title is not None:
            record["title"] = title
        outcome = _optional_text(raw.get("outcome") or raw.get("outcome_name"))
        if outcome is not None:
            record["outcome"] = outcome
        records.append(record)
    pagination = payload.get("pagination")
    if not isinstance(pagination, dict) or not isinstance(pagination.get("has_more"), bool):
        raise PolymarketPositionsUnavailableError(
            "Polymarket positions response has no pagination; refusing a possibly partial read"
        )
    next_cursor = pagination.get("next_cursor") if pagination["has_more"] else None
    if pagination["has_more"] and not (isinstance(next_cursor, str) and next_cursor):
        raise PolymarketPositionsUnavailableError(
            "Polymarket positions page has more records but no cursor; refusing a partial read"
        )
    return records, next_cursor


def _fetch_page(
    query: PositionsPageQuery,
    timeout_seconds: tuple[float, float],
    deadline: float,
    abandonment: CallAbandonment,
) -> tuple[list[dict[str, Any]], str | None]:
    """One page, run inside a positions-read lane worker. Every failure is the
    typed ``PolymarketPositionsUnavailableError``: the worker's caller must never see
    an untyped error (a mid-run reconcile handles only the typed one)."""
    import requests

    funder = query.funder
    cursor = query.cursor

    url = f"{_DATA_API_BASE}/positions?user={funder}&limit={POSITIONS_PAGE_LIMIT}" + (
        f"&cursor={cursor}" if cursor else ""
    )
    try:
        # A per-call session whose sockets the caller shuts if it abandons
        # this worker. It still honours HTTPS_PROXY (the engine's egress path).
        with requests.Session() as session:
            transport = AbandonableHTTPAdapter(abandonment)
            session.mount("https://", transport)
            session.mount("http://", transport)
            # Identity encoding only: urllib3 decodes gzip/deflate inside
            # ``iter_content`` and keeps reading raw bytes until the decoder
            # emits output, so a dripping compressed header (e.g. a long gzip
            # FNAME) stalls past the byte-wise deadline. A server that
            # compresses anyway (or sends an EMPTY Content-Encoding) is refused
            # before any of its body is read.
            with session.get(
                url,
                timeout=timeout_seconds,
                stream=True,
                headers={"Accept-Encoding": "identity"},
            ) as response:
                response.raise_for_status()
                encoding = response.headers.get("Content-Encoding", "identity").strip().lower()
                if encoding != "identity":
                    # The server-controlled header value is not echoed.
                    raise PolymarketPositionsUnavailableError(
                        "Polymarket positions response is not identity-encoded; only identity "
                        "is read (a compressed body cannot be bounded by the read deadline)"
                    )
                payload = json.loads(_read_body_before(response, deadline))
        return _parse_page(payload)
    except PolymarketPositionsUnavailableError:
        raise
    except Exception as exc:  # sanctioned: venue HTTP I/O boundary
        err_response = exc.response if isinstance(exc, requests.RequestException) else None
        status = None if err_response is None else err_response.status_code
        logger.exception(
            "polymarket_positions_read_failed",
            extra={
                "error_type": stored_class_name(exc),
                "http_status": status,
                "cursor": cursor,
            },
            exc_info=None,
        )
        # ``from None``: the chained requests error embeds the URL, which
        # carries the funder address, and would reach any traceback logger.
        raise PolymarketPositionsUnavailableError(
            f"Polymarket positions read failed ({stored_class_name(exc)}, http_status={status})"
        ) from None


def fetch_open_positions(
    size_threshold: Decimal, *, timeout_seconds: float, reads: BoundedCaller
) -> list[dict[str, JsonValue]]:
    """The configured funder's (``POLY_FUNDER_ADDRESS``) open positions; see
    :func:`fetch_funder_positions`."""
    configured_funder = os.environ.get("POLY_FUNDER_ADDRESS")
    if configured_funder is None or not configured_funder.strip():
        # Unset, empty or whitespace. Typed, so a mid-run reconcile defers and
        # startup refuses; a bare KeyError would escape the registration hook.
        raise PolymarketPositionsUnavailableError(
            "POLY_FUNDER_ADDRESS is not set; the funder's positions cannot be read"
        )
    return fetch_funder_positions(
        configured_funder.strip(),
        size_threshold,
        timeout_seconds=timeout_seconds,
        reads=reads,
    )


def fetch_funder_positions(
    funder: str, size_threshold: Decimal, *, timeout_seconds: float, reads: BoundedCaller
) -> list[dict[str, JsonValue]]:
    """GET ALL of the funder's open positions, raising when they cannot be read.

    A failed call is never read as "no positions": that is how a restarted engine starts flat while
    a real position is open on the venue. Callers get an explicit
    :class:`PolymarketPositionsUnavailableError` and decide. A partial read is a failed read: pages
    are followed until the venue reports no more (see the constants above). The v2 API has no size
    filter, so ``size_threshold`` is applied here.

    Never logs ``str(exc)`` and never chains the request error: a ``requests``
    error embeds the request URL, which carries ``POLY_FUNDER_ADDRESS``.
    """
    budget = HttpCallBudget(
        connect_seconds=POSITIONS_CONNECT_TIMEOUT_SECONDS,
        read_seconds=timeout_seconds,
        total_seconds=POSITIONS_READ_DEADLINE_FACTOR * timeout_seconds,
    )
    records: list[dict[str, Any]] = []
    seen_assets: set[str] = set()
    cursor: str | None = None
    # One wall-clock budget for the WHOLE read, so pages that each answer just
    # inside ``timeout_seconds`` cannot add up to minutes on the event thread.
    deadline = time.monotonic() + budget.total_seconds
    for _ in range(POSITIONS_MAX_PAGES):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise PolymarketPositionsUnavailableError(
                f"Polymarket positions read exceeded its {POSITIONS_READ_DEADLINE_FACTOR} x "
                f"{timeout_seconds}s deadline; refusing a read that may be incomplete"
            )
        socket_timeouts = (
            min(budget.connect_seconds, remaining),
            min(budget.read_seconds, remaining),
        )
        page, next_cursor = reads.call(
            partial(
                _fetch_page,
                PositionsPageQuery(funder, cursor),
                socket_timeouts,
                deadline,
            ),
            remaining,
        )
        page_assets: set[str] = set()
        for record in page:
            # Typed refusal, never '' standing in for a missing asset.
            asset = record["asset"]
            if not isinstance(asset, str) or not asset:
                raise PolymarketPositionsUnavailableError(
                    "Polymarket positions record has no asset; holdings unreadable"
                )
            page_assets.add(asset)
        if page_assets & seen_assets:
            # An API that ignores ``cursor`` serves the same records again.
            raise PolymarketPositionsUnavailableError(
                "Polymarket positions pagination repeated a record; cursor not honoured"
            )
        seen_assets |= page_assets
        records.extend(page)
        if len(records) > POSITIONS_MAX_RECORDS:
            raise PolymarketPositionsUnavailableError(
                f"Polymarket positions read exceeded {POSITIONS_MAX_RECORDS} records; "
                "refusing a read that may be incomplete"
            )
        if next_cursor is None:
            return [r for r in records if Decimal(str(r["size"])) >= size_threshold]
        cursor = next_cursor
    raise PolymarketPositionsUnavailableError(
        f"Polymarket positions read did not end within {POSITIONS_MAX_PAGES} pages; "
        "refusing a read that may be incomplete"
    )

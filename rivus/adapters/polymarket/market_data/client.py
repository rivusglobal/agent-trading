"""
Polymarket Data Client

Async data client wrapping the Gamma and CLOB APIs for market lookup by
condition_id, price history, trade history, and CLOB market terms.
"""

import asyncio
import json
import logging
import math
import re
import time
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
)

import requests

from rivus.adapters.polymarket.descriptor import POLYMARKET_BUCKET
from rivus.adapters.polymarket.market_data.constant import (
    POLYMARKET_ACTIVITY_TYPE_REDEEM,
    POLYMARKET_ACTIVITY_TYPE_TRADE,
    POLYMARKET_CONDITION_ID_PATTERN,
    POLYMARKET_DATA_API_MAX_CONDITIONS,
    POLYMARKET_DATA_API_MAX_PAGES,
    POLYMARKET_DATA_API_PAGE_LIMIT,
    POLYMARKET_DATA_API_URL,
    POLYMARKET_FILTERED_READ_TRANSIENT_4XX,
    POLYMARKET_GAMMA_CONDITION_IDS_BATCH_SIZE,
    POLYMARKET_HOLDING_MAX_DECIMAL_PLACES,
    POLYMARKET_HOLDING_MAX_FUTURE_SKEW_SECONDS,
    POLYMARKET_HOLDING_MAX_SHARES,
    POLYMARKET_PRICES_MAX_SPAN_SECONDS,
    POLYMARKET_TRADES_FEED_HORIZON_SECONDS,
    POLYMARKET_TRADES_MAX_ATTEMPTS,
    POLYMARKET_TRADES_REQUEST_TIMEOUT_SECONDS,
    POLYMARKET_TRADES_RETRY_BASE_SECONDS,
    POLYMARKET_TRADES_RETRY_MAX_SECONDS,
    POLYMARKET_WALLET_HOLDINGS_MAX_ROWS,
)
from rivus.adapters.polymarket.market_data.errors import (
    PolymarketDataApiRejectedError,
    PolymarketFeedHorizonError,
    PolymarketPriceResolutionError,
)
from rivus.adapters.polymarket.market_data.trade_types import PolymarketTrade
from rivus.adapters.polymarket.market_data.types import (
    GammaMarketTagRow,
    PolymarketDataApiPage,
)
from rivus.adapters.polymarket.market_data.venue_resolution import parse_gamma_venue_resolution
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fetch.errors import TransientVenueError
from rivus.core.market_data.fetch.governor import retry_policy_for_bucket
from rivus.core.market_data.fetch.retry import (
    RETRY_AFTER_HEADER,
    RetryHooks,
    parse_retry_after_seconds,
    raise_for_venue_status,
    retry_transient,
)
from rivus.core.prediction_markets.contracts.venue_resolution import VenueResolution
from rivus.core.prediction_markets.contracts.venue_resolution_lookup import VenueResolutionLookup
from rivus.core.prediction_markets.data.errors import (
    DataApiInvalidPayloadError,
    DataApiRetriesExhaustedError,
)
from rivus.core.prediction_markets.data.venue_side import VenueSide
from rivus.core.prediction_markets.data.wallet_holding import WalletHolding
from rivus.core.prediction_markets.data.wallet_holdings import WalletHoldings
from rivus.core.prediction_markets.data.wallet_position import WalletPosition
from rivus.core.prediction_markets.data.wallet_position_event import WalletPositionEvent
from rivus.core.prediction_markets.data.wallet_position_event_type import WalletPositionEventType
from rivus.core.prediction_markets.data.wallet_trade import WalletTrade
from rivus.core.prediction_markets.discovery.constant import GAMMA_API_URL as GAMMA_API_URL

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

if TYPE_CHECKING:
    from rivus.core.market_data.fetch.governor import JobRequestGovernor

CLOB_API_URL = "https://clob.polymarket.com"

# The same 5s the sync midpoint read has always allowed.
_CLOB_MIDPOINT_TIMEOUT_SECONDS = 5.0
_MIDPOINT_ERROR_BODY_CHARS = 200

# A taker BUY of the NO token is the YES-equivalent SELL (and vice versa).
_HOLDING_QUANTUM = Decimal(1).scaleb(-POLYMARKET_HOLDING_MAX_DECIMAL_PLACES)
_FLIPPED_SIDE = {"BUY": "sell", "SELL": "buy"}


def _required_str(row: Dict[str, Any], key: str) -> str:
    """``row[key]`` as a non-empty string, or raise."""
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Polymarket Data API row is missing {key}")
    return value


_FINITE_DECIMAL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE]([+-]?\d+))?$")
_MAX_DECIMAL_EXP_DIGITS = 15


def _bounded_decimal(value: object, bound: Decimal) -> Decimal | None:
    """``value`` as a Decimal of magnitude at most ``bound`` rounded to
    ``POLYMARKET_HOLDING_MAX_DECIMAL_PLACES``, or ``None`` for null, bool, non-numeric,
    non-finite (NaN, infinity) or out-of-bound (e.g. ``1e999999999``) input, which a caller
    counts as invalid."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None  # a bare NaN or Infinity is valid JSON to Python's parser
    if isinstance(value, (int, float)) and abs(value) > bound:
        return None  # before str(): a huge JSON int would not even stringify
    if isinstance(value, str):
        text = value.strip()
        match = _FINITE_DECIMAL_RE.fullmatch(text)
        if match is None:
            return None
        exp = match.group(1)
        if exp is not None and len(exp.lstrip("+-0")) > _MAX_DECIMAL_EXP_DIGITS:
            return None
        number = Decimal(text)
    else:
        number = Decimal(str(value))
    # Compare, never ``abs()``: arithmetic on an exponent like 1e999999999 overflows the context.
    if not number.is_finite() or not -bound <= number <= bound:
        return None
    return number.quantize(_HOLDING_QUANTUM)


def _epoch_seconds(value: object) -> int | None:
    """``value`` as whole epoch seconds: an int or an integral float; never a bool."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    return int(value)


class PolymarketDataClient:
    """Polymarket market data client.

    Fetches markets by condition_id, price history, trade history, and CLOB
    market terms from the Gamma and CLOB APIs.
    """

    def __init__(
        self,
        request_governor: "JobRequestGovernor | None" = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """``clock`` returns epoch seconds; it anchors the trade-feed horizon check only."""
        self._session: Optional[requests.Session] = None
        self._connected = False
        self._request_governor = request_governor
        self._clock = clock

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def request_governor(self) -> "JobRequestGovernor | None":
        return self._request_governor

    async def connect(self, *args, **kwargs) -> None:
        """Initialize HTTP session."""
        self._session = requests.Session()
        self._connected = True
        logger.info("PolymarketDataClient connected")

    async def get_market_orderbook(self, condition_id: str) -> dict:
        """Fetch orderbook (placeholder — Gamma API does not provide orderbooks)."""
        return {}

    async def disconnect(self) -> None:
        """Close HTTP session."""
        if self._session:
            self._session.close()
            self._session = None
        self._connected = False
        logger.info("PolymarketDataClient disconnected")

    async def resolve_clob_tokens(self, condition_id: str) -> Optional[Tuple[str, str]]:
        """Public: resolve a condition_id → ``(yes_token_id, no_token_id)``.

        Ensures the HTTP session is connected (reusing the client's own
        ``connect()`` lifecycle), then runs the blocking CLOB fetch off-thread.
        Returns ``None`` when the market is missing or the payload has no token
        pair. A connection failure, a timeout, or HTTP 408/429/5xx propagates:
        that is a venue outage, not an unresolved market. Callers must treat
        ``None`` as "unresolvable" and never synthesize.
        """
        if self._session is None:
            await self.connect()
        return await asyncio.to_thread(self._fetch_clob_tokens, condition_id)

    async def lookup_venue_resolution(self, condition_id: str) -> VenueResolutionLookup:
        """The venue's own terminal answer for a resolved market, tri-state (never synthetic).

        Callers use ``resolution.paid_out(held_token_id)``; only ``parse_gamma_venue_resolution``
        sees the payout vector. Does not query ``/markets/{id}``: it takes Gamma's
        numeric id and returns HTTP 400 for a ``0x`` condition id (see
        :meth:`_fetch_resolved_market`).

        ``ABSENT``: not yet resolved, or a payload shape the adapter refuses (reason logged); one
        status because ``PAYOUT_VECTOR_NOT_DECIDABLE`` covers both.
        ``UNREACHABLE`` (with error text): a transient fault surviving the shared backoff, or a
        permanent transport failure. An outage is never reported as missing coverage.
        """
        if self._session is None:
            await self.connect()
        try:
            raw = await asyncio.to_thread(self._fetch_resolved_market_with_retry, condition_id)
        except (
            requests.exceptions.RequestException,
            TransientVenueError,
            ConnectionError,
        ) as exc:
            logger.warning("Gamma resolution fetch error for %s: %s", condition_id, exc)
            return VenueResolutionLookup.unreachable(f"{stored_class_name(exc)}: {exc}")
        if raw is None:
            return VenueResolutionLookup.absent()
        resolution = parse_gamma_venue_resolution(raw)
        if resolution is None:
            return VenueResolutionLookup.absent()
        return VenueResolutionLookup.resolved(resolution)

    async def lookup_venue_resolutions(
        self, condition_ids: Sequence[str]
    ) -> dict[str, VenueResolutionLookup]:
        """Public: :meth:`lookup_venue_resolution` for many ids in ONE Gamma request.

        Keys of the result are the de-duplicated, lower-cased input ids. Rows are
        associated to ids only through each row's ``conditionId`` (Gamma's response
        order is not the request order). Per id: no row -> ``ABSENT``; a row the
        boundary adapter refuses -> ``ABSENT`` for that id only; otherwise
        ``RESOLVED``. A fault that survives the retry budget, or a 200 whose body
        is not a list, is ``UNREACHABLE`` for every id in the batch —
        never ``ABSENT``.

        Raises ``ValueError`` for more than ``POLYMARKET_GAMMA_CONDITION_IDS_BATCH_SIZE``
        distinct ids: callers chunk, the client never silently splits.
        """
        ids = list(dict.fromkeys(cid.lower() for cid in condition_ids))
        if len(ids) > POLYMARKET_GAMMA_CONDITION_IDS_BATCH_SIZE:
            raise ValueError(
                f"{len(ids)} condition ids exceed the Gamma batch size "
                f"{POLYMARKET_GAMMA_CONDITION_IDS_BATCH_SIZE}"
            )
        if not ids:
            return {}
        if self._session is None:
            await self.connect()
        try:
            body = await asyncio.to_thread(
                self._retry_gamma_resolution_fetch, lambda: self._fetch_resolved_markets(ids)
            )
        except (
            requests.exceptions.RequestException,
            TransientVenueError,
            ConnectionError,
        ) as exc:
            logger.warning(
                "Gamma batch resolution fetch error", extra={"batch": len(ids), "error": str(exc)}
            )
            detail = f"{stored_class_name(exc)}: {exc}"
            return {cid: VenueResolutionLookup.unreachable(detail) for cid in ids}
        parsed, malformed = self._batch_body_rows(body)
        if malformed is not None:
            logger.warning(
                "Gamma batch resolution malformed", extra={"batch": len(ids), "detail": malformed}
            )
            return {cid: VenueResolutionLookup.unreachable(malformed) for cid in ids}
        if len(parsed) == len(ids):
            logger.warning("polymarket_gamma_batch_page_full", extra={"batch": len(ids)})
        rows = {row["conditionId"].lower(): row for row in parsed}
        result: dict[str, VenueResolutionLookup] = {}
        for cid in ids:
            row = rows.get(cid)
            resolution = None if row is None else parse_gamma_venue_resolution(row)
            result[cid] = (
                VenueResolutionLookup.absent()
                if resolution is None
                else VenueResolutionLookup.resolved(resolution)
            )
        return result

    async def lookup_gamma_markets_with_tags(
        self, condition_ids: Sequence[str]
    ) -> dict[str, GammaMarketTagRow]:
        """Fetch Gamma ``/markets`` rows with ``include_tag=true`` for a batch of condition IDs.

        Queries ``closed=true`` first and queries ``closed=false`` for any unmatched IDs
        because Gamma defaults to active markets only when ``closed`` is omitted. Returns
        typed :class:`GammaMarketTagRow` projections keyed by lowercased ``conditionId``.
        """
        ids = list(dict.fromkeys(cid.lower() for cid in condition_ids))
        if len(ids) > POLYMARKET_GAMMA_CONDITION_IDS_BATCH_SIZE:
            raise ValueError(
                f"{len(ids)} condition ids exceed the Gamma batch size "
                f"{POLYMARKET_GAMMA_CONDITION_IDS_BATCH_SIZE}"
            )
        if not ids:
            return {}
        if self._session is None:
            await self.connect()

        rows: dict[str, GammaMarketTagRow] = {}
        for closed_flag in (True, False):
            pending = [cid for cid in ids if cid not in rows]
            if not pending:
                break
            body = await asyncio.to_thread(
                self._retry_gamma_resolution_fetch,
                partial(
                    self._fetch_gamma_markets_batch,
                    pending,
                    closed=closed_flag,
                    include_tag=True,
                ),
            )
            parsed, malformed = self._batch_body_rows(body)
            if malformed is not None:
                raise DataApiInvalidPayloadError(malformed)
            for row in parsed:
                projected = GammaMarketTagRow.from_gamma_row(row)
                if projected is not None:
                    rows[projected.condition_id] = projected
        return rows

    @staticmethod
    def _batch_body_rows(body: JsonValue) -> tuple[list[dict[str, Any]], Optional[str]]:
        """The rows of a 200 batch body and ``None``, or ``[]`` and why it cannot be read as rows.

        A malformed body is not coverage information, so the caller reports the whole
        batch ``UNREACHABLE`` rather than guessing per row.
        """
        if not isinstance(body, list):
            return [], f"Gamma batch resolution body is {type(body).__name__}, not a list"
        rows: list[dict[str, Any]] = []
        for row in body:
            if not isinstance(row, dict):
                return [], f"Gamma batch resolution row is {type(row).__name__}, not an object"
            if not isinstance(row.get("conditionId"), str):
                return [], "Gamma batch resolution row has a missing or non-string conditionId"
            rows.append(row)
        return rows, None

    async def get_venue_resolution(self, condition_id: str) -> Optional[VenueResolution]:
        """Public: the resolution from :meth:`lookup_venue_resolution`, or ``None``.

        The None-tolerant shim the live/paper callers were written against — both
        paper adapters wrap this call in a bare ``except Exception``, so a raise
        here would be swallowed and silently degrade to "leave the position open".
        The tri-state is therefore carried in the return value of
        :meth:`lookup_venue_resolution`, never thrown.

        ``None`` here still means all three of "not resolved", "payload refused"
        and "venue unreachable" — a caller that must tell an outage apart from
        absence calls :meth:`lookup_venue_resolution` instead.
        """
        return (await self.lookup_venue_resolution(condition_id)).resolution

    async def get_price_history(
        self,
        token_id: str,
        start_ts: int,
        end_ts: int,
        fidelity: int,
    ) -> List[Tuple[int, float]]:
        """``(unix_ts, price)`` samples of one token from Data API v2 ``/prices-history``.

        ``fidelity`` is the sample spacing in MINUTES. The venue thins history as it ages, and a
        ``bucketSeconds`` request silently returns only the part it still has at that spacing, so
        each window is also read at the venue's own spacing (which covers all of it) and a result
        that starts later, or is coarser than asked, raises
        :class:`PolymarketPriceResolutionError`. ``[]`` means the venue has no history at all.
        """
        if self._session is None:
            raise RuntimeError("PolymarketDataClient.get_price_history called before connect()")
        return await asyncio.to_thread(
            self._fetch_price_history, token_id, start_ts, end_ts, fidelity * 60
        )

    def _fetch_price_history(
        self, token_id: str, start_ts: int, end_ts: int, bucket_seconds: int
    ) -> List[Tuple[int, float]]:
        prices: dict[int, float] = {}
        for chunk_start in range(start_ts, end_ts, POLYMARKET_PRICES_MAX_SPAN_SECONDS):
            window: dict[str, str | int] = {
                "tokenId": token_id,
                "start": chunk_start,
                "end": min(chunk_start + POLYMARKET_PRICES_MAX_SPAN_SECONDS, end_ts),
            }
            covering = self._price_points(window)
            points = self._price_points({**window, "bucketSeconds": bucket_seconds})
            coarsest = max((spacing for _, _, spacing in points), default=0)
            missing_head = bool(covering) and (
                not points or points[0][0] - covering[0][0] > max(covering[0][2], bucket_seconds)
            )
            if missing_head or coarsest > bucket_seconds:
                raise PolymarketPriceResolutionError(
                    token_id,
                    bucket_seconds,
                    max(coarsest, covering[0][2] if covering else 0),
                )
            prices.update((ts, price) for ts, price, _ in points)
        return sorted(prices.items())

    def _price_points(self, params: dict[str, str | int]) -> List[Tuple[int, float, int]]:
        """``(timestamp, price, resolution_seconds)`` rows, oldest first; 0 = a raw observation."""
        points: List[Tuple[int, float, int]] = []
        for page in self._iter_data_api_pages(
            f"{POLYMARKET_DATA_API_URL}/prices-history",
            params,
            what="price history page",
            where=f"token {params['tokenId']!r}",
        ):
            for row in page.rows:
                ts, price, spacing = (
                    row.get("timestamp"),
                    row.get("price"),
                    row.get("resolution_seconds"),
                )
                if (
                    not isinstance(ts, int)
                    or not isinstance(spacing, int)
                    or not isinstance(price, (int, float))
                    or not 0 <= price <= 1
                ):
                    raise DataApiInvalidPayloadError(
                        f"Polymarket price history row does not parse: {row!r}"
                    )
                points.append((ts, float(price), spacing))
        return sorted(points)

    async def get_trades(
        self,
        condition_id: str,
        yes_token_id: str,
        start_ts: int,
        end_ts: int,
    ) -> List[PolymarketTrade]:
        """Fetch complete public YES-token trades in ``[start_ts, end_ts)``.

        Data API v2 ``/trades?condition=`` serves the market's taker trades
        newest-first over a fixed three-year window and ignores ``start``/``end``,
        so the feed is cursor-paged from the newest trade
        until a page reaches a trade older than ``start_ts`` (or the feed ends),
        then locally filtered to the half-open window, deduplicated by stable
        identity and returned in deterministic sorted order. Page ordering is
        verified, not assumed.
        """
        return await self._get_trades(condition_id, yes_token_id, None, start_ts, end_ts)

    async def get_trades_combined(
        self,
        condition_id: str,
        yes_token_id: str,
        no_token_id: str,
        start_ts: int,
        end_ts: int,
    ) -> List[PolymarketTrade]:
        """Every public taker trade of BOTH tokens in ``[start_ts, end_ts)``, as YES-equivalent.

        Same paging/completeness proof as :meth:`get_trades` (one request set already returns
        both tokens). A NO-token row is a separate trade (0 shared transaction hashes with the
        YES-taker rows) and is kept with ``price = 1 - q`` and the
        side flipped (a BUY of NO is a SELL of YES); ``asset_id`` keeps the ORIGINAL token so
        provenance survives. Order: ``(timestamp, YES before NO, stable_identity, ...)`` -- the
        venue gives whole-second timestamps and no intra-second sequence, so YES-before-NO is a
        documented convention, not a recovered order. A row on any third token fails loudly.
        """
        if not no_token_id or no_token_id == yes_token_id:
            raise ValueError("no_token_id must be non-empty and differ from yes_token_id")
        return await self._get_trades(condition_id, yes_token_id, no_token_id, start_ts, end_ts)

    async def _get_trades(
        self,
        condition_id: str,
        yes_token_id: str,
        no_token_id: Optional[str],
        start_ts: int,
        end_ts: int,
    ) -> List[PolymarketTrade]:
        if self._session is None:
            raise RuntimeError("PolymarketDataClient.get_trades called before connect()")
        if not condition_id:
            raise ValueError("condition_id must be non-empty")
        if not yes_token_id:
            raise ValueError("yes_token_id must be non-empty")
        if end_ts <= start_ts:
            raise ValueError(
                f"Polymarket trade window must be non-empty, got [{start_ts}, {end_ts})"
            )
        horizon_start_ts = int(self._clock()) - POLYMARKET_TRADES_FEED_HORIZON_SECONDS
        if start_ts < horizon_start_ts:
            raise PolymarketFeedHorizonError(condition_id, start_ts, horizon_start_ts)

        raw_rows = await asyncio.to_thread(
            self._fetch_all_trade_rows, condition_id, start_ts, end_ts
        )
        normalized: dict[str, PolymarketTrade] = {}
        for row in raw_rows:
            trade = self._normalize_trade_row(row, condition_id, yes_token_id, no_token_id)
            if trade is None:
                continue
            epoch_second = int(trade.timestamp.timestamp())
            if epoch_second < start_ts or epoch_second >= end_ts:
                continue
            normalized[trade.stable_identity] = trade
        return sorted(
            normalized.values(),
            key=lambda trade: (
                trade.timestamp,
                trade.asset_id != yes_token_id,  # YES before NO within a second (convention)
                trade.stable_identity,
                trade.price,
                trade.size,
                trade.side,
            ),
        )

    async def get_wallet_trade_activity(
        self,
        wallet: str,
        start_ts: int,
        end_ts: int,
    ) -> List[WalletTrade]:
        """Every TRADE fill of ``wallet`` in ``[start_ts, end_ts)``, oldest-first.

        Cursor-pages ``/v2/activity?user=<wallet>&type=TRADE`` (``sort_direction=ASC``)
        until ``has_more`` is false. The half-open window maps onto the API's
        closed ``[start, end]`` filter as ``start=start_ts`` / ``end=end_ts - 1``.
        There is no reachable-row ceiling, so history is never truncated.
        """
        if self._session is None:
            raise RuntimeError(
                "PolymarketDataClient.get_wallet_trade_activity called before connect()"
            )
        if not wallet:
            raise ValueError("wallet must be non-empty")
        if end_ts <= start_ts:
            raise ValueError(
                f"Polymarket activity window must be non-empty, got [{start_ts}, {end_ts})"
            )
        rows = await asyncio.to_thread(
            self._fetch_all_activity_rows,
            wallet,
            start_ts,
            end_ts,
            POLYMARKET_ACTIVITY_TYPE_TRADE,
        )
        trades = [self._parse_wallet_trade_row(row, wallet) for row in rows]
        in_window = [t for t in trades if start_ts <= int(t.timestamp.timestamp()) < end_ts]
        return sorted(in_window, key=lambda t: t.timestamp)

    async def get_wallet_position_events(
        self,
        wallet: str,
        start_ts: int,
        end_ts: int,
    ) -> List[WalletPositionEvent]:
        """Every SPLIT / MERGE / CONVERSION row of ``wallet`` in ``[start_ts, end_ts)``,
        oldest-first: the activity that changes holdings without being a fill.

        Same paging and window mapping as :meth:`get_wallet_trade_activity`. A row of
        another wallet, with an unknown type, or with a non-positive size raises.
        """
        if self._session is None:
            raise RuntimeError(
                "PolymarketDataClient.get_wallet_position_events called before connect()"
            )
        if not wallet:
            raise ValueError("wallet must be non-empty")
        if end_ts <= start_ts:
            raise ValueError(
                f"Polymarket activity window must be non-empty, got [{start_ts}, {end_ts})"
            )
        rows = await asyncio.to_thread(
            self._fetch_all_activity_rows,
            wallet,
            start_ts,
            end_ts,
            ",".join(WalletPositionEventType),
        )
        events = [self._parse_wallet_position_event_row(row, wallet) for row in rows]
        in_window = [e for e in events if start_ts <= int(e.timestamp.timestamp()) < end_ts]
        return sorted(in_window, key=lambda e: e.timestamp)

    async def get_condition_id_of_token(self, token_id: str) -> str:
        """The lowercased condition id of the market that issued ``token_id`` (CLOB
        ``/markets-by-token``); raises on an unknown token."""
        if self._session is None:
            raise RuntimeError(
                "PolymarketDataClient.get_condition_id_of_token called before connect()"
            )
        response = await asyncio.to_thread(
            self._session.get,
            f"{CLOB_API_URL}/markets-by-token/{token_id}",
            timeout=POLYMARKET_TRADES_REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return str(response.json()["condition_id"]).lower()

    def _fetch_all_activity_rows(
        self, wallet: str, start_ts: int, end_ts: int, activity_types: str
    ) -> List[Dict[str, Any]]:
        """Cursor-page one wallet's activity of the comma-joined ``activity_types``."""
        params: Dict[str, Any] = {
            "user": wallet,
            "type": activity_types,
            "start": start_ts,
            "end": end_ts - 1,
            "sort_direction": "ASC",
            "limit": POLYMARKET_DATA_API_PAGE_LIMIT,
        }
        rows: list[Dict[str, Any]] = []
        for page in self._iter_data_api_pages(
            f"{POLYMARKET_DATA_API_URL}/activity",
            params,
            what="activity page",
            where=f"wallet {wallet!r}",
        ):
            rows.extend(page.rows)
        return rows

    async def get_wallet_positions(
        self, wallet: str, condition_ids: frozenset[str]
    ) -> List[WalletPosition]:
        """``wallet``'s current holdings in exactly ``condition_ids``.

        Cursor-paged ``/v2/positions?user=&condition=<ids>&filter_amount=0``
        (status defaults to ``OPEN``, the superset that includes redeemable
        winners). A row outside the asked markets, or of another wallet, raises.
        """
        rows = await asyncio.to_thread(
            self._get_filtered_rows,
            "positions",
            {
                "user": wallet,
                "filter_amount": 0,
            },
            wallet,
            condition_ids,
        )
        result: list[WalletPosition] = []
        for row in rows:
            size = Decimal(str(row["current_size"]))
            redeemable = row["redeemable"]
            if not size.is_finite() or size < 0 or not isinstance(redeemable, bool):
                raise ValueError(
                    f"Polymarket positions row has current_size {row['current_size']!r} / "
                    f"redeemable {redeemable!r}; expected a finite size >= 0 and a boolean"
                )
            result.append(
                WalletPosition(
                    condition_id=_required_str(row, "condition_id").lower(),
                    asset=_required_str(row, "token_id"),
                    size=size,
                    redeemable=redeemable,
                )
            )
        return result

    async def get_wallet_holdings(self, wallet: str) -> WalletHoldings:
        """ALL of ``wallet``'s current holdings, with entry price and last-event time.

        Cursor-paged ``/v2/positions?user=&filter_amount=0`` with no market filter (status
        defaults to ``OPEN``, the superset that includes redeemable winners). The v2 row
        carries ``avg_price`` and ``last_event_at``.
        A row of another wallet, without a condition or token id, or a repeated
        (condition, token) pair raises (rows are never summed). A row with an unusable value
        (null or non-numeric size or ``avg_price``, price outside [0, 1], ``last_event_at``
        not an integral epoch second in ``(0, now + skew]``, non-boolean ``redeemable``) is
        dropped and counted; a zero-size row is dropped and counted separately.
        """
        if not wallet:
            raise ValueError("wallet must be non-empty")
        rows: list[Dict[str, Any]] = []
        for page in self._iter_data_api_pages(
            f"{POLYMARKET_DATA_API_URL}/positions",
            {"user": wallet, "filter_amount": 0, "limit": POLYMARKET_DATA_API_PAGE_LIMIT},
            what="positions page",
            where=f"wallet {wallet!r}",
        ):
            rows.extend(page.rows)
            if len(rows) > POLYMARKET_WALLET_HOLDINGS_MAX_ROWS:
                raise ValueError(
                    f"wallet {wallet!r} reports more than {POLYMARKET_WALLET_HOLDINGS_MAX_ROWS} "
                    "positions rows"
                )
        latest_allowed = int(self._clock()) + POLYMARKET_HOLDING_MAX_FUTURE_SKEW_SECONDS
        holdings: list[WalletHolding] = []
        seen: set[tuple[str, str]] = set()
        n_invalid = 0
        n_zero_size = 0
        for row in rows:
            owner = row.get("proxy_wallet")
            if not isinstance(owner, str) or owner.lower() != wallet.lower():
                raise ValueError(f"Polymarket positions row belongs to {owner!r}, not {wallet!r}")
            condition_id = _required_str(row, "condition_id").lower()
            asset = _required_str(row, "token_id")
            if not re.fullmatch(POLYMARKET_CONDITION_ID_PATTERN, condition_id):
                n_invalid += 1
                continue
            if (condition_id, asset) in seen:
                raise ValueError(
                    f"Polymarket positions repeated token {asset!r} of market "
                    f"{condition_id!r}; rows are never summed"
                )
            seen.add((condition_id, asset))
            size = _bounded_decimal(row.get("current_size"), POLYMARKET_HOLDING_MAX_SHARES)
            avg_price = _bounded_decimal(row.get("avg_price"), Decimal(1))
            last_event = _epoch_seconds(row.get("last_event_at"))
            redeemable = row.get("redeemable")
            if (
                size is None
                or size < 0
                or avg_price is None
                or not Decimal("0") <= avg_price <= Decimal("1")
                or last_event is None
                or not 0 < last_event <= latest_allowed
                or not isinstance(redeemable, bool)
            ):
                n_invalid += 1
                continue
            if size == 0:
                n_zero_size += 1
                continue
            holdings.append(
                WalletHolding(
                    condition_id=condition_id,
                    asset=asset,
                    size=size,
                    avg_price=avg_price,
                    last_event_at=datetime.fromtimestamp(last_event, tz=timezone.utc),
                    redeemable=redeemable,
                )
            )
        if n_invalid or n_zero_size:
            logger.warning(
                "polymarket_wallet_holdings_rows_dropped",
                extra={"n_invalid_rows": n_invalid, "n_zero_size_rows": n_zero_size},
            )
        return WalletHoldings(tuple(holdings), n_invalid, n_zero_size)

    async def get_wallet_redeemed_conditions(
        self, wallet: str, condition_ids: frozenset[str]
    ) -> frozenset[str]:
        """The lowercased ids among ``condition_ids`` in which ``wallet`` has a REDEEM row."""
        rows = await asyncio.to_thread(
            self._get_filtered_rows,
            "activity",
            {
                "user": wallet,
                "type": POLYMARKET_ACTIVITY_TYPE_REDEEM,
            },
            wallet,
            condition_ids,
        )
        if any(row.get("type") != POLYMARKET_ACTIVITY_TYPE_REDEEM for row in rows):
            raise ValueError("Polymarket REDEEM activity read returned a non-REDEEM row")
        return frozenset(_required_str(row, "condition_id").lower() for row in rows)

    def _get_filtered_rows(
        self,
        endpoint: str,
        params: Dict[str, Any],
        wallet: str,
        condition_ids: frozenset[str],
    ) -> List[Dict[str, Any]]:
        """Every row of a market-filtered Data API read; raise if a row is off-filter."""
        if not condition_ids:
            raise ValueError(f"Polymarket {endpoint} read needs at least one condition id")
        rows: list[Dict[str, Any]] = []
        ordered = sorted(condition_ids)
        try:
            # One code path for any market count: the API caps ``condition`` at
            # POLYMARKET_DATA_API_MAX_CONDITIONS ids, so the set is read in chunks.
            for start in range(0, len(ordered), POLYMARKET_DATA_API_MAX_CONDITIONS):
                chunk = ordered[start : start + POLYMARKET_DATA_API_MAX_CONDITIONS]
                for page in self._iter_data_api_pages(
                    f"{POLYMARKET_DATA_API_URL}/{endpoint}",
                    {
                        **params,
                        "condition": ",".join(chunk),
                        "limit": POLYMARKET_DATA_API_PAGE_LIMIT,
                    },
                    what=f"{endpoint} page",
                    where=f"wallet {wallet!r}, {len(chunk)} of {len(ordered)} markets",
                ):
                    rows.extend(page.rows)
        except requests.exceptions.HTTPError as exc:
            # Boundary: 408/429/5xx were already retried (and end as RuntimeError); any
            # other 4xx is the request itself, so it is typed and never retried.
            status = None if exc.response is None else exc.response.status_code
            if (
                status is not None
                and 400 <= status < 500
                and status not in POLYMARKET_FILTERED_READ_TRANSIENT_4XX
            ):
                raise PolymarketDataApiRejectedError(endpoint, status) from exc
            raise
        for row in rows:
            owner = row.get("proxy_wallet")
            if not isinstance(owner, str) or owner.lower() != wallet.lower():
                raise ValueError(f"Polymarket {endpoint} row belongs to {owner!r}, not {wallet!r}")
            if _required_str(row, "condition_id").lower() not in condition_ids:
                raise ValueError(
                    f"Polymarket {endpoint} row is in market {row['condition_id']!r}, outside "
                    "the market filter (filter not honoured)"
                )
        return rows

    @staticmethod
    def _parse_wallet_trade_row(row: Dict[str, Any], wallet: str) -> WalletTrade:
        """Validate one ``/activity`` TRADE row or raise (never skip, never default)."""
        if row.get("type") != POLYMARKET_ACTIVITY_TYPE_TRADE:
            raise ValueError(f"Polymarket activity row is not a TRADE: {row.get('type')!r}")
        proxy_wallet = row.get("proxy_wallet")
        if not isinstance(proxy_wallet, str) or proxy_wallet.lower() != wallet.lower():
            raise ValueError(f"Polymarket activity row belongs to {proxy_wallet!r}, not {wallet!r}")
        raw_timestamp = PolymarketDataClient._parse_trade_row_timestamp(row)
        # A missing key raises KeyError and a non-numeric value InvalidOperation:
        # both loud, neither defaulted.
        price = Decimal(str(row["price"]))
        size = Decimal(str(row["size"]))
        if not price.is_finite() or price <= 0 or price > 1:
            raise ValueError(f"Polymarket activity TRADE price {price} outside (0, 1]")
        if not size.is_finite() or size <= 0:
            raise ValueError(f"Polymarket activity TRADE size must be positive, got {size}")
        if size > POLYMARKET_HOLDING_MAX_SHARES:
            raise ValueError(
                f"Polymarket activity TRADE size {size} exceeds {POLYMARKET_HOLDING_MAX_SHARES}"
            )
        return WalletTrade(
            timestamp=datetime.fromtimestamp(raw_timestamp, tz=timezone.utc),
            condition_id=_required_str(row, "condition_id"),
            asset=_required_str(row, "token_id"),
            outcome=_required_str(row, "outcome"),
            side=VenueSide(row["side"]),
            price=price,
            size=size,
            transaction_hash=_required_str(row, "transaction_hash"),
        )

    @staticmethod
    def _parse_wallet_position_event_row(row: Dict[str, Any], wallet: str) -> WalletPositionEvent:
        """Validate one ``/activity`` SPLIT / MERGE / CONVERSION row or raise."""
        event_type = WalletPositionEventType(str(row["type"]))
        proxy_wallet = row.get("proxy_wallet")
        if not isinstance(proxy_wallet, str) or proxy_wallet.lower() != wallet.lower():
            raise ValueError(f"Polymarket activity row belongs to {proxy_wallet!r}, not {wallet!r}")
        raw_timestamp = PolymarketDataClient._parse_trade_row_timestamp(row)
        size = Decimal(str(row["size"]))
        if not size.is_finite() or size <= 0:
            raise ValueError(f"Polymarket activity {event_type} size must be positive, got {size}")
        if size > POLYMARKET_HOLDING_MAX_SHARES:
            raise ValueError(
                f"Polymarket activity {event_type} size {size} exceeds "
                f"{POLYMARKET_HOLDING_MAX_SHARES}"
            )
        price = Decimal(str(row["price"]))
        if not price.is_finite() or price < 0 or price > 1:
            raise ValueError(f"Polymarket activity {event_type} price {price} outside [0, 1]")
        return WalletPositionEvent(
            timestamp=datetime.fromtimestamp(raw_timestamp, tz=timezone.utc),
            condition_id=_required_str(row, "condition_id"),
            event_type=event_type,
            size=size,
            price=price,
            usdc_size=Decimal(str(row["usdc_size"])),
            transaction_hash=_required_str(row, "transaction_hash"),
        )

    def _fetch_all_trade_rows(
        self,
        condition_id: str,
        start_ts: int,
        end_ts: int,
    ) -> List[Dict[str, Any]]:
        """Cursor-page one condition's taker trades newest-first, back to ``start_ts``.

        Returns the rows of every page read, which may include rows outside
        ``[start_ts, end_ts)`` (the caller filters). Reading stops after the first
        page whose oldest trade is older than ``start_ts`` (all later pages are
        older still) or when the feed ends. Per-page and cross-page ordering is
        verified (non-increasing ``timestamp``) and a violation raises.
        """
        params: Dict[str, Any] = {
            "condition": condition_id,
            "taker_only": "true",
            "limit": POLYMARKET_DATA_API_PAGE_LIMIT,
            # The venue serves an identical URL from a 300 s cache, so a live poll would
            # see new trades only every 5 minutes.
            "_": time.time_ns(),
        }
        rows: list[Dict[str, Any]] = []
        previous_oldest_ts: Optional[int] = None
        for page_number, page in enumerate(
            self._iter_data_api_pages(
                f"{POLYMARKET_DATA_API_URL}/trades",
                params,
                what="trade page",
                where=f"condition {condition_id!r}",
            )
        ):
            timestamps = [self._parse_trade_row_timestamp(row) for row in page.rows]
            for newer_ts, older_ts in zip(timestamps, timestamps[1:], strict=False):
                if older_ts > newer_ts:
                    raise ValueError(
                        "Polymarket Data API returned out-of-order trades for condition "
                        f"{condition_id!r}, page {page_number}: expected newest-first "
                        f"(non-increasing) timestamps, got {newer_ts} then {older_ts}"
                    )
            if timestamps and previous_oldest_ts is not None and timestamps[0] > previous_oldest_ts:
                raise ValueError(
                    "Polymarket Data API broke cross-page trade ordering for condition "
                    f"{condition_id!r}, page {page_number}: page newest timestamp "
                    f"{timestamps[0]} is newer than previous page oldest {previous_oldest_ts}"
                )
            rows.extend(page.rows)
            if timestamps:
                previous_oldest_ts = timestamps[-1]
                if previous_oldest_ts < start_ts:
                    break
        return rows

    def _iter_data_api_pages(
        self,
        url: str,
        params: Dict[str, Any],
        *,
        what: str,
        where: str,
    ) -> Iterator[PolymarketDataApiPage]:
        """Follow ``next_cursor`` until ``has_more`` is false, resending the same filters.

        Raises on a repeated cursor, on an empty page that claims more data, and after
        ``POLYMARKET_DATA_API_MAX_PAGES`` pages: each would otherwise loop forever.
        """
        cursor: Optional[str] = None
        seen_cursors: set[str] = set()
        for _ in range(POLYMARKET_DATA_API_MAX_PAGES):
            page = self._get_data_api_page(
                url,
                params if cursor is None else {**params, "cursor": cursor},
                what=what,
                where=where,
            )
            yield page
            if page.next_cursor is None:
                return
            if not page.rows:
                raise RuntimeError(
                    f"Polymarket Data API {what} returned an empty page with has_more true "
                    f"for {where}"
                )
            if page.next_cursor in seen_cursors:
                raise RuntimeError(f"Polymarket Data API {what} cursor repeated for {where}")
            seen_cursors.add(page.next_cursor)
            cursor = page.next_cursor
        raise RuntimeError(
            f"Polymarket Data API {what} exceeded {POLYMARKET_DATA_API_MAX_PAGES} pages for {where}"
        )

    def _get_data_api_page(
        self,
        url: str,
        params: Dict[str, Any],
        *,
        what: str,
        where: str,
    ) -> PolymarketDataApiPage:
        """GET one Data API v2 page (``{ data, pagination }`` envelope).

        The one bounded-retry loop for Data API list pages (``/trades``,
        ``/activity``, ``/positions``): transport errors, 408/429/5xx and broken chunked bodies
        retry on the shared schedule; anything else fails loud. ``what``/``where``
        only label the error messages.
        """
        if self._session is None:
            raise RuntimeError(f"PolymarketDataClient {what} fetch requires connect()")
        for attempt in range(POLYMARKET_TRADES_MAX_ATTEMPTS):
            if self._request_governor is not None:
                self._request_governor.charge(POLYMARKET_BUCKET)
            try:
                response = self._session.get(
                    url,
                    params=params,
                    timeout=POLYMARKET_TRADES_REQUEST_TIMEOUT_SECONDS,
                )
            except (
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
            ) as exc:
                if attempt + 1 == POLYMARKET_TRADES_MAX_ATTEMPTS:
                    raise DataApiRetriesExhaustedError(
                        f"Polymarket Data API {what} transport retries exhausted for {where}"
                    ) from exc
                time.sleep(self._trade_retry_delay(attempt, None))
                continue

            # 408: the server timed out serving the request. Transient (the same
            # request succeeds on retry), so it joins 429/5xx in the bounded retry
            # schedule; a crash here aborts a whole catalog backfill on one slow page.
            if (
                response.status_code == 408
                or response.status_code == 429
                or response.status_code >= 500
            ):
                if attempt + 1 == POLYMARKET_TRADES_MAX_ATTEMPTS:
                    raise DataApiRetriesExhaustedError(
                        f"Polymarket Data API {what} retries exhausted after HTTP "
                        f"{response.status_code} for {where}"
                    )
                time.sleep(self._trade_retry_delay(attempt, response.headers.get("Retry-After")))
                continue
            response.raise_for_status()
            try:
                payload = response.json()
            except requests.exceptions.ChunkedEncodingError as exc:
                # The response body stream broke mid-read (truncated/corrupted
                # chunked transfer). Not a ConnectionError/Timeout
                # (those raise from .get() establishing the connection;
                # ChunkedEncodingError is a direct RequestException subclass
                # raised lazily by .json() while consuming the body) and not a
                # JSONDecodeError (the body we received was incomplete, not
                # malformed) -- transient by definition (a fresh request
                # re-reads the stream from scratch), so it gets its own
                # retry branch identical in shape to the transport-error
                # handling above rather than falling into the fatal
                # invalid-JSON branch below.
                if attempt + 1 == POLYMARKET_TRADES_MAX_ATTEMPTS:
                    raise DataApiRetriesExhaustedError(
                        f"Polymarket Data API {what} retries exhausted after a "
                        f"broken chunked response for {where}"
                    ) from exc
                time.sleep(self._trade_retry_delay(attempt, None))
                continue
            except (
                requests.exceptions.JSONDecodeError,
                json.JSONDecodeError,
                ValueError,
            ) as exc:
                raise DataApiInvalidPayloadError(
                    f"Polymarket Data API returned invalid JSON for {what} {where}"
                ) from exc
            return PolymarketDataApiPage.from_payload(payload, what=what, where=where)
        raise AssertionError("bounded Polymarket Data API retry loop exited without returning")

    @staticmethod
    def _trade_retry_delay(attempt: int, retry_after: Optional[str]) -> float:
        """Honor the venue's Retry-After hint, else back off exponentially.

        Parsing goes through the ONE shared Retry-After parser, which returns ``None`` (falling
        through to the exponential schedule) for malformed and negative values.
        """
        parsed = parse_retry_after_seconds(retry_after)
        if parsed is not None:
            return min(parsed, POLYMARKET_TRADES_RETRY_MAX_SECONDS)
        return min(
            POLYMARKET_TRADES_RETRY_BASE_SECONDS * (2**attempt),
            POLYMARKET_TRADES_RETRY_MAX_SECONDS,
        )

    @staticmethod
    def _parse_trade_row_timestamp(row: Dict[str, Any]) -> int:
        """Parse a raw trade row's epoch-second ``timestamp`` or fail loudly.

        Shares the exact field and validation that ``_normalize_trade_row``
        applies to ``timestamp`` so the per-page ordering/early-stop checks and
        normalization agree on what a valid timestamp is. A missing or
        non-integer (or ``bool``) timestamp raises rather than being skipped.
        """
        raw_timestamp = row.get("timestamp")
        if isinstance(raw_timestamp, bool) or not isinstance(raw_timestamp, int):
            raise DataApiInvalidPayloadError(
                "Polymarket trade row timestamp must be an integer epoch second, got "
                f"{raw_timestamp!r}"
            )
        return raw_timestamp

    @staticmethod
    def _normalize_trade_row(
        row: Dict[str, Any],
        condition_id: str,
        yes_token_id: str,
        no_token_id: Optional[str],
    ) -> Optional[PolymarketTrade]:
        """Validate one row; return ``None`` to skip.

        ``no_token_id=None`` is the YES-only contract (BTC and every non-NBA caller): a
        NO-token row returns ``None``. With a NO token, its rows are kept as YES-equivalent
        (``price = 1 - q``, side flipped) and a row on any other token raises.
        Also returns ``None`` for a kept row whose raw ``price`` is non-finite or outside
        ``(0, 1]``, or is a NO price of 1 (corrupt Data API row -- log a structured warning
        and skip, never fail the whole fetch). Structural row failures still raise.
        """
        raw_condition = row.get("condition_id")
        raw_asset = row.get("token_id")
        if not isinstance(raw_condition, str) or not raw_condition:
            raise ValueError("Polymarket trade row is missing condition_id")
        if raw_condition.lower() != condition_id.lower():
            raise ValueError(
                f"Polymarket trade condition mismatch: expected {condition_id!r}, "
                f"got {raw_condition!r}"
            )
        if not isinstance(raw_asset, str) or not raw_asset:
            raise ValueError("Polymarket trade row is missing token_id")
        is_no = no_token_id is not None and raw_asset == no_token_id
        if raw_asset != yes_token_id and not is_no:
            if no_token_id is not None:
                raise ValueError(
                    f"Polymarket trade row on unknown asset {raw_asset!r} "
                    f"(expected YES {yes_token_id!r} or NO {no_token_id!r})"
                )
            return None

        raw_timestamp = PolymarketDataClient._parse_trade_row_timestamp(row)
        raw_side = row.get("side")
        if raw_side not in {"BUY", "SELL"}:
            raise ValueError(f"Polymarket YES trade has unsupported side {raw_side!r}")
        transaction_hash = row.get("transaction_hash")
        proxy_wallet = row.get("proxy_wallet")
        if not isinstance(transaction_hash, str) or not transaction_hash:
            raise ValueError("Polymarket YES trade is missing transaction_hash")
        if not isinstance(proxy_wallet, str) or not proxy_wallet:
            raise ValueError("Polymarket YES trade is missing proxy_wallet")
        try:
            price = Decimal(str(row["price"]))
            size = Decimal(str(row["size"]))
        except (KeyError, InvalidOperation, ValueError) as exc:
            raise ValueError("Polymarket YES trade price and size must be numeric") from exc
        if not price.is_finite() or price <= 0 or price > 1 or (is_no and price == 1):
            # Rare Data API corruption (a NO price of 1 is a YES price of 0). Skip the row so
            # one bad fill does not abort materialize / the backtest child.
            logger.warning(
                "polymarket_corrupt_yes_trade_price_skipped",
                extra={
                    "condition_id": condition_id,
                    "asset": raw_asset,
                    "side": raw_side,
                    "price": str(price),
                    "size": str(size),
                    "timestamp": raw_timestamp,
                    "transaction_hash": transaction_hash,
                },
            )
            return None
        if not size.is_finite() or size <= 0:
            raise ValueError(f"Polymarket YES trade size must be positive, got {size}")

        timestamp = datetime.fromtimestamp(raw_timestamp, tz=timezone.utc)
        # transactionHash is the strongest public venue identity. Because one
        # transaction can expose multiple fills and the endpoint has no fill id,
        # append every immutable trade field. This is reproducible but cannot
        # reconstruct an unavailable venue-local intra-second sequence.
        stable_identity = "|".join(
            (
                transaction_hash.lower(),
                raw_condition.lower(),
                raw_asset,
                proxy_wallet.lower(),
                raw_side,
                str(price),
                str(size),
                str(raw_timestamp),
            )
        )
        return PolymarketTrade(
            condition_id=raw_condition,
            asset_id=raw_asset,
            timestamp=timestamp,
            price=Decimal(1) - price if is_no else price,
            size=size,
            side=_FLIPPED_SIDE[raw_side] if is_no else raw_side.lower(),
            transaction_hash=transaction_hash,
            proxy_wallet=proxy_wallet.lower(),
            stable_identity=stable_identity,
        )

    async def get_midpoint(self, token_id: str) -> Optional[Decimal]:
        """CLOB ``/midpoint`` for one token, as ``Optional[Decimal]``.

        Same contract as ``PolymarketClobClient.get_midpoint``: a present ``mid`` is returned as a
        ``Decimal`` (``"0"`` included); an empty/malformed body, a missing or
        empty ``mid`` returns ``None`` (price unavailable, never a fabricated
        default). A non-200 response or a transport error raises.

        Deliberately a single GET with no retry: the sync path never retries, and
        the paper-pricing callers treat a raise as "no mark this tick". Retrying
        here would hold the repricer for up to the retry budget on a 5xx.

        Request-governor-exempt, deliberately: the governor in this class only
        charges Data API trade pages; every CLOB read here (price history, token
        and terms lookups) is ungoverned, as is the sync path.
        """
        if self._session is None:
            await self.connect()
        session = self._session
        if session is None:
            raise ConnectionError("CLOB session is not connected")
        return await asyncio.to_thread(self._fetch_midpoint, session, token_id)

    @staticmethod
    def _fetch_midpoint(session: requests.Session, token_id: str) -> Optional[Decimal]:
        resp = session.get(
            f"{CLOB_API_URL}/midpoint",
            params={"token_id": token_id},
            timeout=_CLOB_MIDPOINT_TIMEOUT_SECONDS,
        )
        if resp.status_code != 200:
            raise requests.HTTPError(
                f"CLOB /midpoint for {token_id} returned HTTP {resp.status_code}: "
                f"{resp.text[:_MIDPOINT_ERROR_BODY_CHARS]}",
                response=resp,
            )
        try:
            body = resp.json()
        except ValueError:
            body = resp.text
        raw = body.get("mid") if isinstance(body, dict) else body
        if raw is None or raw == "":
            return None
        return Decimal(str(raw))

    # -- Private --

    def _fetch_resolved_market_with_retry(self, condition_id: str) -> Optional[dict]:
        """:meth:`_fetch_resolved_market` under Polymarket's bounded retry policy."""
        return self._retry_gamma_resolution_fetch(lambda: self._fetch_resolved_market(condition_id))

    def _retry_gamma_resolution_fetch(self, fetch: Callable[[], _T]) -> _T:
        """Run one Gamma resolution request under Polymarket's bounded retry policy.

        A 429 or 5xx from Gamma is a transient fault, not "this market has no venue
        resolution" — without this layer a single rate-limit response made a
        resolvable contract indistinguishable from an unresolved one for the whole
        run. Retries on the shared ``request_bucket_policies()[POLYMARKET_BUCKET]``
        schedule; a market Gamma genuinely has not resolved raises nothing (it
        returns ``None`` off a 200) so it never enters this path.

        The retry unit is the request: for a batch, one transient fault blocks every
        id in it for the retry budget. Exhaustion re-raises the last error
        unchanged, which the lookup methods turn into ``UNREACHABLE`` — not the
        ``ABSENT`` that means coverage.
        """

        return retry_transient(
            fetch,
            policy=retry_policy_for_bucket(POLYMARKET_BUCKET),
            transient_errors=(
                TransientVenueError,
                requests.exceptions.RequestException,
            ),
            on_exhausted=lambda attempts, exc: exc,
            # Resolved at call time rather than left to RetryHooks' definition-time
            # default, so the backoff is patchable in tests.
            hooks=RetryHooks(sleep=time.sleep),
        )

    def _fetch_gamma_markets_batch(
        self,
        condition_ids: Sequence[str],
        *,
        closed: bool,
        include_tag: bool,
    ) -> JsonValue:
        """Gamma API: batch ``/markets`` lookup by repeated ``condition_ids`` (sync)."""
        if self._session is None:
            raise ConnectionError("Gamma session is not connected")
        params: dict[str, str | int | list[str]] = {
            "condition_ids": list(condition_ids),
            "closed": "true" if closed else "false",
            "limit": len(condition_ids),
        }
        if include_tag:
            params["include_tag"] = "true"
        resp = self._session.get(
            f"{GAMMA_API_URL}/markets",
            params=params,
            timeout=15,
        )
        if resp.status_code != 200:
            raise_for_venue_status(
                f"Gamma batch market fetch for {len(condition_ids)} ids returned "
                f"HTTP {resp.status_code}",
                resp.status_code,
                retry_after_seconds=parse_retry_after_seconds(resp.headers.get(RETRY_AFTER_HEADER)),
            )
        return resp.json()

    def _fetch_resolved_markets(self, condition_ids: Sequence[str]) -> JsonValue:
        """Gamma API: the CLOSED markets for a batch of condition_ids (sync).

        Only REPEATED ``condition_ids`` keys filter (comma-separated returns 200 with
        ``[]``, which would read as all-ABSENT), and ``limit`` must be sent: the
        default page is 20 rows and the rest would be silently dropped. Returns the
        parsed JSON body unchanged; the caller owns the shape check.
        """
        return self._fetch_gamma_markets_batch(condition_ids, closed=True, include_tag=False)

    def _fetch_resolved_market(self, condition_id: str) -> Optional[dict]:
        """Gamma API: the CLOSED market for a condition_id, or ``None`` (sync).

        Uses the ``condition_ids`` query filter rather than the ``/markets/{id}``
        path form, which only accepts Gamma's numeric market id and rejects a
        ``0x…`` condition id with a validation error.

        ``closed=true`` is part of the query, not a post-filter: an open market is
        one the venue has not resolved, so it must not come back at all. An empty
        result therefore means "no venue resolution for this condition" — the same
        absence as "no such market", and both are reported, never substituted.
        """
        if self._session is None:
            return None
        resp = self._session.get(
            f"{GAMMA_API_URL}/markets",
            params={"condition_ids": condition_id, "closed": "true"},
            timeout=15,
        )
        if resp.status_code != 200:
            # 429 -> VenueRateLimitError (carrying Gamma's own Retry-After hint),
            # 5xx -> TransientVenueError, anything else -> permanent
            # ConnectionError. The retry layer in
            # :meth:`_fetch_resolved_market_with_retry` only retries the first two;
            # this classification must never be re-derived by branching on the
            # status code here.
            raise_for_venue_status(
                f"Gamma resolution fetch for {condition_id} returned HTTP {resp.status_code}",
                resp.status_code,
                retry_after_seconds=parse_retry_after_seconds(resp.headers.get(RETRY_AFTER_HEADER)),
            )
        markets = resp.json()
        if not isinstance(markets, list) or not markets:
            return None
        return markets[0]

    def _fetch_clob_tokens(self, condition_id: str) -> Optional[Tuple[str, str]]:
        """CLOB fallback: fetch (yes_token_id, no_token_id) for a condition_id.

        Used when Gamma returns a market with an empty/short tokens[] array.
        Returns None when the market is missing (HTTP 404 and other non-retryable
        HTTP errors) or the payload has no token pair. A connection failure, a
        timeout, or HTTP 408/429/5xx propagates so a venue outage is not reported
        as an unresolved market.
        """
        if self._session is None:
            return None
        url = f"{CLOB_API_URL}/markets/{condition_id}"
        try:
            resp = self._session.get(url, timeout=15)
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            raise
        except requests.exceptions.RequestException as exc:
            logger.warning("CLOB API error for %s: %s", condition_id, exc)
            return None
        if resp.status_code in (408, 429) or resp.status_code >= 500:
            resp.raise_for_status()
        try:
            resp.raise_for_status()
        except requests.exceptions.HTTPError as exc:
            logger.warning("CLOB API error for %s: %s", condition_id, exc)
            return None
        data = resp.json()
        if not isinstance(data, dict):
            return None
        tokens = data.get("tokens", [])
        if not isinstance(tokens, list) or len(tokens) < 2:
            return None
        # Prefer outcome-based lookup; fall back to positional if outcome is absent.
        yes_tok = next((t for t in tokens if str(t.get("outcome", "")).lower() == "yes"), None)
        no_tok = next((t for t in tokens if str(t.get("outcome", "")).lower() == "no"), None)
        if yes_tok is None or no_tok is None:
            yes_tok, no_tok = tokens[0], tokens[1]
        yes_tid = yes_tok.get("token_id", "")
        no_tid = no_tok.get("token_id", "")
        if not yes_tid or not no_tid:
            return None
        return yes_tid, no_tid

    def fetch_clob_market_terms(self, condition_id: str) -> Tuple[Decimal, bool]:
        """CLOB ``/markets/{condition_id}``: (tick_size, neg_risk) for one market.

        Unlike :meth:`_fetch_clob_tokens` (returns ``None`` for a missing market;
        a transport failure still propagates), this has NO fallback:
        ``tick_size``/``neg_risk`` are required order-placement inputs with no
        safe default (a wrong ``neg_risk`` or ``tick_size`` silently corrupts
        real order placement). Raises loudly on connection failure, non-2xx,
        or either key being absent from the response — never assumes
        ``minimum_tick_size=0.01``/``neg_risk=False``.
        """
        if self._session is None:
            raise RuntimeError(f"fetch_clob_market_terms({condition_id!r}): client not connected")
        url = f"{CLOB_API_URL}/markets/{condition_id}"
        resp = self._session.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        if "minimum_tick_size" not in data:
            raise RuntimeError(f"CLOB /markets/{condition_id} response missing 'minimum_tick_size'")
        if "neg_risk" not in data:
            raise RuntimeError(f"CLOB /markets/{condition_id} response missing 'neg_risk'")
        return Decimal(str(data["minimum_tick_size"])), bool(data["neg_risk"])

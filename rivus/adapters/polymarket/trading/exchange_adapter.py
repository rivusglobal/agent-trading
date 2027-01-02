"""Polymarket ``ExchangeAdapter``: the one Polymarket live execution adapter.

Orders go through the shared ``ExecutionEngine`` / ``LiveAdapter`` stack.

Prices handed to the engine (``Fill.price``, ``average_fill_price``, positions) are in YES
terms; a venue ``TokenPrice`` leaves only via ``yes_terms()``.

``Fill.fees`` is the sum of ``VenueFeeSchedule.fee`` per consumed execution leg at its own
price and maker/taker role (makers 0; a share with no resolved trade books at the limit price
with the taker fee), never the fee of the average price (``p*(1-p)`` is non-linear).
``fee_rates`` is required, with no fallback: a missing schedule raises
``FeeScheduleMissingError`` before any state change, so the next poll re-prices.

Idempotency: the venue has NO client-order-id, so posting twice creates two live orders.

- Before the post: ANY failure in ``create_order`` (it signs locally and never posts), a failed
  or unusable read (``ORDER_BOOK_UNAVAILABLE``), and own checks such as below minimum or a SELL
  above the holding return ``success=False`` with a typed reason.
- The post is sent once and settled by ``settle_place``: a definite 4xx declines; any other
  answer that names no order (transport error, 5xx, unclear 4xx, a body with no order id) has
  no lookup to settle it and raises ``OrderStateUnknownError``, which is NEVER retried.

After a restart ``recover_sent_order`` asks for a sent order by its order number. The number is
the hash of the signed order, so it is known and saved before the post. Behind the wallet
gateway the signing is out of reach, and the number is saved only when the post is answered. A
working order found this way is cancelled before the holdings are read. An order whose number
the venue does not know has never arrived only when, some minutes later, no open order is
unexplained and the holdings are what this adapter knows of; until then it is held. An entry
without a number is never given up: the holdings page can be late. An order without an answer
within a run follows the same rule. When the holdings moved by exactly the size of the order,
it filled. No trade is read for it, so it is booked at the last price the engine knows, without
a fee.
The live static runtime passes a refreshable ``fee_rates``: it is read in memory on every fill, and
the snapshot is refreshed at instrument registration so a rolling successor can be priced without a
storage read.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import ROUND_FLOOR, Decimal
from enum import Enum
from functools import partial
from http import HTTPStatus
from typing import TYPE_CHECKING, Callable, Dict, List, Mapping, Optional, TypeVar

from polymarket.models.clob.orders import SignedOrder

from rivus.adapters.local.venue_order_ledger import (
    MarketOrder,
    VenueOrderLedger,
    VenueOrderLedgerUnreadableError,
)
from rivus.adapters.polymarket.execution import POLYMARKET_DIRECT
from rivus.adapters.polymarket.trading import client as clob_lanes
from rivus.adapters.polymarket.trading import positions as polymarket_positions
from rivus.adapters.polymarket.trading.client import (
    PolymarketClobClient,
    TradeQuery,
    build_clob_client,
    build_read_only_clob_client,
)
from rivus.adapters.polymarket.trading.constant import (
    POLYMARKET_COLLATERAL_ASSET,
    POLYMARKET_TRADE_STATUS_PREFIX,
    POLYMARKET_TRADES_END_CURSOR,
    POLYMARKET_TRADES_LOOKBACK_SECONDS,
    POLYMARKET_TRADES_MAX_PAGES,
    VENUE_COLLATERAL_UNITS_PER_PUSD,
    VENUE_DRIFT_QUIESCENCE_SECONDS,
    VENUE_DRIFT_REREAD_INTERVAL_SECONDS,
    VENUE_DUST_MINIMUM_READ_BUDGET_SECONDS,
    VENUE_HOLDINGS_RETRY_INITIAL_SECONDS,
    VENUE_HOLDINGS_RETRY_MAX_EXPONENT,
    VENUE_HOLDINGS_RETRY_MAX_SECONDS,
    VENUE_MALFORMED_VENUE_ID_DIGEST_CHARS,
    VENUE_MALFORMED_VENUE_ID_PREFIX,
    VENUE_MAX_POSITION_SHARES,
    VENUE_POSITION_QUANTUM,
    VENUE_TRADE_STATUSES_EXECUTED,
)
from rivus.adapters.polymarket.trading.errors import (
    PolymarketClobApiError,
    PolymarketClobCallUnavailableError,
)
from rivus.adapters.polymarket.trading.gateway_port import (
    GatewayCancelOrderRequest,
    GatewayMutationStatus,
    GatewaySubmitOrderRequest,
    GatewayTransportError,
    PolymarketMutationGateway,
    adopted_polymarket_mutation_gateway,
    require_unmanaged_direct_mutation,
)
from rivus.adapters.polymarket.trading.order_book import (
    PolymarketOrderBookUnreadableError,
    parse_level_prices,
    parse_min_order_size,
)
from rivus.adapters.polymarket.trading.positions import (
    POSITIONS_READ_TIMEOUT_MIDRUN_SECONDS,
    POSITIONS_READ_TIMEOUT_STARTUP_SECONDS,
    PolymarketPositionsSaturatedError,
    PolymarketPositionsUnavailableError,
    new_positions_reads,
)
from rivus.adapters.polymarket.trading.types import ReconcileRetry
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.infra.failures.capture import (
    capture_failure,
    failure_of,
    no_detail,
)
from rivus.core.infra.failures.closed import attempt
from rivus.core.infra.failures.errors import CapturedCauseError
from rivus.core.infra.failures.types import FailureRecord
from rivus.core.infra.process.deployed_env import require_deployed_env_for
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.exception_label import (
    exception_label,
    exception_origin,
    exception_type_name,
)
from rivus.core.market_data.fields.book_quote import BookQuote, BookQuoteState
from rivus.core.prediction_markets.contracts.prediction_contract import ContractSide
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.types import DiscoveredMarket
from rivus.core.prediction_markets.market_cross import clamp_market_clob_price
from rivus.core.trading.engine.account.types import AccountSnapshot
from rivus.core.trading.engine.fee.rate_source import FeeRateSource, is_priced
from rivus.core.trading.engine.structured_logger import scrub_telemetry_text
from rivus.core.trading.engine.token_price import TokenPrice
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule
from rivus.core.trading.engine.venue.reconciliation import (
    AccountStartupSnapshot,
    CustomerOrderAtFirstStartError,
    reconcile_instruments_against_account,
    reconcile_perp_positions,
)
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.execution.constant import (
    POSITIONS_SIZE_THRESHOLD_SEED,
    POSITIONS_SIZE_THRESHOLD_VERIFY,
)
from rivus.core.trading.live.constant import (
    DECLINE_LOG_EVERY,
    DECLINE_LOG_MAX_INSTRUMENTS,
)
from rivus.core.trading.live.decline_log_throttle import DeclineLogThrottle
from rivus.core.trading.live.execution_engine import (
    OrderStateUnknownError,
    OrderStatusUpdate,
    OrderSubmission,
    RecoveredVenueOrder,
    VenuePosition,
)
from rivus.core.trading.live.place_settlement import (
    ListedPlacement,
    PlaceAnswer,
    definite_refusal_status,
    settle_place,
)
from rivus.core.trading.live.state_records import InFlightOrder
from rivus.core.trading.live.types import DeclineCount

if TYPE_CHECKING:
    from rivus.core.trading.engine.trading_engine import TradingEngine


class PolymarketHoldingsConflictError(RuntimeError):
    """Either one instrument holds YES and NO at once (one routing state cannot
    describe it), or the venue read contradicts the engine's ledger (ledger
    non-flat, venue flat or on the other side). Either way the held token is
    unknown and any routing choice could sell or buy the wrong token."""


@dataclass(frozen=True)
class HoldingsDrift:
    """``venue_shares`` of ``token_side`` read from the venue while the routing
    state holds ``held_shares``. Detect-only: nothing is written because of it."""

    instrument_id: str
    token_side: ContractSide
    venue_shares: Decimal
    held_shares: Decimal


@dataclass(frozen=True)
class VenueHolding:
    """Shares held of EACH token of the binary contract.

    Per token, because a residual on one token can sit next to a position on
    the other (a BUY YES filled over a NO residual). Which token routes an order
    is not a property of this record: it depends on whether a small residual
    is routing dust, which needs a fresh venue read
    (``PolymarketExchangeAdapter._token_routes``).
    """

    yes_shares: Decimal
    no_shares: Decimal

    def __post_init__(self) -> None:
        if self.yes_shares < 0 or self.no_shares < 0:
            raise ValueError(
                f"held shares must be non-negative, got yes={self.yes_shares} no={self.no_shares}"
            )

    def shares_of(self, side: ContractSide) -> Decimal:
        return self.yes_shares if side is ContractSide.YES else self.no_shares

    @classmethod
    def flat(cls) -> VenueHolding:
        return cls(Decimal("0"), Decimal("0"))

    def with_shares(self, side: ContractSide, shares: Decimal) -> VenueHolding:
        if side is ContractSide.YES:
            return VenueHolding(shares, self.no_shares)
        return VenueHolding(self.yes_shares, shares)


logger = logging.getLogger(__name__)

#: What routes an order: a catalogued contract, or a market discovered mid-run.
PolymarketExecutionSpec = PredictionContractSpec | DiscoveredMarket

# The shape a CLOB order id may take to be REPORTED: plain
# alphanumeric/dash, at most 80 chars (the 0x-prefixed 64-hex order hash is one
# of these). An id outside it is still tracked and used, raw, for the venue's
# own calls (get_order / cancel), so the order stays reachable; it is only
# reported (logs, exchange ids, fill ids) through ``_reported_venue_id``.
_VENUE_ORDER_ID_RE = re.compile(r"[A-Za-z0-9-]{1,80}")


def _warn_get_trades_failed(reported_order_id: str, failure: FailureRecord[str]) -> None:
    logger.warning(
        "Polymarket get_trades failed; fills stay unpriced (limit-bound fallback)",
        extra={"order_id": reported_order_id[:20], "error": failure.detail},
    )


@dataclass(frozen=True)
class _DeclineTelemetry:
    sent_at: Optional[datetime] = None
    confirmed_at: Optional[datetime] = None
    best_bid: Optional[Decimal] = None
    best_ask: Optional[Decimal] = None
    quote_as_of: Optional[datetime] = None


def _utc_from_unix_numeric(numeric: float) -> Optional[datetime]:
    if not math.isfinite(numeric) or numeric <= 0:
        return None
    seconds = numeric / 1000.0 if numeric > 1e12 else numeric
    try:
        return datetime.fromtimestamp(seconds, tz=timezone.utc)
    except (ValueError, OverflowError, OSError) as exc:
        logger.debug("polymarket_unix_ts_unparseable", extra={"error_type": type(exc).__name__})
        return None


def _parse_polymarket_iso_timestamp(stripped: str) -> Optional[datetime]:
    try:
        parsed = datetime.fromisoformat(stripped.replace("Z", "+00:00"))
    except ValueError as exc:
        logger.debug("polymarket_iso_ts_unparseable", extra={"error_type": type(exc).__name__})
        return None
    if parsed != parsed:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _parse_polymarket_timestamp_str(text: str) -> Optional[datetime]:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        numeric = float(stripped)
    except ValueError:
        return _parse_polymarket_iso_timestamp(stripped)
    return _utc_from_unix_numeric(numeric)


def _parse_polymarket_timestamp(raw: object) -> Optional[datetime]:
    """Parse a Polymarket unix-seconds, unix-milliseconds, or ISO timestamp into UTC."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        try:
            numeric = float(raw)
        except (ValueError, OverflowError) as exc:
            logger.debug("polymarket_num_ts_unparseable", extra={"error_type": type(exc).__name__})
            return None
        return _utc_from_unix_numeric(numeric)
    if isinstance(raw, str):
        return _parse_polymarket_timestamp_str(raw)
    return None


def _normalize_bbo(
    best_bid: Optional[Decimal],
    best_ask: Optional[Decimal],
    quote_as_of: Optional[datetime],
) -> tuple[Optional[Decimal], Optional[Decimal], Optional[datetime]]:
    """Fail-open normalization so malformed quotes never crash ``OrderSubmission`` post-POST."""
    bid = (
        best_bid
        if isinstance(best_bid, Decimal) and best_bid.is_finite() and best_bid > 0
        else None
    )
    ask = (
        best_ask
        if isinstance(best_ask, Decimal) and best_ask.is_finite() and best_ask > 0
        else None
    )
    if (bid is None and ask is None) or (bid is not None and ask is not None and bid > ask):
        return None, None, None
    as_of: Optional[datetime] = None
    if (
        isinstance(quote_as_of, datetime)
        and quote_as_of == quote_as_of
        and quote_as_of.tzinfo is not None
        and quote_as_of.utcoffset() is not None
    ):
        as_of = quote_as_of.astimezone(timezone.utc)
    return bid, ask, as_of


def _yes_terms_bbo_from_book(
    book: object, token_side: ContractSide
) -> tuple[Optional[Decimal], Optional[Decimal], Optional[datetime]]:
    """Fail-open two-sided YES-terms BBO extracted from a Polymarket order-book payload."""
    try:
        bid_prices = parse_level_prices(book, "bids")
    except PolymarketOrderBookUnreadableError:
        bid_prices = ()
    try:
        ask_prices = parse_level_prices(book, "asks")
    except PolymarketOrderBookUnreadableError:
        ask_prices = ()
    token_best_bid = max(bid_prices) if bid_prices else None
    token_best_ask = min(ask_prices) if ask_prices else None
    if token_best_bid is None and token_best_ask is None:
        return None, None, None
    if token_side is ContractSide.YES:
        yes_best_bid = token_best_bid
        yes_best_ask = token_best_ask
    else:
        yes_best_bid = (
            TokenPrice(ContractSide.NO, token_best_ask).yes_terms()
            if token_best_ask is not None
            else None
        )
        yes_best_ask = (
            TokenPrice(ContractSide.NO, token_best_bid).yes_terms()
            if token_best_bid is not None
            else None
        )
    raw_ts = book.get("timestamp") if isinstance(book, dict) else None
    quote_as_of = _parse_polymarket_timestamp(raw_ts)
    return _normalize_bbo(yes_best_bid, yes_best_ask, quote_as_of)


def _leg_fill_id(reported_order_id: str, leg: "_ExecutionLeg") -> str:
    """Deterministic, unique fill_id per consumed leg across sibling legs, trades, and retries."""
    role = "maker" if leg.is_maker else "taker"
    trade_part = _reported_venue_id(leg.trade_id) if leg.trade_id else "trade"
    base = f"{reported_order_id}:{trade_part}:{role}:{leg.leg_index}"
    if leg.chunk_index > 0:
        return f"{base}:{leg.chunk_index}"
    return base


def _reported_venue_id(venue_id: str) -> str:
    """A venue-supplied id (order or trade) if it has the closed shape, else a
    stable opaque stand-in.
    """
    if _VENUE_ORDER_ID_RE.fullmatch(venue_id):
        return venue_id
    digest = hashlib.sha256(venue_id.encode()).hexdigest()
    return VENUE_MALFORMED_VENUE_ID_PREFIX + digest[:VENUE_MALFORMED_VENUE_ID_DIGEST_CHARS]


VenueResponse = dict[str, object] | dict[str, JsonValue] | str
_VenueCallResult = TypeVar("_VenueCallResult")

_VENUE_SIZE_LOT = Decimal("0.01")
_FILLED_STATUSES = frozenset({"FILLED", "MATCHED", "COMPLETE", "COMPLETED"})
_CANCELLED_STATUSES = frozenset({"CANCELLED", "CANCELED", "EXPIRED", "CANCELED_MARKET_RESOLVED"})
# Non-terminal CLOB order statuses (the post response's vocabulary). A status in
# none of the three sets is an unreadable record, never "open".
_WORKING_STATUSES = frozenset({"LIVE", "DELAYED", "UNMATCHED"})
_KNOWN_STATUSES = _FILLED_STATUSES | _CANCELLED_STATUSES | _WORKING_STATUSES
_STALE_AFTER_CANCEL_STATUS = "LIVE"
# A venue status reported in logs/errors: letters and underscores only (no
# digits, so no hex wallet or id), at most 32, upper-cased; anything else is
# this fixed marker. It is the only venue text such a line carries.
_STATUS_TOKEN_SHAPE = re.compile(r"[A-Z_]{1,32}")
_STATUS_TOKEN_UNRECOGNISED = "unrecognised"


def _status_token(status: object) -> str:
    # ASCII first: ``str.upper`` folds non-ASCII spellings (dotless i) into ours.
    if (
        isinstance(status, str)
        and status.isascii()
        and _STATUS_TOKEN_SHAPE.fullmatch(status.upper())
    ):
        return status.upper()
    return _STATUS_TOKEN_UNRECOGNISED


# The CLOB order record's matched-size field, under every name the adapter has
# seen. Exactly one must be present: two disagreeing ones carry no answer.
_ORDER_SIZE_KEYS = ("size_matched", "filled_size", "matched_size")


class CancelOutcome(Enum):
    """Result of parsing a Polymarket cancel response.

    CONFIRMED: order is in the canceled list — cancel succeeded.
    ALREADY_MATCHED: order filled before cancel took effect.
    ALREADY_CANCELLED: order was already cancelled (idempotent call).
    UNKNOWN: response missing, malformed, or an unexpected reason.
    """

    CONFIRMED = "confirmed"
    ALREADY_MATCHED = "already_matched"
    ALREADY_CANCELLED = "already_cancelled"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class _ExecutionLeg:
    """One of THIS order's executions inside one CLOB trade record.

    ``is_maker`` is the role this order had in that trade: a taker
    leg fills at the trade's top-level ``price``/``size``, a maker leg at its own
    ``maker_orders`` entry (``matched_amount``/``price``). The role is needed
    because the venue fee is per leg: makers pay 0, takers pay the schedule.
    ``trade_id`` and ``leg_index`` uniquely identify the leg within the CLOB
    trade; ``chunk_index`` disambiguates a leg split across two fill polls.
    """

    price: Decimal
    size: Decimal
    is_maker: bool
    trade_id: str = ""
    leg_index: int = 0
    match_time: Optional[datetime] = None
    chunk_index: int = 0


@dataclass(frozen=True)
class _FillPlan:
    """What one fill books, computed BEFORE any order state changes.

    ``legs`` are the resolved executions this fill consumes (each priced from its
    own trade, with its own maker/taker role), ``limit_size`` is the part with no
    resolved trade yet (booked at the order's limit price and charged the taker
    fee), and ``unpriced_legs``/``limit_booked`` are the order's resulting
    pending-leg state. Building this plan is what lets the booked fee be computed
    (and its schedule resolved) while a ``FeeScheduleMissingError`` can still
    propagate with every piece of order state untouched.
    """

    legs: tuple[_ExecutionLeg, ...]
    limit_size: Decimal
    unpriced_legs: tuple[_ExecutionLeg, ...]
    limit_booked: Decimal


@dataclass
class _ClientOrderState:
    """One order this adapter submitted, keyed by the client order id
    ``LiveAdapter`` minted (``order.order_id``) — the only identity the
    caller can use to ask about it again."""

    venue_order_id: str
    # What this order is called anywhere outside the venue calls:
    # ``_reported_venue_id(venue_order_id)``.
    reported_order_id: str
    instrument_id: str
    token_id: str
    venue_side: str  # "BUY" / "SELL" at the venue (token terms)
    engine_side: str  # "buy" / "sell" of the ENGINE order (instrument terms)
    # Venue limit, tagged with the routed token. Never handed to the engine
    # raw: every engine-facing price goes through ``TokenPrice.yes_terms``.
    price: TokenPrice
    size: Decimal
    # Cumulative filled size last observed from the venue, and the Fill
    # objects synthesized from each increment seen so far. The venue reports
    # only a running total (no per-execution id) so each new increment is
    # turned into one new Fill with a fill_id derived from the new
    # cumulative total — stable across repeat polls of the SAME total, and
    # distinct from every earlier increment, so ``ExecutionEngine.
    # _merge_venue_fills`` (dedup by fill_id) books each increment exactly
    # once without re-summing the whole history.
    last_seen_filled: Decimal = Decimal("0")
    fills: List[Fill] = field(default_factory=list)
    # Unix seconds: the ``after`` bound of this order's trade reads.
    trades_after: int = 0
    # The token's market, read once from ``/markets-by-token`` for the trade reads.
    condition_id: Optional[str] = None
    # trade id -> this order's legs in that trade (one as taker; one per matching
    # ``maker_orders`` entry as maker), so each trade is recorded once.
    trade_executions: dict[str, List[_ExecutionLeg]] = field(default_factory=dict)
    # Resolved legs not yet booked into a Fill (FIFO), and shares already
    # booked at the limit price whose trade had not resolved at the time.
    unpriced_legs: List[_ExecutionLeg] = field(default_factory=list)
    limit_booked: Decimal = Decimal("0")
    # Set once ``cancel_order`` has a Polymarket-confirmed cancel (DELETE
    # ``canceled`` list / success, or GET already terminal cancelled/filled).
    # Polymarket's GET /data/order can keep reporting ``LIVE`` after that
    # confirmation when ``size_matched > 0`` (remainder removed, matched size
    # retained) — LiveAdapter still requires a terminal OrderStatus, so
    # ``get_order_status`` uses this flag to surface CANCELLED without
    # weakening the shared OKX fail-loud path. Unconfirmed cancels leave
    # this False and stay unresolved.
    cancel_confirmed: bool = False
    # The record of a previous process this order was found by.
    record: Optional[InFlightOrder] = None


@dataclass(frozen=True)
class _OrderRoute:
    """How ``submit_order`` routes one engine order, read from ONE holding snapshot.

    ``sell_side`` is the token the order would sell and ``sell_shares`` its held
    shares at routing; ``routing_side`` is ``sell_side`` when those shares route
    (or the order is reduce-only), else ``None``; ``size`` is floored to the
    venue lot.
    """

    spec: PolymarketExecutionSpec
    signed_quantity: Decimal
    sell_side: ContractSide
    sell_shares: Decimal
    routing_side: Optional[ContractSide]
    size: Decimal
    wallet_cap: Optional[Decimal] = None


@dataclass(frozen=True)
class _OrderPlan:
    """What ``submit_order`` signs and posts: the routed token, venue side, price and size."""

    token_id: str
    venue_side: str
    price: Decimal
    size: Decimal
    token_price: TokenPrice
    best_bid: Optional[Decimal] = None
    best_ask: Optional[Decimal] = None
    quote_as_of: Optional[datetime] = None


class PolymarketExchangeAdapter:
    """Implements ``ExchangeAdapter`` for Polymarket — see module docstring."""

    execution_venue = POLYMARKET_DIRECT

    def __init__(
        self,
        *,
        contract_specs: Callable[[], Mapping[str, PolymarketExecutionSpec]],
        fee_rates: FeeRateSource,
        unpriced_instruments: Optional[Callable[[], frozenset[str]]] = None,
        mutation_gateway: Optional[PolymarketMutationGateway] = None,
        book_quote_provider: Optional[Callable[[str], BookQuote]] = None,
    ) -> None:
        if fee_rates is None:
            raise TypeError(
                "fee_rates is required: a live Polymarket fill books the venue fee "
                "schedule, and there is no fallback rate"
            )
        self._contract_specs = contract_specs
        self._book_quote_provider = book_quote_provider
        # The live runtime's "these markets have no captured fee
        # schedule" view. ``None`` means "none" — the adapter then declines
        # nothing on this ground, which is the truth for a venue whose fee source
        # already refuses an unregistered instrument (discovered markets capture their own).
        self._unpriced_instruments = unpriced_instruments
        # The venue fee schedule a booked fill is priced from. Not
        # optional and never ``None``: the live runtime
        # hands in the shared ``RefreshableCatalogFeeRateSource``, and a source that
        # cannot price an instrument raises rather than booking a zero.
        self._fee_rates = fee_rates
        # Exclusive gateway custody: when a mutation gateway is installed or inherited
        # from the parent process, this adapter holds zero signing or API credentials
        # and builds a read-only CLOB client for public market reads only.
        adopted_gateway = (
            None if mutation_gateway is not None else adopted_polymarket_mutation_gateway()
        )
        self._mutation_gateway: Optional[PolymarketMutationGateway] = (
            mutation_gateway if mutation_gateway is not None else adopted_gateway
        )
        built = False
        try:
            # Every CLOB call runs on this client's own lanes: bounded,
            # shuttable reads and an unbounded, isolated post client.
            if self._mutation_gateway is not None:
                self._client = build_read_only_clob_client(PolymarketClobClient)
            else:
                self._client = build_clob_client(PolymarketClobClient)
            built = True
        finally:
            if not built and adopted_gateway is not None:
                adopted_gateway.close()
        # This adapter's own positions-read lane: another engine's
        # blocked positions reads cannot refuse this one's.
        self._positions_reads = new_positions_reads()
        # Routing state. A missing key is UNRECONCILED, not flat:
        # ``submit_order`` refuses such an instrument. Exactly two writers:
        # ``reconcile_holdings`` (one venue read) and ``_record_position``
        # (this process's own fills).
        self._holdings: dict[str, VenueHolding] = {}
        # Serialises routing holdings and every order's fill bookkeeping
        #: the LiveAdapter reconcile pass reads fills outside the
        # engine lock, so a fill it sees and a protective exit's fill on the
        # clock thread can update the same state at once. Held only around
        # in-memory updates, never across a venue call; reentrant because the
        # fill commit records the position under it.
        self._fill_state_lock = threading.RLock()
        # instrument -> (failed attempts, monotonic time of the next allowed
        # read), for instruments whose mid-run reconcile failed.
        self._reconcile_retries: dict[str, ReconcileRetry] = {}
        self._reconcile_lock = threading.Lock()
        self._reconciles_in_flight: set[str] = set()
        # The engine ledger's quantity reader, given by the first reconcile;
        # None until then (no ledger is known before startup reconciliation).
        self._ledger_quantity: Optional[Callable[[str], Decimal]] = None
        self._min_order_size_by_token: dict[str, Decimal] = {}
        # client_order_id (order.order_id) -> tracked venue order.
        self._orders: dict[str, _ClientOrderState] = {}
        # Client order id -> the record of an order sent by this process or found after a restart.
        self._records: dict[str, InFlightOrder] = {}
        self._sent_here: set[str] = set()
        # Client order id -> the size of an order that only the holdings prove filled.
        self._shown_by_holdings: dict[str, Decimal] = {}
        # The engine's last price of a position it holds, given by the startup reconcile.
        self._book_price: Optional[Callable[[str], Optional[Decimal]]] = None
        self._report_order_number: Optional[Callable[[str, str], None]] = None
        # Rate limit of the per-decline log lines in ``submit_order``.
        self._decline_log = DeclineLogThrottle(
            first_decline_always_logs=False, max_instruments=DECLINE_LOG_MAX_INSTRUMENTS
        )
        # Rate limit of ``polymarket_dust_minimum_unknown`` (once per order otherwise).
        self._dust_minimum_log = DeclineLogThrottle(
            first_decline_always_logs=False, max_instruments=DECLINE_LOG_MAX_INSTRUMENTS
        )
        # instrument -> consecutive fills that left both tokens held; written
        # under ``_fill_state_lock`` by ``_record_position`` only.
        self._both_held_fills: dict[str, int] = {}
        # instrument -> monotonic time of its last routing-state write (a fill or
        # a reconcile), and the earliest time of the next drift re-read. Both are
        # read by ``check_holdings_drift``/``poll_holdings_drift`` only.
        self._activity_at: dict[str, float] = {}
        self._next_drift_read_at = 0.0
        # Instruments discovered at runtime while the wallet already held shares
        # absent from the bot's ledger; kept excluded without repeat warnings.
        self._manual_holdings_excluded: set[str] = set()
        # (instrument_id, token_side) -> observed venue wallet shares strictly below
        # routing state, capping subsequent venue SELL orders until cleared.
        self._wallet_sell_caps: dict[tuple[str, ContractSide], Decimal] = {}

    def close(self) -> None:
        """Release the mutation gateway socket (if any) and the CLOB client's HTTP pool."""
        gateway = self._mutation_gateway
        try:
            if gateway is not None:
                gateway.close()
        finally:
            self._client.close()

    def _read_venue_positions(
        self, specs: Mapping[str, PolymarketExecutionSpec], timeout_seconds: float
    ) -> dict[str, tuple[ContractSide, Decimal, VenuePosition]]:
        """One ``fetch_open_positions`` read, keyed by instrument.

        Sign discipline: a held YES token is a positive quantity at its own avg
        price; a held NO token is negative, complemented into YES terms. The
        payload carries no mark, so ``mark_price`` equals ``entry_price``.
        Raises when one instrument holds BOTH tokens: one routing state cannot
        describe that, and picking either one would sell the wrong token.
        A read failure raises ``PolymarketPositionsUnavailableError``.
        """
        # Looked up at call time so the module attribute is the one read.
        token_to_instrument: dict[str, tuple[str, ContractSide]] = {}
        for instrument_id, spec in specs.items():
            token_to_instrument[str(spec.yes_token_id)] = (
                instrument_id,
                ContractSide.YES,
            )
            token_to_instrument[str(spec.no_token_id)] = (
                instrument_id,
                ContractSide.NO,
            )

        held: dict[str, tuple[ContractSide, Decimal, VenuePosition]] = {}
        for record in polymarket_positions.fetch_open_positions(
            POSITIONS_SIZE_THRESHOLD_SEED,
            timeout_seconds=timeout_seconds,
            reads=self._positions_reads,
        ):
            mapping = token_to_instrument.get(str(record.get("asset", "")))
            if mapping is None:
                continue
            instrument_id, side = mapping
            raw_size = record.get("size")
            if raw_size is None or raw_size == "":
                # A record for one of OUR tokens with no size: we cannot tell
                # whether it is held, so the read is unreadable — never skipped
                # as flat (a skipped real holding routes the next order as flat).
                raise PolymarketPositionsUnavailableError(
                    f"Polymarket position record for {instrument_id!r} has no size; "
                    "holdings unreadable"
                )
            # Parse boundary for venue data: a record for one of OUR tokens that
            # cannot be parsed makes the whole read untrustworthy, so it is an
            # unavailable read (typed), never a stray KeyError/InvalidOperation
            # escaping a mid-run caller that only handles typed failures.
            try:
                size = Decimal(str(raw_size))
                if not size.is_finite() or size < 0 or size > VENUE_MAX_POSITION_SHARES:
                    raise ValueError(f"position size {size} out of domain")
                if size == 0:
                    continue
                avg_price = Decimal(str(record["avgPrice"]))
                if not avg_price.is_finite() or not Decimal("0") <= avg_price <= Decimal("1"):
                    raise ValueError(f"avgPrice {avg_price} outside [0, 1]")
                entry_price = TokenPrice(side, avg_price).yes_terms()
            except (KeyError, ArithmeticError, ValueError, TypeError) as exc:
                raise PolymarketPositionsUnavailableError(
                    f"Polymarket position record for {instrument_id!r} is malformed "
                    f"({stored_class_name(exc)}); holdings unreadable"
                ) from None
            if instrument_id in held:
                raise PolymarketHoldingsConflictError(
                    f"Polymarket venue holds both tokens of {instrument_id!r}; routing "
                    "state cannot represent that, so this engine will not trade it. "
                    "USER-ONLY: no agent or automated process may place, merge or "
                    "close venue positions to resolve this; the user decides"
                )
            held[instrument_id] = (
                side,
                size,
                VenuePosition(
                    instrument_id=instrument_id,
                    quantity=size if side is ContractSide.YES else -size,
                    entry_price=entry_price,
                    mark_price=entry_price,
                ),
            )
        return held

    def reconcile_holdings(
        self,
        specs: Mapping[str, PolymarketExecutionSpec],
        ledger_quantity: Callable[[str], Decimal],
        timeout_seconds: float,
        left_to_fills: frozenset[str] = frozenset(),
        *,
        skip_manual_holdings: bool = False,
    ) -> dict[str, VenuePosition]:
        """Set the routing state of EVERY instrument in ``specs`` from one venue
        read, and return the same read as YES-terms positions for the ledger.

        Writes an explicit flat holding for an instrument the venue does not
        report, so after this call none of ``specs`` is unreconciled. Ledger
        reseed and routing come from the same read, so they cannot disagree.

        Refuses (writes NOTHING, raises ``PolymarketHoldingsConflictError``) when the
        engine's ledger holds an instrument the venue reports flat or on the
        other side. That read cannot be trusted (an incomplete page, indexing
        lag, a sub-threshold holding) or the ledger is a phantom; either way the
        held token is unknown, and treating it as flat routes the ledger's close
        to a BUY of the opposite token. ``left_to_fills`` names the instruments where a recovered
        order explains the difference: its fills are booked afterwards. When
        ``skip_manual_holdings`` is true (mid-run discovery), any instrument with
        zero ledger quantity and non-zero venue shares is left unreconciled and
        recorded as excluded rather than adopted.
        """
        self._ledger_quantity = ledger_quantity
        with self._fill_state_lock:
            holdings_before_read = {i: self._holdings.get(i) for i in specs}
        held = self._read_venue_positions(specs, timeout_seconds)
        holdings: dict[str, VenueHolding] = {
            instrument_id: VenueHolding.flat().with_shares(
                held[instrument_id][0], held[instrument_id][1]
            )
            for instrument_id in held
        }
        skipped_manual: set[str] = set()
        for instrument_id in specs:
            ledger = ledger_quantity(instrument_id)
            venue = held[instrument_id][2].quantity if instrument_id in held else Decimal("0")
            if skip_manual_holdings and ledger == 0 and venue != 0:
                side, size, _ = held[instrument_id]
                spec = specs[instrument_id]
                token_id = str(spec.yes_token_id if side is ContractSide.YES else spec.no_token_id)
                with self._fill_state_lock:
                    self._manual_holdings_excluded.add(instrument_id)
                skipped_manual.add(instrument_id)
                logger.warning(
                    "polymarket_discovered_market_manual_holding_skipped",
                    extra={
                        "instrument_id": instrument_id,
                        "token_side": side.value,
                        "token_id": token_id,
                        "venue_shares": str(size),
                        "ledger_quantity": str(ledger),
                        "detail": (
                            "discovered market already has wallet shares not recorded by this "
                            "bot; market left alone and will not be adopted or sold"
                        ),
                    },
                )
                continue
            if venue == 0 and ledger != 0:
                side = ContractSide.YES if ledger > 0 else ContractSide.NO
                residual = VenueHolding.flat().with_shares(side, abs(ledger))
                if self._token_routes(instrument_id, specs[instrument_id], residual, side) is False:
                    # Below the read's own sizeThreshold the venue cannot report
                    # it, so "venue flat" is not a contradiction. The residual is
                    # KEPT as this token's shares (dropping it breaks the
                    # next close) and routes as flat: safe only because every
                    # order on either token is at least the venue minimum, which
                    # is >= the threshold, so a routed-flat close of it is declined
                    # below the minimum instead of buying the opposite token.
                    # Loud: the ledger keeps a residual the venue read cannot see.
                    logger.error(
                        "polymarket_dust_ledger_residual_kept",
                        extra={
                            "instrument_id": instrument_id,
                            "ledger_quantity": str(ledger),
                            "visibility_threshold": str(POSITIONS_SIZE_THRESHOLD_SEED),
                        },
                    )
                    holdings[instrument_id] = residual
                    continue
            if (
                ledger != 0
                and (venue == 0 or (ledger > 0) != (venue > 0))
                and instrument_id not in left_to_fills
            ):
                logger.error(
                    "polymarket_ledger_venue_disagree",
                    extra={
                        "instrument_id": instrument_id,
                        "ledger_quantity": str(ledger),
                        "venue_quantity": str(venue),
                        "detail": "position unmanaged: venue read contradicts the ledger",
                    },
                )
                raise PolymarketHoldingsConflictError(
                    f"ledger holds {ledger} of {instrument_id!r} but the venue reports "
                    f"{venue}; position unmanaged until a venue read agrees. "
                    "USER-ONLY: no agent or automated process may move state aside "
                    "or change the engine's recovered state. The user first confirms "
                    "the funder's holding of BOTH tokens at the venue (see the "
                    "operator runbook); no supported tool clears one recovered position yet."
                )
        skipped: set[str] = set(skipped_manual)
        for instrument_id in specs:
            if instrument_id in skipped_manual:
                continue
            holding = holdings.get(instrument_id, VenueHolding.flat())
            with self._fill_state_lock:
                if self._holdings.get(instrument_id) != holdings_before_read[instrument_id]:
                    # A fill changed this holding while the venue read was in
                    # flight: the read predates it, so writing would drop the fill.
                    logger.warning(
                        "polymarket_holding_reconcile_skipped_fill_during_read",
                        extra={"instrument_id": instrument_id},
                    )
                    skipped.add(instrument_id)
                    continue
                self._holdings[instrument_id] = holding
                self._activity_at[instrument_id] = time.monotonic()
                for token_side in ContractSide:
                    self._wallet_sell_caps.pop((instrument_id, token_side), None)
            logger.info(
                "polymarket_holding_reconciled",
                extra={
                    "instrument_id": instrument_id,
                    "yes_shares": str(holding.yes_shares),
                    "no_shares": str(holding.no_shares),
                },
            )
        # A skipped instrument's read predates a fill: seeding the ledger from it would
        # drop that fill, so it is left out; the fill itself reaches the ledger through the
        # normal fill path.
        return {
            instrument_id: position
            for instrument_id, (_, _, position) in held.items()
            if instrument_id not in skipped
        }

    def _is_quiescent(self, instrument_id: str) -> bool:
        """No fill or reconcile inside the quiescence window and no live order:
        the data API lags a fill, so only then can a venue read disagree for real."""
        with self._fill_state_lock:
            if any(
                tracked.instrument_id == instrument_id
                and not tracked.cancel_confirmed
                and tracked.last_seen_filled < tracked.size
                for tracked in self._orders.values()
            ):
                return False
            idle = time.monotonic() - self._activity_at[instrument_id]
        return idle >= VENUE_DRIFT_QUIESCENCE_SECONDS

    def _read_holdings_drift(
        self, specs: Mapping[str, PolymarketExecutionSpec], timeout_seconds: float
    ) -> tuple[dict[str, VenueHolding], tuple[HoldingsDrift, ...]]:
        """Read quiescent holdings once and return ``(checked_before, drifts)``."""
        with self._fill_state_lock:
            before = {i: h for i, h in self._holdings.items() if i in specs}
        candidates = {i: specs[i] for i in before if self._is_quiescent(i)}
        if not candidates:
            return {}, ()
        venue = self._read_venue_positions(candidates, timeout_seconds)
        checked: dict[str, VenueHolding] = {}
        drifts: list[HoldingsDrift] = []
        with self._fill_state_lock:
            for instrument_id in candidates:
                if self._holdings.get(instrument_id) != before[instrument_id]:
                    continue
                if not self._is_quiescent(instrument_id):
                    continue
                checked[instrument_id] = before[instrument_id]
                reported = venue.get(instrument_id)
                for token_side in ContractSide:
                    venue_shares = (
                        reported[1]
                        if reported is not None and reported[0] is token_side
                        else Decimal("0")
                    )
                    held_shares = before[instrument_id].shares_of(token_side)
                    if venue_shares == held_shares:
                        continue
                    if venue_shares == 0 and held_shares < POSITIONS_SIZE_THRESHOLD_SEED:
                        continue
                    drifts.append(
                        HoldingsDrift(instrument_id, token_side, venue_shares, held_shares)
                    )
        return checked, tuple(drifts)

    def check_holdings_drift(
        self, specs: Mapping[str, PolymarketExecutionSpec], timeout_seconds: float
    ) -> tuple[HoldingsDrift, ...]:
        """Compare one venue read with the routing state of every quiescent
        reconciled instrument in ``specs``; detect-only.

        Never writes ``_holdings``, routing or the ledger. An instrument whose
        holding changed while the read was in flight is skipped. A token the
        venue does not report and the routing state holds below the read's own
        ``sizeThreshold`` is not drift: the venue cannot show it. A read failure
        raises (``PolymarketPositionsUnavailableError``/``PolymarketHoldingsConflictError``).
        """
        _, drifts = self._read_holdings_drift(specs, timeout_seconds)
        return drifts

    def _apply_drift_sell_caps(
        self,
        checked: Mapping[str, VenueHolding],
        drifts: tuple[HoldingsDrift, ...],
    ) -> tuple[list[tuple[HoldingsDrift, Optional[Decimal]]], list[tuple[str, ContractSide]]]:
        """Record observed wallet shortfalls as sell caps; clear caps once venue matches."""
        shortfalls = {
            (drift.instrument_id, drift.token_side): drift
            for drift in drifts
            if drift.venue_shares < drift.held_shares
        }
        updated: list[tuple[HoldingsDrift, Optional[Decimal]]] = []
        cleared: list[tuple[str, ContractSide]] = []
        with self._fill_state_lock:
            for instrument_id, before_holding in checked.items():
                if self._holdings.get(instrument_id) != before_holding:
                    continue
                if not self._is_quiescent(instrument_id):
                    continue
                for token_side in ContractSide:
                    key = (instrument_id, token_side)
                    shortfall = shortfalls.get(key)
                    if shortfall is not None:
                        previous = self._wallet_sell_caps.get(key)
                        self._wallet_sell_caps[key] = shortfall.venue_shares
                        if previous != shortfall.venue_shares:
                            updated.append((shortfall, previous))
                    elif (
                        key in self._wallet_sell_caps
                        and before_holding.shares_of(token_side) >= POSITIONS_SIZE_THRESHOLD_SEED
                    ):
                        del self._wallet_sell_caps[key]
                        cleared.append(key)
        return updated, cleared

    def poll_holdings_drift(self) -> None:
        """Rate-limited drift check: one structured ERROR per drifted token (and a
        distinct one when the read fails). Records observed wallet sell caps when
        the venue holds fewer shares than routing state so subsequent sells never
        exceed actual wallet holdings; clears a cap once the venue confirms the
        held quantity again. Never raises ``_holdings`` or adopts extra shares."""
        now = time.monotonic()
        if now < self._next_drift_read_at:
            return
        self._next_drift_read_at = now + VENUE_DRIFT_REREAD_INTERVAL_SECONDS
        try:
            checked, drifts = self._read_holdings_drift(
                self._contract_specs(), POSITIONS_READ_TIMEOUT_MIDRUN_SECONDS
            )
        except (PolymarketPositionsUnavailableError, PolymarketHoldingsConflictError) as exc:
            # sanctioned: venue positions read (I/O) and its typed refusal
            logger.exception(
                "polymarket_holdings_drift_read_failed",
                extra={"error_type": stored_class_name(exc)},
            )
            return
        updated_caps, cleared_caps = self._apply_drift_sell_caps(checked, drifts)
        for drift in drifts:
            logger.error(
                "polymarket_holdings_drift",
                extra={
                    "instrument_id": drift.instrument_id,
                    "token_side": drift.token_side.value,
                    "venue_shares": str(drift.venue_shares),
                    "held_shares": str(drift.held_shares),
                    "detail": (
                        "venue read is below routing state; subsequent sells capped at venue shares"
                        if drift.venue_shares < drift.held_shares
                        else "venue read differs from routing state; nothing was changed"
                    ),
                },
            )
        for drift, previous in updated_caps:
            logger.warning(
                "polymarket_holdings_drift_sell_cap_set",
                extra={
                    "instrument_id": drift.instrument_id,
                    "token_side": drift.token_side.value,
                    "venue_shares": str(drift.venue_shares),
                    "held_shares": str(drift.held_shares),
                    "previous_cap": None if previous is None else str(previous),
                },
            )
        for instrument_id, token_side in cleared_caps:
            logger.info(
                "polymarket_holdings_drift_sell_cap_cleared",
                extra={
                    "instrument_id": instrument_id,
                    "token_side": token_side.value,
                },
            )

    def _token_routes(
        self,
        instrument_id: str,
        spec: PolymarketExecutionSpec,
        holding: VenueHolding,
        side: ContractSide,
    ) -> Optional[bool]:
        """Whether ``side``'s held shares drive routing: ``True`` when
        it holds shares that are not routing dust, ``False`` when it holds none
        or only dust, ``None`` when that cannot be known (the fresh minimum read
        failed).

        The ONE place held shares are compared with a size threshold, lot or minimum: a token's
        residual is dust iff its shares are below the positions read's visibility threshold
        (``POSITIONS_SIZE_THRESHOLD_SEED``) AND it cannot be sold, i.e. floored to the venue lot it
        is below the smaller of both tokens' venue minimum, read FRESH. Dust never drives routing.
        Makes the fresh venue read only for shares strictly between zero and the threshold; never
        call it under ``_fill_state_lock``.
        """
        shares = holding.shares_of(side)
        if shares == 0:
            return False
        if shares >= POSITIONS_SIZE_THRESHOLD_SEED:
            return True
        minimum = self._fresh_dust_minimum(instrument_id, spec)
        if minimum is None:
            return None
        return shares.quantize(_VENUE_SIZE_LOT, rounding=ROUND_FLOOR) >= max(
            minimum, _VENUE_SIZE_LOT
        )

    def _fresh_dust_minimum(
        self, instrument_id: str, spec: PolymarketExecutionSpec
    ) -> Optional[Decimal]:
        """The smaller of BOTH tokens' venue minimum order size, or ``None`` when
        unknown: a failed or unparseable read, a non-finite value, or the pair
        of reads overrunning ``VENUE_DUST_MINIMUM_READ_BUDGET_SECONDS``
        (each read is cut off at what remains of it). Read FRESH from
        the order book, not from the order-path minimum cache, so a stale
        cached value can never decide it.
        """
        deadline = time.monotonic() + VENUE_DUST_MINIMUM_READ_BUDGET_SECONDS
        # Nothing from this read may escape: it runs inside the mid-run
        # registration hook and on the order path, where an escaping error
        # would end the engine run.
        smallest = capture_failure(
            "polymarket_exchange_adapter.fresh_dust_minimum",
            partial(self._smallest_venue_minimum, spec, deadline),
            project=no_detail,
            otherwise=partial(self._note_dust_minimum_unknown, instrument_id),
        )
        if smallest is None:
            return None
        self._dust_minimum_log.clear(instrument_id)
        return smallest

    def _smallest_venue_minimum(self, spec: PolymarketExecutionSpec, deadline: float) -> Decimal:
        minimums: list[Decimal] = []
        for token_id in (spec.yes_token_id, spec.no_token_id):
            minimum = self._venue_minimum(str(token_id), deadline - time.monotonic())
            if time.monotonic() > deadline:
                raise TimeoutError("venue minimum reads overran their budget")
            minimums.append(minimum)
        return min(minimums)

    def _note_dust_minimum_unknown(self, instrument_id: str, failure: FailureRecord[None]) -> None:
        """Throttled: on the order path it repeats every order during an outage."""
        failures = self._dust_minimum_log.record(
            instrument_id, OrderDeclineReason.ORDER_BOOK_UNAVAILABLE
        )
        if failures.due:
            logger.error(
                "polymarket_dust_minimum_unknown",
                extra={
                    "instrument_id": instrument_id,
                    "error_type": failure.error_type,
                    "consecutive_failures": failures.count,
                },
            )

    def reconcile_instrument(
        self, engine: "TradingEngine", instrument_id: str, spec: PolymarketExecutionSpec
    ) -> None:
        """Reconcile one instrument's routing state AND ledger from one read.

        For an instrument first seen after startup (an NBA game, a rolling
        successor contract). The ledger rule is ``seed_or_reconcile_position``'s
        (via ``reconcile_perp_positions``, as at startup):
        a position ``StateManager`` already recovered is topped up by the delta,
        never seeded a second time. Routing state is written even when that
        function finds nothing to change. When the bot's ledger is flat and the
        wallet already holds shares, the market is left alone and excluded
        rather than adopting those shares.
        """
        with self._fill_state_lock:
            if instrument_id in self._manual_holdings_excluded:
                return
        positions = self.reconcile_holdings(
            {instrument_id: spec},
            engine._tracker.get_position_quantity,
            POSITIONS_READ_TIMEOUT_MIDRUN_SECONDS,
            skip_manual_holdings=True,
        )
        with self._fill_state_lock:
            if instrument_id in self._manual_holdings_excluded:
                return
        reconcile_perp_positions(engine, positions, dust=self.unplaceable_below)

    def reconcile_at_startup(self, engine: "TradingEngine") -> None:
        """Startup reconciliation, after ``recover_sent_order`` cancelled the engine's own leftover
        orders: refuse to start over an order still open in one of its markets (nothing tells the
        customer's from one of its own whose record was lost), then set the routing state of every
        known instrument and reseed the ledger from the same venue read. A failed or contradicting
        read raises, so the engine does not start."""

        def book_price(instrument_id: str) -> Optional[Decimal]:
            position = engine._tracker.portfolio.get_position(instrument_id)
            return None if position is None or position.is_flat else position.current_price

        self._book_price = book_price
        self.assert_no_resting_orders()
        specs = self._contract_specs()
        venue_positions = self.reconcile_holdings(
            specs,
            engine._tracker.get_position_quantity,
            POSITIONS_READ_TIMEOUT_STARTUP_SECONDS,
            engine.recovered_working.left_to_fills,
        )
        quantities = {i: p.quantity for i, p in venue_positions.items()}
        reconcile_instruments_against_account(
            engine,
            list(specs),
            AccountStartupSnapshot(
                account_quantities=quantities,
                free_quantities=quantities,
                order_step=self.order_step,
                is_contract=lambda _i: False,
                is_equity=lambda _i: False,
            ),
        )

    def assert_no_resting_orders(self) -> None:
        """Refuse start over an order resting in one of the engine's markets (read fails closed)."""
        resting = self._open_orders_in(self._contract_specs())
        if resting:
            raise CustomerOrderAtFirstStartError("Polymarket", resting)

    def _open_orders_in(self, specs: Mapping[str, PolymarketExecutionSpec]) -> list[MarketOrder]:
        return self._open_orders().in_markets(
            {
                str(token): instrument_id
                for instrument_id, spec in specs.items()
                for token in (spec.yes_token_id, spec.no_token_id)
            }
        )

    def _open_orders(self) -> VenueOrderLedger:
        if self._mutation_gateway is not None:
            gateway = self._mutation_gateway
            raw_rows = self._venue_call(
                "get_open_orders",
                lambda: gateway.read_open_orders().payload,
            )
            if not isinstance(raw_rows, list):
                raise VenueOrderLedgerUnreadableError("Polymarket gateway open-order read invalid")
            return VenueOrderLedger.from_open_orders(raw_rows)
        rows = self._venue_call("get_open_orders", self._client.get_open_orders)
        if rows is None:
            raise VenueOrderLedgerUnreadableError("Polymarket open-order read failed")
        return VenueOrderLedger.from_open_orders(rows)

    def report_order_numbers(self, report: Callable[[str, str], None]) -> None:
        """Call ``report(client_order_id, order_number)`` between the signing and the post."""
        self._report_order_number = report

    def recover_sent_order(self, order: InFlightOrder) -> Optional[RecoveredVenueOrder]:
        """The order a previous process sent, cancelled first when it still works. An exit whose
        number the venue does not know needs no more attention: it is derived again from the
        position. Any other order counts as filled when the account holds exactly what it would
        have bought or sold, and is held otherwise."""
        self._records[order.client_order_id] = order
        found = self._find_recorded(order)
        if found is not None:
            return found
        if order.reduce_only and order.exchange_order_id is not None:
            return None
        if self._is_its_size(order, self._recovered_fills(order)):
            raise OrderStateUnknownError(f"another fill explains {order.client_order_id}")
        if self._is_its_size(order, self._moved_since_send(order)):
            return self._filled_by_holdings(order)
        raise OrderStateUnknownError(f"Polymarket has no order for {order.client_order_id}")

    def get_order_by_client_id(
        self, instrument_id: str, client_order_id: str
    ) -> Optional[RecoveredVenueOrder]:
        """The order sent under this id, by this process or an earlier one. ``None`` only when the
        venue does not know its number, no open order in its market is unexplained and the
        holdings are what this adapter knows of. An entry without a number never gets ``None``:
        the holdings can be late, and a second buy is worse than a bot that waits."""
        order = self._records.get(client_order_id)
        if order is None:
            raise OrderStateUnknownError(f"Polymarket order {client_order_id} has no saved record")
        if client_order_id in self._shown_by_holdings:
            return self._filled_by_holdings(order)
        found = self._find_recorded(order)
        if found is not None:
            return found
        with self._fill_state_lock:
            known_holding = self._holdings.get(instrument_id)
        unexplained = self._holdings_beyond(instrument_id, known_holding)
        if known_holding is not None and self._is_its_size(order, unexplained):
            self._refuse_if_another_fill_explains(instrument_id)
            self._take_into_holdings(order, known_holding)
            return self._filled_by_holdings(order)
        known = {tracked.venue_order_id for tracked in self._orders.values()}
        specs = {i: spec for i, spec in self._contract_specs().items() if i == order.instrument_id}
        if any(open_.exchange_order_id not in known for open_ in self._open_orders_in(specs)):
            raise OrderStateUnknownError("an open Polymarket order is not explained")
        if unexplained is None or abs(unexplained) > VENUE_POSITION_QUANTUM:
            raise OrderStateUnknownError(f"the holdings moved since {client_order_id} was sent")
        if order.exchange_order_id is None and not order.reduce_only:
            raise OrderStateUnknownError(f"entry {client_order_id} has no number to ask for")
        return None

    @staticmethod
    def _sent_size(order: InFlightOrder) -> Decimal:
        return order.quantity.quantize(_VENUE_SIZE_LOT, rounding=ROUND_FLOOR)

    def _is_its_size(self, order: InFlightOrder, moved: Optional[Decimal]) -> bool:
        size = self._sent_size(order)
        signed = size if order.side == "buy" else -size
        return moved is not None and abs(moved - signed) <= VENUE_POSITION_QUANTUM

    def _recovered_fills(self, order: InFlightOrder) -> Decimal:
        """What the other recovered orders on its instrument moved the position by."""
        total = Decimal("0")
        for other in self._records.values():
            if other.instrument_id != order.instrument_id or other is order:
                continue
            status = self.get_order_status(other.client_order_id)
            if status is not None:
                total += status.filled_quantity * (1 if other.side == "buy" else -1)
        return total

    def _filled_by_holdings(self, order: InFlightOrder) -> RecoveredVenueOrder:
        size = self._sent_size(order)
        self._shown_by_holdings[order.client_order_id] = size
        return RecoveredVenueOrder(
            exchange_order_id=order.client_order_id,
            instrument_id=order.instrument_id,
            side=order.side,
            quantity=order.quantity,
            limit_price=order.limit_price,
            status=OrderStatus.FILLED,
            filled_quantity=size,
        )

    def _holdings_beyond(
        self, instrument_id: str, holding: Optional[VenueHolding]
    ) -> Optional[Decimal]:
        """What the venue reports beyond ``holding``, the start's read plus every fill since."""
        if holding is None or instrument_id not in self._contract_specs():
            return None
        position = self.get_positions().get(instrument_id)
        reported = Decimal("0") if position is None else position.quantity
        return reported - (holding.yes_shares - holding.no_shares)

    def _refuse_if_another_fill_explains(self, instrument_id: str) -> None:
        """A holdings move can be the fill of another order: one read a moment ago that the
        holdings page shows late, or one not read yet. Reading the latter changes the holding, and
        ``_take_into_holdings`` then refuses."""
        with self._fill_state_lock:
            last = self._activity_at.get(instrument_id)
            unfilled = [
                order_id
                for order_id, tracked in self._orders.items()
                if tracked.instrument_id == instrument_id
                and tracked.last_seen_filled < tracked.size
            ]
        if last is not None and time.monotonic() - last < VENUE_DRIFT_QUIESCENCE_SECONDS:
            raise OrderStateUnknownError(f"{instrument_id} changed too recently to compare")
        for order_id in unfilled:
            self.get_fills(order_id)

    def _take_into_holdings(self, order: InFlightOrder, known: VenueHolding) -> None:
        """Move the routing state by an order the holdings prove, as its fills would have."""
        size, instrument_id = self._sent_size(order), order.instrument_id
        closed, opened = (
            (ContractSide.YES, ContractSide.NO)
            if order.side == "sell"
            else (ContractSide.NO, ContractSide.YES)
        )
        held = known.shares_of(closed)
        moved = (
            known.with_shares(closed, held - size)
            if held >= size
            else known.with_shares(opened, known.shares_of(opened) + size)
        )
        with self._fill_state_lock:
            if self._holdings.get(instrument_id) != known:
                raise OrderStateUnknownError(f"{instrument_id} filled while its holding was read")
            self._holdings[instrument_id] = moved
            self._activity_at[instrument_id] = time.monotonic()

    def _fill_by_holdings(self, order_id: str) -> Fill:
        order = self._records[order_id]
        price = None if self._book_price is None else self._book_price(order.instrument_id)
        if price is None:
            position = self.get_positions().get(order.instrument_id)
            price = None if position is None else position.entry_price
        if price is None:
            raise OrderStateUnknownError(f"no price is known for Polymarket order {order_id}")
        return Fill(
            fill_id=f"holdings:{order_id}",
            order_id=order_id,
            instrument_id=order.instrument_id,
            timestamp=datetime.now(timezone.utc),
            quantity=self._shown_by_holdings[order_id],
            price=price,
            fees=Decimal("0"),
        )

    def _remember_sent(self, order: Order, number: Optional[str]) -> None:
        self._sent_here.add(order.order_id)
        self._records[order.order_id] = InFlightOrder(
            order.order_id,
            order.instrument_id,
            order.side,
            order.quantity,
            order.reduce_only,
            sent_at=datetime.now(timezone.utc),
            limit_price=order.limit_price,
            exchange_order_id=number,
        )

    def _moved_since_send(self, order: InFlightOrder) -> Optional[Decimal]:
        """How far the venue position is from what it was just before the send."""
        if order.position_before is None or order.instrument_id not in self._contract_specs():
            return None
        position = self.get_positions().get(order.instrument_id)
        now = Decimal("0") if position is None else position.quantity
        return now - order.position_before

    def _find_recorded(self, order: InFlightOrder) -> Optional[RecoveredVenueOrder]:
        """The recorded order by its number, cancelled when it still works; ``None`` when the venue
        does not know the number or none was saved."""
        client_order_id = order.client_order_id
        if client_order_id not in self._orders:
            row = self._order_by_number(order)
            if row is None:
                return None
            self._orders[client_order_id] = self._recorded_state(order, row)
        status = self.get_order_status(client_order_id)
        if status is not None and status.status in (OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED):
            self.cancel_order(client_order_id)
            status = self.get_order_status(client_order_id)
        if status is None:
            raise OrderStateUnknownError(f"Polymarket order {client_order_id} is not tracked")
        return RecoveredVenueOrder(
            exchange_order_id=self._orders[client_order_id].reported_order_id,
            instrument_id=order.instrument_id,
            side=order.side,
            quantity=order.quantity,
            limit_price=order.limit_price,
            status=status.status,
            filled_quantity=status.filled_quantity,
        )

    def _order_by_number(self, order: InFlightOrder) -> Optional[Mapping[str, object]]:
        number = order.exchange_order_id
        if number is None:
            return None
        unreadable = f"Polymarket order {_reported_venue_id(number)[:20]} could not be read"
        gateway = self._mutation_gateway
        try:
            row = (
                self._client.get_order(number)
                if gateway is None
                else gateway.read_order(number).payload
            )
        except PolymarketClobApiError as exc:
            if exc.status_code == HTTPStatus.NOT_FOUND:
                return None
            raise OrderStateUnknownError(unreadable) from None
        except (PolymarketClobCallUnavailableError, GatewayTransportError, OSError):
            raise OrderStateUnknownError(unreadable) from None
        if not isinstance(row, dict):
            raise OrderStateUnknownError(unreadable)
        return row

    @staticmethod
    def _recorded_state(order: InFlightOrder, row: Mapping[str, object]) -> _ClientOrderState:
        number = str(order.exchange_order_id)
        try:
            venue_side = str(row["side"]).upper()
            price, size = Decimal(str(row["price"])), Decimal(str(row["original_size"]))
            token_id = str(row["asset_id"])
        except (KeyError, ArithmeticError):
            raise OrderStateUnknownError(
                f"Polymarket order {_reported_venue_id(number)[:20]} is not readable"
            ) from None
        if (
            venue_side not in ("BUY", "SELL")
            or not 0 < price < 1
            or not 0 < size <= order.quantity
            or order.sent_at is None
        ):
            raise OrderStateUnknownError(
                f"Polymarket order {_reported_venue_id(number)[:20]} does not match its record"
            )
        same_direction = (order.side == "buy") == (venue_side == "BUY")
        return _ClientOrderState(
            venue_order_id=number,
            reported_order_id=_reported_venue_id(number),
            instrument_id=order.instrument_id,
            token_id=token_id,
            venue_side=venue_side,
            engine_side=order.side,
            price=TokenPrice(ContractSide.YES if same_direction else ContractSide.NO, price),
            size=size,
            trades_after=int(order.sent_at.timestamp()) - POLYMARKET_TRADES_LOOKBACK_SECONDS,
            record=order,
        )

    def reconcile_registered_instrument(self, engine: "TradingEngine", instrument_id: str) -> bool:
        """Registration hook for the static path: reconcile an instrument
        registered after startup (a rolling successor contract) before it can
        trade. Returns whether it is settled; ``False`` asks to be called again.

        Never raises for an unreadable or conflicting venue holding: this runs
        mid-run, and ending the process would also end the protective exits of
        every other instrument. The instrument stays UNRECONCILED (its orders
        are declined ``HOLDINGS_UNRECONCILED``), the failure is logged as a
        typed ERROR event, and the read is retried with bounded exponential
        backoff on later calls. Instruments already reconciled, and those with
        no Polymarket spec (e.g. a reference price feed), are settled as is.
        """
        # The rolling coordinator thread and the streaming loop can both
        # register the same successor. One reconcile per instrument at a time,
        # and nobody WAITS behind a network read: a second caller while one is
        # in flight gets DEFERRED (False) at once and retries on a later
        # registration. The lock guards only the in-flight set, never the read.
        with self._reconcile_lock:
            if instrument_id in self._reconciles_in_flight:
                return False
            self._reconciles_in_flight.add(instrument_id)
        try:
            return self._reconcile_registered_instrument_exclusive(engine, instrument_id)
        finally:
            with self._reconcile_lock:
                self._reconciles_in_flight.discard(instrument_id)

    def _reconcile_registered_instrument_exclusive(
        self, engine: "TradingEngine", instrument_id: str
    ) -> bool:
        if instrument_id in self._holdings:
            return True
        spec = self._contract_specs().get(instrument_id)
        if spec is None:
            return True
        with self._fill_state_lock:
            if instrument_id in self._manual_holdings_excluded:
                return False
        retry = self._reconcile_retries.get(instrument_id)
        if retry is not None and time.monotonic() < retry.next_attempt_at:
            return False
        reconciled = False
        try:
            self.reconcile_instrument(engine, instrument_id, spec)
            with self._fill_state_lock:
                excluded_manual = instrument_id in self._manual_holdings_excluded
            reconciled = not excluded_manual
        except PolymarketPositionsSaturatedError as exc:
            # sanctioned: venue positions read (I/O), refused before reading
            return self._defer_reconcile(engine, instrument_id, retry, exc, saturated=True)
        except (PolymarketPositionsUnavailableError, PolymarketHoldingsConflictError) as exc:
            # sanctioned: venue positions read (I/O) and its typed refusal
            return self._defer_reconcile(engine, instrument_id, retry, exc, saturated=False)
        finally:
            if not reconciled:
                self._holdings.pop(instrument_id, None)
        if not reconciled:
            self._reconcile_retries.pop(instrument_id, None)
            return False
        if retry is not None:
            logger.info(
                "polymarket_holdings_reconcile_recovered",
                extra={"instrument_id": instrument_id, "attempts": retry.attempts},
            )
            del self._reconcile_retries[instrument_id]
        return True

    def _defer_reconcile(
        self,
        engine: "TradingEngine",
        instrument_id: str,
        retry: Optional[ReconcileRetry],
        exc: Exception,
        *,
        saturated: bool,
    ) -> bool:
        """Leave ``instrument_id`` unreconciled and schedule its next read.
        ``saturated``: the read was refused because earlier positions reads
        are still blocked on the network (no read was attempted)."""
        attempts = 1 if retry is None else retry.attempts + 1
        delay = min(
            VENUE_HOLDINGS_RETRY_INITIAL_SECONDS
            * 2 ** min(attempts - 1, VENUE_HOLDINGS_RETRY_MAX_EXPONENT),
            VENUE_HOLDINGS_RETRY_MAX_SECONDS,
        )
        # Stamped AFTER the failed read returned: a read that blocked for its
        # whole timeout must not eat the wait it is meant to start.
        self._reconcile_retries[instrument_id] = ReconcileRetry(attempts, time.monotonic() + delay)
        ledger_quantity = engine._tracker.get_position_quantity(instrument_id)
        logger.error(
            "polymarket_holdings_reconcile_deferred",
            extra={
                "instrument_id": instrument_id,
                "error_type": stored_class_name(exc),
                "attempts": attempts,
                "retry_in_seconds": delay,
                "ledger_quantity": str(ledger_quantity),
                "positions_reads_saturated": saturated,
            },
        )
        if ledger_quantity != 0:
            # A close cannot be routed without knowing the held token: the
            # position is unmanaged until a read succeeds (like a halt).
            logger.error(
                "polymarket_unreconciled_instrument_has_ledger_position",
                extra={
                    "instrument_id": instrument_id,
                    "ledger_quantity": str(ledger_quantity),
                    "detail": "position unmanaged: venue holding unreconciled",
                },
            )
            if saturated:
                # Gauge: blocked positions-read workers while a held position
                # waits on a read that will not even be attempted.
                logger.error(
                    "polymarket_positions_reads_saturated_position_unmanaged",
                    extra={
                        "instrument_id": instrument_id,
                        "ledger_quantity": str(ledger_quantity),
                        "blocked_positions_reads": self._positions_reads.live_workers(),
                    },
                )
        return False

    def _spec_for(self, instrument_id: str) -> PolymarketExecutionSpec:
        specs = self._contract_specs()
        spec = specs.get(instrument_id)
        if spec is None:
            raise RuntimeError(
                f"Polymarket execution spec unavailable for {instrument_id!r}; "
                f"spec_keys={list(specs)[:20]!r}"
            )
        return spec

    def _pre_populate(self, token_id: str, tick_size: str, neg_risk: bool) -> None:
        self._client.seed_market(token_id, tick_size=tick_size, neg_risk=neg_risk)

    def _order_book(self, token_id: str, timeout_seconds: float) -> object:
        """Uncached (a price quote goes stale immediately) RAW order-book
        payload for one token, cut off at ``timeout_seconds`` by the client's
        read lane. Read only through ``polymarket_order_book``'s parsers, each
        of which validates just the part it returns."""
        return self._client.order_book(token_id, timeout_seconds)

    def _venue_minimum(self, token_id: str, timeout_seconds: float) -> Decimal:
        """Uncached venue minimum order size for one token; the level arrays
        are neither needed nor validated."""
        return parse_min_order_size(self._order_book(token_id, timeout_seconds))

    def _min_order_size(self, token_id: str) -> Decimal:
        """Venue minimum order size for one token — cached for the adapter's
        lifetime, mirroring the deleted legacy adapter's ``_min_order_size``."""
        cached = self._min_order_size_by_token.get(token_id)
        if cached is not None:
            return cached
        minimum = self._venue_minimum(
            token_id, clob_lanes.POLYMARKET_CLOB_CALL_BUDGET.total_seconds
        )
        self._min_order_size_by_token[token_id] = minimum
        return minimum

    def _venue_call(
        self,
        venue_call: str,
        call: Callable[[], _VenueCallResult],
        **context: object,
    ) -> Optional[_VenueCallResult]:
        """Run one READ venue call, turning a venue rejection into ``None``.

        Only used for reads (status/cancel/fills polling) — never for
        ``submit_order``, whose success/failure/ambiguous split is handled
        explicitly so a network error there can raise
        ``OrderStateUnknownError`` instead of silently collapsing to ``None``.
        A call the client's read lane cuts off (``POLYMARKET_CLOB_CALL_BUDGET``
        per HTTP exchange) or whose gateway link fails is ``None`` too: every caller
        already reads ``None`` as "unknown" (an unreadable order state, an
        unconfirmed cancel).
        """
        venue_failure: PolymarketClobApiError
        try:
            return call()
        except (PolymarketClobCallUnavailableError, GatewayTransportError, OSError) as exc:
            logger.exception(
                "polymarket_venue_call_unavailable",
                extra={
                    "venue_call": venue_call,
                    "error_type": stored_class_name(exc),
                    "live_clob_reads": self._client.live_reads(),
                    **context,
                },
            )
            return None
        except PolymarketClobApiError as exc:
            venue_failure = exc
        logger.error(
            "Polymarket venue call failed",
            extra={
                "venue_call": venue_call,
                "venue_status_code": venue_failure.status_code,
                # Type and frame only: the venue's error text can echo the
                # (venue-supplied) order id or a request URL.
                "venue_error": exception_label(venue_failure),
                **context,
            },
        )
        return None

    def _read_order_trades(self, tracked: "_ClientOrderState") -> Optional[List[dict]]:
        """The account's trade records for this order's market and token since
        submission (``GET /data/trades``), or ``None`` when a read failed.

        ``associate_trades`` is deprecated on CLOB responses, so the order's trades
        are found by identity instead: the caller keeps the records whose
        ``taker_order_id`` or ``maker_orders[].order_id`` is this order's.
        """
        order_id = tracked.reported_order_id[:20]
        condition_id = tracked.condition_id
        if condition_id is None:
            market = self._venue_call(
                "markets_by_token",
                lambda: self._client.condition_id(tracked.token_id),
                order_id=order_id,
            )
            if not isinstance(market, str):
                return None
            condition_id = tracked.condition_id = market
        params = TradeQuery(
            market=condition_id, asset_id=tracked.token_id, after=tracked.trades_after
        )
        trades: List[dict] = []
        cursor: Optional[str] = None
        for _ in range(POLYMARKET_TRADES_MAX_PAGES):
            if self._mutation_gateway is not None:
                gateway = self._mutation_gateway
                page_cursor = cursor or ""
                page = self._venue_call(
                    "get_trades",
                    partial(
                        self._gateway_trades_page,
                        gateway,
                        condition_id,
                        tracked.token_id,
                        page_cursor,
                    ),
                    order_id=order_id,
                )
            else:
                page = self._venue_call(
                    "get_trades",
                    partial(self._client.get_trades_paginated, params, cursor),
                    order_id=order_id,
                )
            if not isinstance(page, dict):
                return None
            rows = page["trades"]
            if not isinstance(rows, list):
                return None
            trades.extend(rows)
            next_cursor = page.get("next_cursor")
            if not isinstance(next_cursor, str) or next_cursor == POLYMARKET_TRADES_END_CURSOR:
                return trades
            cursor = next_cursor
        logger.error(
            "polymarket_trades_page_cap_reached",
            extra={"order_id": order_id, "pages": POLYMARKET_TRADES_MAX_PAGES},
        )
        return trades

    def _resolve_trades(self, tracked: "_ClientOrderState", matched: Decimal) -> None:
        """Record (once each) this order's executions from the account's trades.

        ``matched`` is the order's cumulative matched size: nothing is read once the
        recorded legs already cover it. The read runs outside
        ``_fill_state_lock``; each result is committed under it, once per trade id.
        """
        with self._fill_state_lock:
            recorded = sum(
                (leg.size for legs in tracked.trade_executions.values() for leg in legs),
                Decimal("0"),
            )
        if recorded >= matched:
            return
        # A failed read leaves the fill unpriced (limit-bound fallback). Type and
        # frame only, never the traceback text: a read error can embed the request
        # URL carrying the funder address.
        trades = capture_failure(
            "polymarket_exchange_adapter.get_trades",
            partial(self._read_order_trades, tracked),
            project=exception_label,
            otherwise=partial(_warn_get_trades_failed, tracked.reported_order_id),
        )
        for trade in trades or []:
            if not isinstance(trade, dict):
                continue
            trade_id = trade.get("id")
            if not isinstance(trade_id, str) or trade_id in tracked.trade_executions:
                continue
            # Venue-supplied too: logged only through the closed shape.
            reported_trade_id = _reported_venue_id(trade_id)
            try:
                legs = self._our_legs(tracked, trade)
            except (KeyError, TypeError, ArithmeticError, ValueError, OverflowError, OSError):
                logger.exception(
                    "Polymarket trade record unparseable", extra={"trade_id": reported_trade_id}
                )
                continue
            if not legs:
                continue
            raw_status = trade.get("status")
            status = (
                raw_status.upper().removeprefix(POLYMARKET_TRADE_STATUS_PREFIX)
                if isinstance(raw_status, str) and raw_status.isascii()
                else ""
            )
            if status not in VENUE_TRADE_STATUSES_EXECUTED:
                logger.warning(
                    "Polymarket trade not an executed fill; leaving unpriced",
                    extra={
                        "trade_id": reported_trade_id,
                        "trade_status": _status_token(raw_status),
                    },
                )
                continue
            with self._fill_state_lock:
                if trade_id not in tracked.trade_executions:
                    tracked.trade_executions[trade_id] = legs
                    tracked.unpriced_legs.extend(legs)

    @staticmethod
    def _our_legs(tracked: "_ClientOrderState", trade: dict) -> List[_ExecutionLeg]:
        """This order's executions inside one CLOB trade record.

        As taker (``taker_order_id`` is ours) the trade's top-level price/size
        are ours. As maker the trade's size is the WHOLE trade; our share is
        each ``maker_orders`` entry whose ``order_id`` is ours
        (``matched_amount`` at that leg's ``price``). The maker/taker role travels
        with the leg because the venue fee is charged per leg.
        """
        trade_id = str(trade.get("id") or "")
        match_time = _parse_polymarket_timestamp(trade.get("match_time"))
        if str(trade["taker_order_id"]) == tracked.venue_order_id:
            return [
                _ExecutionLeg(
                    price=Decimal(str(trade["price"])),
                    size=Decimal(str(trade["size"])),
                    is_maker=False,
                    trade_id=trade_id,
                    leg_index=0,
                    match_time=match_time,
                )
            ]
        return [
            _ExecutionLeg(
                price=Decimal(str(leg["price"])),
                size=Decimal(str(leg["matched_amount"])),
                is_maker=True,
                trade_id=trade_id,
                leg_index=idx,
                match_time=match_time,
            )
            for idx, leg in enumerate(trade["maker_orders"])
            if str(leg["order_id"]) == tracked.venue_order_id
        ]

    @staticmethod
    def _weighted_price(executions: List[_ExecutionLeg]) -> Optional[Decimal]:
        total = sum((leg.size for leg in executions), Decimal("0"))
        if total <= 0:
            return None
        return sum((leg.price * leg.size for leg in executions), Decimal("0")) / total

    def _plan_fill(self, tracked: "_ClientOrderState", delta: Decimal) -> _FillPlan:
        """Plan the NEWLY observed ``delta`` shares without mutating order state.

        The CLOB order record carries only its LIMIT price and the ids of its
        matched trades; execution prices live on the trade records. Resolved
        legs are consumed FIFO from ``unpriced_legs``, exactly ``delta`` shares
        in total (a leg is split if it straddles the boundary). Any part of
        ``delta`` with no resolved leg is planned at the limit price (worst-case
        bound for the taker) and remembered in ``limit_booked`` so a trade that
        resolves later does not price the NEXT delta with shares already booked
        at the limit. Makes no venue call and changes nothing: the caller
        resolves the trades first, outside the lock this runs under, and applies
        the plan only after the fill's fee has been priced.
        """
        pending = list(tracked.unpriced_legs)
        limit_booked = tracked.limit_booked
        # Shares already booked at the limit that have since resolved: drop them.
        while limit_booked > 0 and pending:
            head = pending[0]
            skip = min(head.size, limit_booked)
            limit_booked -= skip
            if head.size > skip:
                pending[0] = _ExecutionLeg(
                    head.price,
                    head.size - skip,
                    head.is_maker,
                    trade_id=head.trade_id,
                    leg_index=head.leg_index,
                    match_time=head.match_time,
                    chunk_index=head.chunk_index + 1,
                )
            else:
                pending.pop(0)
        consumed: List[_ExecutionLeg] = []
        remaining = delta
        while remaining > 0 and pending:
            head = pending[0]
            use = min(head.size, remaining)
            consumed.append(
                _ExecutionLeg(
                    head.price,
                    use,
                    head.is_maker,
                    trade_id=head.trade_id,
                    leg_index=head.leg_index,
                    match_time=head.match_time,
                    chunk_index=head.chunk_index,
                )
            )
            remaining -= use
            if head.size > use:
                pending[0] = _ExecutionLeg(
                    head.price,
                    head.size - use,
                    head.is_maker,
                    trade_id=head.trade_id,
                    leg_index=head.leg_index,
                    match_time=head.match_time,
                    chunk_index=head.chunk_index + 1,
                )
            else:
                pending.pop(0)
        if remaining > 0:
            limit_booked += remaining
        return _FillPlan(
            legs=tuple(consumed),
            limit_size=remaining,
            unpriced_legs=tuple(pending),
            limit_booked=limit_booked,
        )

    def _fill_token_price(self, tracked: "_ClientOrderState", plan: _FillPlan) -> TokenPrice:
        """Size-weighted routed-token price of the fill the plan books."""
        executions = list(plan.legs)
        if plan.limit_size > 0:
            executions.append(_ExecutionLeg(tracked.price.price, plan.limit_size, is_maker=False))
        weighted = self._weighted_price(executions)
        if weighted is None:
            raise RuntimeError(f"no priced size for positive fill delta; plan={plan}")
        return TokenPrice(tracked.price.side, weighted)

    def fee_schedule_for(self, instrument_id: str) -> Optional[VenueFeeSchedule]:
        """Return the active ``VenueFeeSchedule`` for ``instrument_id``, or ``None``."""
        if not is_priced(self._fee_rates, instrument_id):
            return None
        return self._fee_rates.schedule_for(instrument_id)

    def _fill_fee(self, instrument_id: str, plan: _FillPlan, limit_price: Decimal) -> Decimal:
        """The fill's venue fee: the SUM of each consumed leg's own fee.

        Resolve the schedule BEFORE mutating any order state, so a ``FeeScheduleMissingError``
        leaves it untouched for a later poll.
        """
        schedule: VenueFeeSchedule = self._fee_rates.schedule_for(instrument_id)
        fee = sum(
            (schedule.fee(leg.size, leg.price, leg.is_maker) for leg in plan.legs),
            Decimal("0"),
        )
        if plan.limit_size > 0:
            fee += schedule.fee(plan.limit_size, limit_price, is_maker=False)
        return fee

    def _average_fill_price(
        self, tracked: "_ClientOrderState", matched: Decimal
    ) -> Optional[TokenPrice]:
        """Size-weighted routed-token price over every trade matched so far, or None."""
        self._resolve_trades(tracked, matched)
        price = self._weighted_price(
            [leg for legs in tracked.trade_executions.values() for leg in legs]
        )
        return None if price is None else TokenPrice(tracked.price.side, price)

    def _get_order_state(self, tracked: _ClientOrderState) -> VenueResponse:
        """The venue's own record of one order; raises when it cannot be read.

        A failed read is NOT an order with nothing matched. Every caller here
        derives ``filled_size`` from this response, and ``_filled_size_from_
        order({})`` is ``0`` — so returning ``{}`` on a 4xx/5xx let a GET
        failure right after a CONFIRMED cancel (which reaches the
        ``cancel_confirmed`` branch of :meth:`get_order_status` and reports
        CANCELLED) book a matched position as definitively flat. The engine
        would then trade on against a phantom.

        ``OrderStateUnknownError`` keeps unknown unknown: ``LiveAdapter``
        re-polls status with backoff (so a transient failure still resolves)
        and latches HALT if it never clears, rather than booking a no-fill.
        """
        if self._mutation_gateway is not None:
            gateway = self._mutation_gateway
            state = self._venue_call(
                "get_order",
                lambda: self._coerce_venue_response(
                    gateway.read_order(tracked.venue_order_id).payload
                ),
                exchange_order_id=tracked.reported_order_id[:20],
            )
        else:
            state = self._venue_call(
                "get_order",
                lambda: self._client.get_order(tracked.venue_order_id),
                exchange_order_id=tracked.reported_order_id[:20],
            )
        if state is None:
            raise OrderStateUnknownError(
                f"Polymarket order state unreadable for {tracked.reported_order_id[:20]}"
            )
        return state

    def _order_record(self, tracked: _ClientOrderState, raw: VenueResponse) -> tuple[str, Decimal]:
        try:
            return self._parse_order_record(raw)
        except OrderStateUnknownError as exc:
            status = raw.get("status") if isinstance(raw, dict) else None
            logger.exception(
                "polymarket_order_record_unreadable",
                extra={
                    "order_id": tracked.reported_order_id[:20],
                    "venue_status_token": _status_token(status),
                    "detail": str(exc),
                },
            )
            raise

    @staticmethod
    def _parse_order_record(raw: VenueResponse) -> tuple[str, Decimal]:
        """The CLOB order record's (upper-case status, matched size), or raise.

        Parse boundary for venue data: a body that is not an object,
        whose status is not one the CLOB uses, or that does not carry exactly
        one matched-size field holding a finite, non-negative number has no
        answer in it. That is ``OrderStateUnknownError``, never a zero fill: a
        missing field read as ``0`` cleared a HALT on an error page. The text
        never echoes the body (it can carry a request URL).
        """
        if not isinstance(raw, dict):
            raise OrderStateUnknownError(
                f"Polymarket order record is not an object ({type(raw).__name__})"
            )
        status = raw.get("status")
        if (
            not isinstance(status, str)
            or not status.isascii()
            or status.upper() not in _KNOWN_STATUSES
        ):
            raise OrderStateUnknownError(
                f"Polymarket order record has no known status ({_status_token(status)})"
            )
        present = [key for key in _ORDER_SIZE_KEYS if key in raw]
        if len(present) != 1:
            raise OrderStateUnknownError(
                f"Polymarket order record carries {len(present)} matched-size fields, not 1"
            )
        value = raw[present[0]]
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise OrderStateUnknownError("Polymarket order record matched size is not a number")
        try:
            size = Decimal(str(value))
        except ArithmeticError:
            raise OrderStateUnknownError(
                "Polymarket order record matched size is not a number"
            ) from None
        if not size.is_finite() or size < 0:
            raise OrderStateUnknownError("Polymarket order record matched size is out of domain")
        return status.upper(), size

    def _route_token_and_side(
        self,
        signed_quantity: Decimal,
        held: Optional[ContractSide],
        spec: PolymarketExecutionSpec,
    ) -> tuple[str, str]:
        """Resolve (token_id, venue_side) for a signed instrument order: an
        engine BUY sells NO when ``held`` is NO, else buys YES; an engine SELL
        sells YES when ``held`` is YES, else buys NO. Shared by both the LIMIT path
        (``_route``, below) and the MARKET path (``submit_order``), which must
        route BEFORE it knows which side of the order book to price from.
        """
        yes_token = str(spec.yes_token_id)
        no_token = str(spec.no_token_id)
        # ``held`` is the token this order may sell, when ``_token_routes`` says
        # its shares route or the order is reduce-only (``submit_order``); dust
        # never routes an opening order.
        if signed_quantity > 0:
            if held is ContractSide.NO:
                return no_token, "SELL"
            return yes_token, "BUY"
        if held is ContractSide.YES:
            return yes_token, "SELL"
        return no_token, "BUY"

    def _route(
        self,
        spec: PolymarketExecutionSpec,
        signed_quantity: Decimal,
        held: Optional[ContractSide],
        yes_price: Decimal,
    ) -> tuple[str, str, Decimal]:
        """Resolve (token_id, venue_side, venue_price) for a signed instrument
        LIMIT order at an explicit yes-terms price."""
        token_id, venue_side = self._route_token_and_side(signed_quantity, held, spec)
        token_price = TokenPrice.from_yes(self._token_side(spec, token_id), yes_price)
        return token_id, venue_side, token_price.price

    def _token_side(self, spec: PolymarketExecutionSpec, token_id: str) -> ContractSide:
        """Which side of ``spec``'s binary contract ``token_id`` is."""
        if token_id == str(spec.yes_token_id):
            return ContractSide.YES
        if token_id == str(spec.no_token_id):
            return ContractSide.NO
        raise RuntimeError(f"token {token_id[:20]!r} is neither side of its contract spec")

    def submit_order(self, order: Order) -> OrderSubmission:
        """See module docstring for the definite-decline vs ambiguous split."""
        require_deployed_env_for("PolymarketExchangeAdapter.submit_order")
        plan = self._order_plan(order)
        if isinstance(plan, OrderSubmission):
            return plan
        if self._mutation_gateway is not None:
            return self._submit_via_gateway(order, plan)
        require_unmanaged_direct_mutation("PolymarketExchangeAdapter.submit_order")
        # Pre-send: ``create_order`` signs locally and at most READS (tick size /
        # neg-risk, pre-populated above) on the client's bounded read lane -- it
        # never posts. Any failure here sent nothing, so it is a typed no-retry
        # decline, never ``OrderStateUnknownError``.
        # Type and raising frame only, never str(exc): a signing error may carry key
        # material, a read error the request URL.
        report_number = self._report_order_number

        def _build_and_number() -> tuple[SignedOrder, Optional[str]]:
            require_deployed_env_for("PolymarketExchangeAdapter.submit_order._build_and_number")
            made = self._client.create_order(
                token_id=plan.token_id,
                price=float(plan.price),
                size=float(plan.size),
                side=plan.venue_side,
            )
            return made, None if report_number is None else self._client.order_number(made)

        built = attempt("polymarket_exchange_adapter.create_order", _build_and_number)
        build_failure = built.failure
        if build_failure is not None:
            return self._decline(
                order,
                OrderDeclineReason.ORDER_BUILD_FAILED,
                f"create_order failed ({build_failure.error_type} at {build_failure.frame}); "
                "nothing submitted",
            )
        signed, number = built.unwrap()
        if report_number is not None and number is not None:
            report_number(order.order_id, number)
        self._remember_sent(order, number)
        sent_at = datetime.now(timezone.utc)
        post_cause: Optional[CapturedCauseError] = None
        try:
            posted = attempt(
                "polymarket_exchange_adapter.post_order",
                lambda: self._client.post_order(signed),
                propagate=(PolymarketClobApiError,),
            )
        except PolymarketClobApiError as exc:
            # The client raises this for an HTTP error answer and, with ``status_code=None``,
            # for a transport failure. The venue's text is kept only on a definite refusal.
            cause = (
                str(exc.error_msg)
                if definite_refusal_status(exc.status_code)
                else f"status={exc.status_code}"
            )
            answer = PlaceAnswer(None, exc.status_code, None, cause)
            post_cause = CapturedCauseError(exception_type_name(exc), exception_origin(exc))
        else:
            post_failure = posted.failure
            if post_failure is None:
                answer = _place_answer(posted.value)
            else:
                answer = PlaceAnswer(None, None, None, f"post failed ({post_failure.error_type})")
                post_cause = post_failure.as_cause()
        submission = settle_place(
            order, answer, _NoPlacementLookup(answer, post_cause), sent_at=sent_at, clock=time
        )
        if submission.exchange_order_id is None:
            return self._decline(
                order,
                OrderDeclineReason.VENUE_REJECTED,
                str(submission.error_message),
                telemetry=_DeclineTelemetry(
                    sent_at=submission.sent_at,
                    confirmed_at=submission.confirmed_at,
                    best_bid=plan.best_bid,
                    best_ask=plan.best_ask,
                    quote_as_of=plan.quote_as_of,
                ),
            )
        return self._track_accepted(
            order,
            plan,
            submission.exchange_order_id,
            sent_at=submission.sent_at,
            confirmed_at=submission.confirmed_at,
        )

    @staticmethod
    def _coerce_venue_response(payload: object) -> VenueResponse:
        if isinstance(payload, (dict, str)):
            return payload
        raise RuntimeError(f"unexpected Polymarket gateway payload type: {type(payload).__name__}")

    @classmethod
    def _gateway_trades_page(
        cls,
        gateway: PolymarketMutationGateway,
        condition_id: str,
        token_id: str,
        cursor: str,
    ) -> VenueResponse:
        return cls._coerce_venue_response(
            gateway.read_trades_paginated(
                maker_address=None,
                market=condition_id,
                asset_id=token_id,
                cursor=cursor,
            ).payload
        )

    def _submit_via_gateway(self, order: Order, plan: _OrderPlan) -> OrderSubmission:
        gateway = self._mutation_gateway
        if gateway is None:
            raise RuntimeError("gateway submit called without a configured mutation gateway")
        tick_size, neg_risk = self._client.seeded_market(plan.token_id)
        request = GatewaySubmitOrderRequest(
            operation_id=f"sub-{order.order_id}-{uuid.uuid4().hex[:12]}",
            client_order_id=order.order_id,
            token_id=plan.token_id,
            side=plan.venue_side,
            price=str(plan.price),
            size=str(plan.size),
            order_type="GTC",
            tick_size=tick_size,
            neg_risk=neg_risk,
        )
        self._remember_sent(order, None)
        sent_at = datetime.now(timezone.utc)
        outcome = gateway.submit_mutation(request)
        confirmed_at = datetime.now(timezone.utc)
        if outcome.status is GatewayMutationStatus.ACCEPTED and outcome.venue_order_id:
            return self._track_accepted(
                order,
                plan,
                outcome.venue_order_id,
                sent_at=sent_at,
                confirmed_at=confirmed_at,
            )
        if outcome.status is GatewayMutationStatus.DECLINED:
            return self._decline(
                order,
                OrderDeclineReason.VENUE_REJECTED,
                outcome.detail or "gateway_declined",
                telemetry=_DeclineTelemetry(
                    sent_at=sent_at,
                    confirmed_at=confirmed_at,
                    best_bid=plan.best_bid,
                    best_ask=plan.best_ask,
                    quote_as_of=plan.quote_as_of,
                ),
            )
        detail = outcome.detail or outcome.status.value
        raise OrderStateUnknownError(f"Polymarket gateway submit outcome ambiguous ({detail})")

    def _decline(
        self,
        order: Order,
        reason: OrderDeclineReason,
        detail: str,
        *,
        telemetry: Optional[_DeclineTelemetry] = None,
    ) -> OrderSubmission:
        return self._decline_counted(
            order,
            reason,
            detail,
            self._decline_log.record(order.instrument_id, reason),
            telemetry=telemetry,
        )

    @staticmethod
    def _decline_counted(
        order: Order,
        reason: OrderDeclineReason,
        detail: str,
        count: DeclineCount,
        *,
        telemetry: Optional[_DeclineTelemetry] = None,
    ) -> OrderSubmission:
        # Throttled: a decline repeats every bar
        # during an outage; see DeclineLogThrottle for the cadence.
        scrubbed = scrub_telemetry_text(detail) or "declined"
        snap = telemetry or _DeclineTelemetry()
        norm_bid, norm_ask, norm_as_of = _normalize_bbo(
            snap.best_bid, snap.best_ask, snap.quote_as_of
        )
        if count.due:
            logger.warning(
                "Polymarket live order declined before submission",
                extra={
                    "instrument_id": order.instrument_id,
                    "order_id": order.order_id,
                    "reason": reason.value,
                    "detail": scrubbed,
                    "consecutive_declines": count.count,
                },
            )
        return OrderSubmission(
            order_id=order.order_id,
            success=False,
            error_message=scrubbed,
            decline_reason=reason,
            sent_at=snap.sent_at,
            confirmed_at=snap.confirmed_at,
            best_bid=norm_bid,
            best_ask=norm_ask,
            quote_as_of=norm_as_of,
        )

    def _order_plan(self, order: Order) -> _OrderPlan | OrderSubmission:
        """Route, price and size ``order``, or the typed decline. Nothing is sent here."""
        route = self._order_route(order)
        if isinstance(route, OrderSubmission):
            return route
        market_bbo: tuple[Optional[Decimal], Optional[Decimal], Optional[datetime]] = (
            None,
            None,
            None,
        )
        if order.limit_price is None:
            market_priced = self._market_price(order, route)
            if isinstance(market_priced, OrderSubmission):
                return market_priced
            token_id, venue_side, price, market_bbo = market_priced
        else:
            priced = self._limit_price(order, route, order.limit_price)
            if isinstance(priced, OrderSubmission):
                return priced
            token_id, venue_side, price = priced
        if price <= 0 or price >= 1:
            return self._decline(
                order, OrderDeclineReason.PRICE_OUT_OF_DOMAIN, f"price {price} outside (0, 1)"
            )
        tick_size = str(route.spec.tick_size or "0.01")
        neg_risk = bool(route.spec.neg_risk)
        if order.limit_price is None:
            price = self._clamped_market_price(order, price, tick_size, venue_side)
        size = route.size
        if size <= 0:
            return self._decline(
                order,
                OrderDeclineReason.QUANTITY_ROUNDS_TO_ZERO,
                f"quantity {abs(route.signed_quantity)} rounds to zero at venue lot "
                f"{_VENUE_SIZE_LOT}",
            )
        # Tag the venue price with its token before anything irreversible: a
        # spec mismatch must decline here, never raise after post_order.
        try:
            token_price = TokenPrice(self._token_side(route.spec, token_id), price)
        except RuntimeError as exc:
            return self._decline(order, OrderDeclineReason.PRICE_UNAVAILABLE, str(exc))
        # A venue SELL only ever closes the routing token (``_route_token_and_side``),
        # bounded by THAT token's shares. An engine order larger than
        # them is a close-and-reverse, which needs a SELL of the held token plus
        # a BUY of the other one; sending the whole quantity as one SELL is an
        # oversized order the venue cannot honour. Refuse it here.
        # A venue SELL always sells ``sell_side``, the token routing read.
        if venue_side == "SELL" and size > route.sell_shares:
            return self._decline(
                order,
                OrderDeclineReason.EXCEEDS_HELD_TOKEN,
                f"sell {size} of {token_id[:20]!r} exceeds held {route.sell_shares}",
            )
        self._pre_populate(token_id, tick_size, neg_risk)
        min_book: list[object] = []
        refusal = self._pre_send_reads(order, route, token_id, captured_book=min_book)
        if refusal is not None:
            return refusal
        fallback_bbo = market_bbo
        if fallback_bbo[0] is None and fallback_bbo[1] is None and min_book:
            fallback_bbo = _yes_terms_bbo_from_book(min_book[0], token_price.side)
        best_bid, best_ask, quote_as_of = self._resolve_send_bbo(order.instrument_id, fallback_bbo)
        return _OrderPlan(
            token_id,
            venue_side,
            price,
            size,
            token_price,
            best_bid=best_bid,
            best_ask=best_ask,
            quote_as_of=quote_as_of,
        )

    def _resolve_send_bbo(
        self,
        instrument_id: str,
        book_bbo: tuple[Optional[Decimal], Optional[Decimal], Optional[datetime]],
    ) -> tuple[Optional[Decimal], Optional[Decimal], Optional[datetime]]:
        """Two-sided YES-terms BBO at send time from ``current_books`` or existing book read."""
        if self._book_quote_provider is not None:
            try:
                quote = self._book_quote_provider(instrument_id)
            except Exception as exc:
                logger.exception(
                    "polymarket_send_bbo_provider_failed_open",
                    exc_info=False,
                    extra={"instrument_id": instrument_id, "error_type": type(exc).__name__},
                )
                quote = BookQuote.no_quote()
            if isinstance(quote, BookQuote) and quote.state is not BookQuoteState.NO_QUOTE:
                normalized = _normalize_bbo(quote.best_bid, quote.best_ask, quote.as_of)
                if normalized[0] is not None or normalized[1] is not None:
                    return normalized
        normalized_book = _normalize_bbo(*book_bbo)
        if normalized_book[0] is not None or normalized_book[1] is not None:
            return normalized_book
        return None, None, None

    def _order_route(self, order: Order) -> _OrderRoute | OrderSubmission:
        """Which token ``order`` may sell and its venue size, or the typed decline."""
        signed_quantity = order.quantity if order.side == "buy" else -order.quantity
        if signed_quantity == 0:
            return self._decline(order, OrderDeclineReason.ZERO_QUANTITY, "zero quantity")
        # A market the live engine cannot price is not tradeable,
        # but it does not refuse the engine either (owner direction: warn, do not
        # block). The runtime names those instruments; the decline happens HERE,
        # before routing and before the holdings gate, so no order is ever sent —
        # and no venue-fee booking is ever reached — for a market with no captured
        # schedule. The spec stays in ``contract_specs`` on purpose: removing it
        # would also remove the instrument from the startup venue reconcile,
        # hiding any position already held in that market.
        if (
            self._unpriced_instruments is not None
            and order.instrument_id in self._unpriced_instruments()
        ):
            return self._decline(
                order,
                OrderDeclineReason.PRICE_UNAVAILABLE,
                f"no venue fee schedule on record for {order.instrument_id!r}: this "
                "market cannot be priced, so no order is sent",
            )
        # Before routing: without a venue read this adapter cannot know
        # which token a close must sell, and routing it as flat BUYs the
        # opposite token. A typed decline, never a RuntimeError — the routing
        # calls below turn RuntimeError into PRICE_UNAVAILABLE, which
        # ExecutionEngine returns like every typed decline: this one
        # names the real cause.
        # ONE read of the holding and any drift sell cap, used for the gate,
        # the routing and the held-size check: a fill on another thread can
        # demote the instrument (``_record_position``) between two reads.
        sell_side = ContractSide.NO if signed_quantity > 0 else ContractSide.YES
        with self._fill_state_lock:
            holding = self._holdings.get(order.instrument_id)
            wallet_cap = self._wallet_sell_caps.get((order.instrument_id, sell_side))
        if holding is None:
            return self._decline_unreconciled(order)
        try:
            spec = self._spec_for(order.instrument_id)
        except RuntimeError as exc:
            return self._decline(order, OrderDeclineReason.PRICE_UNAVAILABLE, str(exc))
        # Routing depends on ONE token: the one this order would sell,
        # NO for an engine BUY, YES for an engine SELL. It sells that token if
        # its shares route, else buys the other one; the other token's shares
        # never matter, so its dust status is never read. Outside
        # ``_fill_state_lock``: the check may read the venue minimum fresh, and
        # only when that token holds a sub-threshold residual. A fill landing
        # meanwhile is caught by HOLDING_CHANGED_BEFORE_SEND before the post.
        sell_shares = holding.shares_of(sell_side)
        routes = self._token_routes(order.instrument_id, spec, holding, sell_side)
        if routes is None:
            return self._decline(
                order,
                OrderDeclineReason.ORDER_BOOK_UNAVAILABLE,
                f"venue minimum read for {order.instrument_id!r} failed; cannot tell "
                "whether its sub-threshold residual is dust; nothing submitted",
            )
        # Order signing floors size to _VENUE_SIZE_LOT (two decimals for every
        # tick size). Track that size, not the requested one:
        # a full match then reads as FILLED instead of a permanent
        # PARTIALLY_FILLED (206.18 matched vs 206.1855 requested) that crashes
        # the live engine.
        requested_size = abs(signed_quantity).quantize(_VENUE_SIZE_LOT, rounding=ROUND_FLOOR)
        routing_side = sell_side if routes or order.reduce_only else None
        _, venue_side = self._route_token_and_side(signed_quantity, routing_side, spec)
        size = requested_size
        if venue_side == "SELL" and wallet_cap is not None:
            cap_lot = wallet_cap.quantize(_VENUE_SIZE_LOT, rounding=ROUND_FLOOR)
            capped_size = min(requested_size, cap_lot)
            if capped_size <= 0:
                count = self._decline_log.record(
                    order.instrument_id, OrderDeclineReason.EXCEEDS_HELD_TOKEN
                )
                if count.due:
                    logger.warning(
                        "polymarket_sell_order_capped_to_wallet_holdings",
                        extra={
                            "instrument_id": order.instrument_id,
                            "order_id": order.order_id,
                            "token_side": sell_side.value,
                            "requested_qty": str(requested_size),
                            "capped_qty": str(capped_size),
                            "wallet_shares": str(wallet_cap),
                        },
                    )
                return self._decline_counted(
                    order,
                    OrderDeclineReason.EXCEEDS_HELD_TOKEN,
                    f"sell {requested_size} of {sell_side.value} capped to 0; "
                    f"wallet holds {wallet_cap}",
                    count,
                )
            if capped_size < requested_size:
                logger.warning(
                    "polymarket_sell_order_capped_to_wallet_holdings",
                    extra={
                        "instrument_id": order.instrument_id,
                        "order_id": order.order_id,
                        "token_side": sell_side.value,
                        "requested_qty": str(requested_size),
                        "capped_qty": str(capped_size),
                        "wallet_shares": str(wallet_cap),
                    },
                )
                size = capped_size
        # An uncovered reduce-only order is declined before pricing: a resolved
        # market's empty book must not turn the persistent-close signal
        # (EXCEEDS_HELD_TOKEN) into PRICE_UNAVAILABLE. Same bound as the SELL
        # bound in ``_order_plan``; plain orders keep their order of checks.
        if order.reduce_only and size > sell_shares:
            return self._decline(
                order,
                OrderDeclineReason.EXCEEDS_HELD_TOKEN,
                f"reduce-only {size} exceeds held {sell_shares} of {sell_side.value}",
            )
        # A reduce-only order only ever sells the token it closes (a flat-book
        # rule): routed flat it would BUY the other token and open a
        # position. Uncovered, it is declined EXCEEDS_HELD_TOKEN just above,
        # before any pricing read; a close of dust itself stays below the
        # venue minimum.
        return _OrderRoute(
            spec=spec,
            signed_quantity=signed_quantity,
            sell_side=sell_side,
            sell_shares=sell_shares,
            routing_side=routing_side,
            size=size,
            wallet_cap=wallet_cap,
        )

    def _decline_unreconciled(self, order: Order) -> OrderSubmission:
        # Same throttle as the decline line: these repeat every bar until
        # a venue read succeeds (protective_exit_not_submitted is the alert).
        count = self._decline_log.record(
            order.instrument_id, OrderDeclineReason.HOLDINGS_UNRECONCILED
        )
        if count.due:
            logger.error(
                "polymarket_order_declined_holdings_unreconciled",
                extra={
                    "instrument_id": order.instrument_id,
                    "order_id": order.order_id,
                    "side": order.side,
                    "reduce_only": order.reduce_only,
                    "consecutive_declines": count.count,
                },
            )
            ledger = (
                None
                if self._ledger_quantity is None
                else self._ledger_quantity(order.instrument_id)
            )
            if order.reduce_only or (ledger is not None and ledger != 0):
                # A close that cannot be routed: the position is unmanaged
                # (no stop-loss can act on it) until a venue read succeeds.
                logger.error(
                    "polymarket_position_unmanaged_close_declined",
                    extra={
                        "instrument_id": order.instrument_id,
                        "order_id": order.order_id,
                        "ledger_quantity": None if ledger is None else str(ledger),
                        "reduce_only": order.reduce_only,
                        "detail": "position unmanaged: venue holding unreconciled, "
                        "the close cannot be routed",
                        "consecutive_declines": count.count,
                    },
                )
        return self._decline_counted(
            order,
            OrderDeclineReason.HOLDINGS_UNRECONCILED,
            f"venue holding of {order.instrument_id!r} was never reconciled",
            count,
        )

    def _market_price(
        self, order: Order, route: _OrderRoute
    ) -> (
        tuple[
            str,
            str,
            Decimal,
            tuple[Optional[Decimal], Optional[Decimal], Optional[datetime]],
        ]
        | OrderSubmission
    ):
        """(token, venue side, best crossing price, yes-terms BBO) of an unpriced order."""
        token_id, venue_side = self._route_token_and_side(
            route.signed_quantity, route.routing_side, route.spec
        )
        # A read, not a submission: nothing has been sent to the venue yet,
        # so every failure here is a typed decline, never
        # OrderStateUnknownError — that is reserved for the post call.
        priced: list[tuple[Decimal, ...]] = []
        captured_books: list[object] = []

        def read_crossed_prices() -> None:
            book = self._order_book(token_id, clob_lanes.POLYMARKET_CLOB_CALL_BUDGET.total_seconds)
            # Only the side being crossed (asks for a venue BUY, bids for a
            # SELL): a damaged unused side must never refuse the order.
            priced.append(parse_level_prices(book, "asks" if venue_side == "BUY" else "bids"))
            captured_books.append(book)
            # Seed the min-size cache from this same read (saves a second
            # call below). Parsed only when it is not cached yet: then the
            # minimum read below would need it anyway.
            if token_id not in self._min_order_size_by_token:
                self._min_order_size_by_token[token_id] = parse_min_order_size(book)

        try:
            # Covers PolymarketOrderBookUnreadableError and any exception the read
            # worker raised (BoundedCaller re-raises it unchanged): nothing was
            # sent, so it is a decline; a raise here would end the run.
            # Type only, never str(exc): a read error may carry
            # the request URL.
            unreadable = failure_of(
                "polymarket_exchange_adapter.market_order_book_read",
                read_crossed_prices,
                project=no_detail,
                propagate=(PolymarketClobApiError, PolymarketClobCallUnavailableError),
            )
        except PolymarketClobApiError as exc:
            if exc.status_code is not None and 400 <= exc.status_code < 500:
                return self._decline(
                    order,
                    OrderDeclineReason.ORDER_BOOK_READ_REJECTED,
                    f"order book read rejected ({exc.status_code} {exc.error_msg})",
                )
            return self._decline(
                order,
                OrderDeclineReason.ORDER_BOOK_UNAVAILABLE,
                f"order book read for {token_id[:20]!r} failed while pricing a market "
                f"order (status={exc.status_code}, {exc.error_msg}); nothing submitted",
            )
        except PolymarketClobCallUnavailableError:
            return self._decline(
                order,
                OrderDeclineReason.ORDER_BOOK_UNAVAILABLE,
                f"order book read for {token_id[:20]!r} did not answer in time while "
                "pricing a market order; nothing submitted",
            )
        if unreadable is not None:
            return self._decline(
                order,
                OrderDeclineReason.ORDER_BOOK_UNAVAILABLE,
                f"order book read for {token_id[:20]!r} failed or unreadable while "
                f"pricing a market order ({unreadable.error_type}); nothing submitted",
            )
        (prices,) = priced
        # Do not assume the venue's sort order — compute the best price
        # (lowest ask / highest bid) explicitly.
        if not prices:
            side_name = "ask" if venue_side == "BUY" else "bid"
            return self._decline(
                order,
                OrderDeclineReason.PRICE_UNAVAILABLE,
                f"no resting {side_name} liquidity to cross for {token_id[:20]!r}; "
                "nothing submitted",
            )
        bbo: tuple[Optional[Decimal], Optional[Decimal], Optional[datetime]] = (None, None, None)
        if captured_books:
            try:
                token_side = self._token_side(route.spec, token_id)
            except RuntimeError:
                token_side = None
            if token_side is not None:
                bbo = _yes_terms_bbo_from_book(captured_books[0], token_side)
        return token_id, venue_side, min(prices) if venue_side == "BUY" else max(prices), bbo

    def _limit_price(
        self, order: Order, route: _OrderRoute, yes_price: Decimal
    ) -> tuple[str, str, Decimal] | OrderSubmission:
        """(token, venue side, token price) of an order priced in YES terms, or the decline."""
        if yes_price <= 0 or yes_price >= 1:
            return self._decline(
                order, OrderDeclineReason.PRICE_OUT_OF_DOMAIN, f"price {yes_price} outside (0, 1)"
            )
        try:
            return self._route(route.spec, route.signed_quantity, route.routing_side, yes_price)
        except RuntimeError as exc:
            return self._decline(order, OrderDeclineReason.PRICE_UNAVAILABLE, str(exc))

    @staticmethod
    def _clamped_market_price(
        order: Order, price: Decimal, tick_size: str, venue_side: str
    ) -> Decimal:
        clamped = clamp_market_clob_price(price, Decimal(tick_size), venue_side)
        if clamped != price:
            logger.warning(
                "polymarket_market_price_clamped",
                extra={
                    "instrument_id": order.instrument_id,
                    "order_id": order.order_id,
                    "venue_side": venue_side,
                    "book_price": str(price),
                    "clamped_price": str(clamped),
                    "tick_size": tick_size,
                },
            )
        return clamped

    def _pre_send_reads(
        self,
        order: Order,
        route: _OrderRoute,
        token_id: str,
        *,
        captured_book: Optional[list[object]] = None,
    ) -> OrderSubmission | None:
        """The venue minimum and the holding re-check; a decline or ``None``."""
        minimum_size = self._read_minimum_size(order, token_id, captured_book=captured_book)
        if isinstance(minimum_size, OrderSubmission):
            return minimum_size
        if route.size < minimum_size:
            return self._decline(
                order,
                OrderDeclineReason.BELOW_VENUE_MINIMUM,
                f"size {route.size} below venue minimum {minimum_size}",
            )
        # Last in-memory check before anything leaves: the order was
        # routed and sized from the gate snapshot, and a fill on another thread
        # may have moved the holding during the reads above. Only ``sell_side``'s
        # shares decided the route and the SELL bound, so only they
        # are compared: a fill of the other token must not delay a protective
        # exit by a bar. No venue call under the lock.
        with self._fill_state_lock:
            current = self._holdings.get(order.instrument_id)
            current_cap = self._wallet_sell_caps.get((order.instrument_id, route.sell_side))
        if (
            current is None
            or current.shares_of(route.sell_side) != route.sell_shares
            or current_cap != route.wallet_cap
        ):
            return self._decline(
                order,
                OrderDeclineReason.HOLDING_CHANGED_BEFORE_SEND,
                "venue holding changed after routing; nothing submitted",
            )
        return None

    def _read_minimum_size(
        self,
        order: Order,
        token_id: str,
        *,
        captured_book: Optional[list[object]] = None,
    ) -> Decimal | OrderSubmission:
        """The venue minimum order size; still a read before anything is sent: a typed decline."""
        sizes: list[Decimal] = []

        def _read_min() -> None:
            if token_id in self._min_order_size_by_token:
                sizes.append(self._min_order_size_by_token[token_id])
                return
            book = self._order_book(token_id, clob_lanes.POLYMARKET_CLOB_CALL_BUDGET.total_seconds)
            if captured_book is not None:
                captured_book.append(book)
            minimum = parse_min_order_size(book)
            self._min_order_size_by_token[token_id] = minimum
            sizes.append(minimum)

        try:
            # Covers PolymarketOrderBookUnreadableError and any exception the read worker
            # raised: nothing was sent, so it is a decline; a raise here would end the
            # run. Type only, never str(exc).
            unreadable_minimum = failure_of(
                "polymarket_exchange_adapter.minimum_size_read",
                _read_min,
                project=no_detail,
                propagate=(PolymarketClobApiError, PolymarketClobCallUnavailableError),
            )
        except PolymarketClobApiError as exc:
            if exc.status_code is not None and 400 <= exc.status_code < 500:
                return self._decline(
                    order,
                    OrderDeclineReason.ORDER_BOOK_READ_REJECTED,
                    f"order book read rejected ({exc.status_code} {exc.error_msg})",
                )
            return self._decline(
                order,
                OrderDeclineReason.ORDER_BOOK_UNAVAILABLE,
                f"minimum-size read for {token_id[:20]!r} failed "
                f"(status={exc.status_code}, {exc.error_msg}); nothing submitted",
            )
        except PolymarketClobCallUnavailableError:
            return self._decline(
                order,
                OrderDeclineReason.ORDER_BOOK_UNAVAILABLE,
                f"minimum-size read for {token_id[:20]!r} did not answer in time; "
                "nothing submitted",
            )
        if unreadable_minimum is not None:
            return self._decline(
                order,
                OrderDeclineReason.ORDER_BOOK_UNAVAILABLE,
                f"minimum-size read for {token_id[:20]!r} failed or unreadable "
                f"({unreadable_minimum.error_type}); nothing submitted",
            )
        (minimum_size,) = sizes
        return minimum_size

    def _track_accepted(
        self,
        order: Order,
        plan: _OrderPlan,
        raw_order_id: str,
        *,
        sent_at: Optional[datetime] = None,
        confirmed_at: Optional[datetime] = None,
    ) -> OrderSubmission:
        """Track the order the venue named under its raw id, so it stays pollable and
        cancellable."""
        reported_order_id = _reported_venue_id(raw_order_id)
        if reported_order_id != raw_order_id:
            # Never the raw value: it is venue-supplied text.
            logger.error(
                "polymarket_order_response_malformed_order_id",
                extra={
                    "order_id": order.order_id,
                    "instrument_id": order.instrument_id,
                    "reported_order_id": reported_order_id,
                },
            )

        self._orders[order.order_id] = _ClientOrderState(
            venue_order_id=raw_order_id,
            reported_order_id=reported_order_id,
            instrument_id=order.instrument_id,
            token_id=plan.token_id,
            venue_side=plan.venue_side,
            engine_side=order.side,
            price=plan.token_price,
            size=plan.size,
            trades_after=int(time.time()) - POLYMARKET_TRADES_LOOKBACK_SECONDS,
        )
        self._decline_log.clear(order.instrument_id)
        logger.info(
            "Polymarket live order submitted",
            extra={
                "instrument_id": order.instrument_id,
                "order_id": order.order_id,
                "side": plan.venue_side,
                "token": plan.token_id[:20],
                "price": str(plan.price),
                "size": str(plan.size),
                "exchange_order_id": reported_order_id[:20],
            },
        )
        effective_confirmed = confirmed_at or datetime.now(timezone.utc)
        norm_bid, norm_ask, norm_as_of = _normalize_bbo(
            plan.best_bid, plan.best_ask, plan.quote_as_of
        )
        return OrderSubmission(
            order_id=order.order_id,
            success=True,
            exchange_order_id=reported_order_id,
            timestamp=effective_confirmed,
            sent_at=sent_at,
            confirmed_at=effective_confirmed,
            best_bid=norm_bid,
            best_ask=norm_ask,
            quote_as_of=norm_as_of,
        )

    @staticmethod
    def _parse_cancel_response(response: Optional[VenueResponse]) -> CancelOutcome:
        """Parse Polymarket cancel response into a CancelOutcome.

        Polymarket's cancel response contains:
        - canceled: list of order ids successfully canceled
        - not_canceled: dict mapping order id → reason (e.g., "order already matched")
        """
        if not isinstance(response, dict):
            return CancelOutcome.UNKNOWN

        # Check the canceled list
        canceled_list = response.get("canceled", [])
        if isinstance(canceled_list, list) and len(canceled_list) > 0:
            return CancelOutcome.CONFIRMED

        # Check the not_canceled reasons
        not_canceled = response.get("not_canceled", {})
        if isinstance(not_canceled, dict):
            for reason in not_canceled.values():
                reason_str = str(reason).lower() if reason else ""
                if "already matched" in reason_str or "matched" in reason_str:
                    return CancelOutcome.ALREADY_MATCHED
                if "already cancel" in reason_str:
                    return CancelOutcome.ALREADY_CANCELLED

        return CancelOutcome.UNKNOWN

    def cancel_order(self, order_id: str) -> bool:
        """Cancel one tracked order.

        Deliberately does NOT pop ``self._orders[order_id]`` on a confirmed cancel:
        ``LiveAdapter._cancel_and_reconcile`` ALWAYS calls ``get_fills``/``get_order_status`` again
        by this SAME ``order_id`` immediately after cancelling, to catch a fill that landed in the
        cancel race window. Popping would make those reads answer "not found" and raise
        ``UnresolvedOrderStateError`` on the routine timeout-cancel path.
        """
        tracked = self._orders.get(order_id)
        if tracked is None:
            # Nothing this adapter submitted under that id: no cancel was sent,
            # so none can be confirmed. ``LiveAdapter`` only cancels
            # orders it registered after an accepted submit, which this adapter
            # tracks, so this is a broken invariant, not a routine path.
            logger.warning("polymarket_cancel_untracked_order", extra={"order_id": order_id})
            return False

        response: VenueResponse | None
        if self._mutation_gateway is not None:
            cancel_request = GatewayCancelOrderRequest(
                operation_id=f"cxl-{order_id}-{uuid.uuid4().hex[:12]}",
                client_order_id=order_id,
                venue_order_id=tracked.venue_order_id,
            )
            gateway_outcome = self._mutation_gateway.cancel_mutation(cancel_request)
            if gateway_outcome.status is GatewayMutationStatus.DECLINED:
                logger.warning(
                    "polymarket_gateway_cancel_declined",
                    extra={
                        "order_id": order_id,
                        "detail": gateway_outcome.detail,
                    },
                )
                return False
            if gateway_outcome.status is not GatewayMutationStatus.ACCEPTED:
                raise OrderStateUnknownError(
                    "Polymarket gateway cancel outcome not accepted "
                    f"({gateway_outcome.status.value}: {gateway_outcome.detail})"
                )
            if not isinstance(gateway_outcome.raw_response, dict):
                raise OrderStateUnknownError(
                    "Polymarket gateway cancel accepted without structured venue response"
                )
            response = gateway_outcome.raw_response
        else:
            require_unmanaged_direct_mutation("PolymarketExchangeAdapter.cancel_order")
            response = self._venue_call(
                "cancel_order",
                lambda: self._client.cancel_order(tracked.venue_order_id),
                exchange_order_id=tracked.reported_order_id[:20],
            )

        # Parse the cancel response as the primary signal
        outcome = self._parse_cancel_response(response)

        if outcome == CancelOutcome.CONFIRMED:
            # Cancel was confirmed; order is dead
            tracked.cancel_confirmed = True
            return True

        if outcome == CancelOutcome.ALREADY_MATCHED:
            # Order filled before cancel took effect; get the fills
            logger.info(
                "polymarket_cancel_order_already_matched",
                extra={
                    "order_id": order_id,
                    "exchange_order_id": tracked.reported_order_id[:20],
                },
            )
            # Read fills to confirm the match
            fills = self.get_fills(order_id)
            if fills or tracked.last_seen_filled > 0:
                tracked.cancel_confirmed = True
                return True

        if outcome == CancelOutcome.ALREADY_CANCELLED:
            # Order was already cancelled (idempotent)
            logger.info(
                "polymarket_cancel_order_already_cancelled",
                extra={
                    "order_id": order_id,
                    "exchange_order_id": tracked.reported_order_id[:20],
                },
            )
            tracked.cancel_confirmed = True
            return True

        # UNKNOWN outcome; try status as a fallback
        raw = self._get_order_state(tracked)
        status, filled_size = self._order_record(tracked, raw)

        if status in _CANCELLED_STATUSES:
            tracked.cancel_confirmed = True
            return True
        if status in _FILLED_STATUSES or filled_size >= tracked.size:
            tracked.cancel_confirmed = True
            return True

        logger.error(
            "polymarket_cancel_order_unconfirmed",
            extra={
                "order_id": order_id,
                "exchange_order_id": tracked.reported_order_id[:20],
                "outcome": outcome.value,
                "status": status,
                "filled_size": str(filled_size),
            },
        )
        return False

    def cancel_all_resting(self) -> List[str]:
        """Mirrors ``LiveAdapter.cancel_all_resting`` and the deleted legacy
        adapter's ``cancel_all_resting``: a snapshot iteration, broad except so one
        unexpected payload shape does not abandon every later order."""
        unconfirmed: List[str] = []
        for order_id in list(self._orders):
            cancelled = attempt(
                "polymarket_exchange_adapter.cancel_all_resting_order",
                partial(self.cancel_order, order_id),
            )
            failure = cancelled.failure
            if failure is not None:
                # Type and frame only, never the traceback text.
                logger.error(
                    "polymarket_exchange_adapter_cancel_all_resting_failed",
                    extra={"order_id": order_id, "error": failure.error_type},
                )
            confirmed = failure is None and bool(cancelled.value)
            if not confirmed:
                unconfirmed.append(order_id)
        return unconfirmed

    def cancel_venue_order(self, instrument_id: str, exchange_order_id: str) -> bool:
        """Cancel one Polymarket order strictly by its saved ``exchange_order_id`` and read back."""
        del instrument_id
        target_id = exchange_order_id.strip()
        if not target_id:
            raise ValueError("cancel_venue_order requires a non-empty exchange_order_id")
        response: VenueResponse | None
        if self._mutation_gateway is not None:
            gateway = self._mutation_gateway
            cancel_request = GatewayCancelOrderRequest(
                operation_id=f"cxl-stop-{target_id[:24]}-{uuid.uuid4().hex[:12]}",
                client_order_id=target_id,
                venue_order_id=target_id,
            )
            gateway_outcome = gateway.cancel_mutation(cancel_request)
            if gateway_outcome.status is GatewayMutationStatus.DECLINED:
                state = self._venue_call(
                    "get_order",
                    lambda: self._coerce_venue_response(gateway.read_order(target_id).payload),
                    exchange_order_id=target_id[:20],
                )
                if state is None:
                    return False
                status_str, _ = self._parse_order_record(state)
                return status_str in (_FILLED_STATUSES | _CANCELLED_STATUSES)
            if gateway_outcome.status is not GatewayMutationStatus.ACCEPTED:
                raise OrderStateUnknownError(
                    "Polymarket gateway cancel outcome not accepted "
                    f"({gateway_outcome.status.value}: {gateway_outcome.detail})"
                )
            if not isinstance(gateway_outcome.raw_response, dict):
                raise OrderStateUnknownError(
                    "Polymarket gateway cancel accepted without structured venue response"
                )
            response = gateway_outcome.raw_response
            state = self._venue_call(
                "get_order",
                lambda: self._coerce_venue_response(gateway.read_order(target_id).payload),
                exchange_order_id=target_id[:20],
            )
        else:
            require_unmanaged_direct_mutation("PolymarketExchangeAdapter.cancel_venue_order")
            response = self._venue_call(
                "cancel_order",
                lambda: self._client.cancel_order(target_id),
                exchange_order_id=target_id[:20],
            )
            state = self._venue_call(
                "get_order",
                lambda: self._client.get_order(target_id),
                exchange_order_id=target_id[:20],
            )
        outcome = self._parse_cancel_response(response)
        if outcome in (CancelOutcome.CONFIRMED, CancelOutcome.ALREADY_MATCHED):
            return True
        if state is None:
            return False
        status_str, _ = self._parse_order_record(state)
        return status_str in (_FILLED_STATUSES | _CANCELLED_STATUSES)

    def get_order_status(self, order_id: str) -> Optional[OrderStatusUpdate]:
        shown = self._shown_by_holdings.get(order_id)
        if shown is not None:
            return OrderStatusUpdate(order_id, None, OrderStatus.FILLED, shown, None)
        tracked = self._orders.get(order_id)
        if tracked is None:
            return None
        raw = self._get_order_state(tracked)
        status_str, filled = self._order_record(tracked, raw)
        if status_str in _FILLED_STATUSES:
            status = OrderStatus.FILLED if filled >= tracked.size else OrderStatus.PARTIALLY_FILLED
        elif status_str in _CANCELLED_STATUSES:
            status = OrderStatus.CANCELLED
        elif tracked.cancel_confirmed and status_str == _STALE_AFTER_CANCEL_STATUS:
            # Polymarket cancel DELETE confirmation means the unfilled
            # remainder is gone even when GET still says LIVE with a
            # retained size_matched (partial-fill cancel). Surface
            # CANCELLED so LiveAdapter can book any matched size (or
            # definitively unfilled) instead of UnresolvedOrderStateError.
            # Seen live: cancel_confirmed=True and no terminal GET after re-poll. Only a
            # record that parsed (``_order_record``: a known working status and
            # one numeric matched size) gets here; a body with no answer raised.
            # Only ``LIVE``, the observed stale shape: ``DELAYED``
            # (marketable, in matching delay) or ``UNMATCHED`` contradict our
            # cancel and stay non-terminal. Logged so a clear made on this
            # reading can be audited against the venue's own token.
            status = OrderStatus.CANCELLED
            logger.info(
                "polymarket_order_status_derived_after_cancel",
                extra={
                    "order_id": order_id,
                    "venue_status_token": _status_token(status_str),
                    "filled_size": str(filled),
                },
            )
        elif filled > 0:
            status = OrderStatus.PARTIALLY_FILLED
        else:
            status = OrderStatus.OPEN
        avg_price = self._average_fill_price(tracked, filled) if filled > 0 else None
        return OrderStatusUpdate(
            order_id=order_id,
            exchange_order_id=tracked.reported_order_id,
            status=status,
            filled_quantity=filled,
            average_fill_price=None if avg_price is None else avg_price.yes_terms(),
            rest_gone=status_str in _FILLED_STATUSES,
        )

    def get_fills(self, order_id: str) -> List[Fill]:
        """All fills seen so far for this order, each exactly once.

        Polymarket's order-status response exposes only a cumulative
        ``filled_size`` (no per-execution fill id/breakdown — the CLOB order
        endpoint was checked directly; see module docstring). Each new
        increment since the last poll is booked as one new ``Fill`` whose
        quantity is the DELTA (not the running total) and whose ``fill_id``
        embeds the new cumulative total, so it is stable across repeat polls
        at the same total and distinct from every earlier increment.
        ``Fill.quantity`` is the unsigned executed size; the order carries the side.
        UNVERIFIED against a live multi-maker fill.
        """
        if order_id in self._shown_by_holdings:
            return [self._fill_by_holdings(order_id)]
        tracked = self._orders.get(order_id)
        if tracked is None:
            # Not "no fills": this instance never submitted the order (a fresh
            # process after a restart has an empty ``_orders``), so it has no
            # standing to say it did not fill. Same rule as OKX's
            # ``get_fills`` for an untracked id.
            raise OrderStateUnknownError(f"Polymarket order {order_id} is not tracked here")
        raw = self._get_order_state(tracked)
        _, cumulative = self._order_record(tracked, raw)
        if cumulative > tracked.last_seen_filled:
            self._resolve_trades(tracked, cumulative)  # venue calls: never under the lock
        with self._fill_state_lock:
            return self._commit_fills(order_id, tracked, cumulative)

    def _commit_fills(
        self,
        order_id: str,
        tracked: _ClientOrderState,
        cumulative: Decimal,
    ) -> List[Fill]:
        """Book the new matched size (if any) exactly once; under
        ``_fill_state_lock``, so two threads that both read the same new total
        book it once: the second re-checks ``last_seen_filled`` and finds it.

        The fee is the consumed-leg sum from the venue schedule (``_fill_fee``),
        and it is computed BEFORE ``unpriced_legs``/``limit_booked``/
        ``last_seen_filled``/``fills``/``_record_position`` change anything: a
        ``FeeScheduleMissingError`` therefore leaves the order exactly as it was,
        and the next poll prices the fill from the same resolved legs.
        The fee is booked only here, in the ``cumulative > last_seen_filled``
        branch, so a repeat poll of the same total books it once.
        """
        if cumulative > tracked.last_seen_filled:
            delta = cumulative - tracked.last_seen_filled
            plan = self._plan_fill(tracked, delta)
            now_utc = datetime.now(timezone.utc)
            new_fills: List[Fill] = []
            total_fee = Decimal("0")
            if plan.legs:
                schedule: VenueFeeSchedule = self._fee_rates.schedule_for(tracked.instrument_id)
                for leg in plan.legs:
                    leg_fee = schedule.fee(leg.size, leg.price, leg.is_maker)
                    total_fee += leg_fee
                    leg_yes_price = TokenPrice(tracked.price.side, leg.price).yes_terms()
                    new_fills.append(
                        Fill(
                            fill_id=_leg_fill_id(tracked.reported_order_id, leg),
                            order_id=order_id,
                            instrument_id=tracked.instrument_id,
                            timestamp=leg.match_time if leg.match_time is not None else now_utc,
                            quantity=leg.size,
                            price=leg_yes_price,
                            fees=leg_fee,
                            is_maker=leg.is_maker,
                        )
                    )
                if plan.limit_size > 0:
                    logger.error(
                        "polymarket_fill_booked_at_limit_unpriced",
                        extra={
                            "order_id": tracked.reported_order_id[:20],
                            "limit_price": str(tracked.price.price),
                            "unpriced_size": str(plan.limit_size),
                            "delta": str(delta),
                        },
                    )
                    limit_fee = schedule.fee(plan.limit_size, tracked.price.price, is_maker=False)
                    total_fee += limit_fee
                    new_fills.append(
                        Fill(
                            fill_id=f"{tracked.reported_order_id}:limit:{cumulative}",
                            order_id=order_id,
                            instrument_id=tracked.instrument_id,
                            timestamp=now_utc,
                            quantity=plan.limit_size,
                            price=tracked.price.yes_terms(),
                            fees=limit_fee,
                            is_maker=None,
                        )
                    )
            else:
                limit_fee = self._fill_fee(tracked.instrument_id, plan, tracked.price.price)
                total_fee = limit_fee
                logger.error(
                    "polymarket_fill_booked_at_limit_unpriced",
                    extra={
                        "order_id": tracked.reported_order_id[:20],
                        "limit_price": str(tracked.price.price),
                        "unpriced_size": str(plan.limit_size),
                        "delta": str(delta),
                    },
                )
                new_fills.append(
                    Fill(
                        fill_id=f"{tracked.reported_order_id}:limit:{cumulative}",
                        order_id=order_id,
                        instrument_id=tracked.instrument_id,
                        timestamp=now_utc,
                        quantity=plan.limit_size,
                        price=tracked.price.yes_terms(),
                        fees=limit_fee,
                        is_maker=None,
                    )
                )
            token_price = self._fill_token_price(tracked, plan)
            logger.info(
                "polymarket_fill_booked",
                extra={
                    "order_id": order_id,
                    "instrument_id": tracked.instrument_id,
                    "token_side": token_price.side.value,
                    "venue_side": tracked.venue_side,
                    "venue_price": str(token_price.price),
                    "yes_price": str(token_price.yes_terms()),
                    "quantity": str(delta),
                    "fees": str(total_fee),
                    "leg_count": len(new_fills),
                },
            )
            # The plan is applied only now, after the schedule resolved and all
            # fills were constructed: nothing above changes order state.
            prev_filled = tracked.last_seen_filled
            tracked.unpriced_legs = list(plan.unpriced_legs)
            tracked.limit_booked = plan.limit_booked
            tracked.fills.extend(new_fills)
            tracked.last_seen_filled = cumulative
            unrecorded = delta - self._shown_at_start_size(tracked, prev_filled, delta)
            if unrecorded > 0:
                self._record_position(tracked.instrument_id, tracked, unrecorded)
        return list(tracked.fills)

    def _shown_at_start_size(
        self, tracked: _ClientOrderState, prev_filled: Decimal, delta: Decimal
    ) -> Decimal:
        """How much of ``delta`` the holdings read at the start already contain for a recovered
        order: only on the first fill increment, and only when ``position_before`` is known and
        the start holding moved from it in this order's direction."""
        if prev_filled > 0:
            return Decimal("0")
        holding = self._holdings.get(tracked.instrument_id)
        if (
            tracked.record is None
            or tracked.record.position_before is None
            or holding is None
            or tracked.record.client_order_id in self._sent_here
        ):
            return Decimal("0")
        sign = Decimal("1") if tracked.engine_side == "buy" else Decimal("-1")
        moved = (holding.yes_shares - holding.no_shares - tracked.record.position_before) * sign
        if moved <= 0:
            return Decimal("0")
        return min(delta, moved)

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        """The positions read's own ``sizeThreshold``: a smaller holding is invisible."""
        return POSITIONS_SIZE_THRESHOLD_SEED

    def position_quantum(self, instrument_id: str) -> Decimal:
        """The positions read is 4 dp, fills are 6 dp."""
        return VENUE_POSITION_QUANTUM

    def order_step(self, instrument_id: str) -> Decimal:
        """One CLOB order lot step."""
        return _VENUE_SIZE_LOT

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        """Orders are posted as ``OrderType.GTC``."""
        return ProposalTimeInForce.GTC

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        """Sizing only, never routing: the YES token's cached minimum,
        so it reads no holding. Which token an order routes to depends on its
        direction and on the dust predicate, neither known here. That YES and NO
        share one minimum is UNVERIFIED (``_fresh_dust_minimum`` takes the
        smaller of the two). If NO's were larger, a NO sell between them is
        passed here and then declined BELOW_VENUE_MINIMUM by ``submit_order``,
        which re-checks the routed token's own minimum before anything is sent;
        if smaller, a NO sell between them is held back here as unplaceable."""
        spec = self._spec_for(instrument_id)
        return self._min_order_size(str(spec.yes_token_id))

    def get_positions(self) -> Dict[str, VenuePosition]:
        """The venue's own YES-terms positions — READ-ONLY.

        Never writes routing state: the data API lags a fill (unmeasured), so a
        position read right after this process booked a NO buy can still
        report flat, and copying that into ``_holdings`` would route the next
        close to BUY YES. Only ``reconcile_holdings`` and the fill path write it.

        Its only caller is ``LiveAdapter``'s per-order position baseline (via
        ``ExecutionEngine.get_positions``), which runs on the order path, so it
        uses the short mid-run timeout.
        """
        return {
            instrument_id: position
            for instrument_id, (_, _, position) in self._read_venue_positions(
                self._contract_specs(), POSITIONS_READ_TIMEOUT_MIDRUN_SECONDS
            ).items()
        }

    def read_account_snapshot(self) -> AccountSnapshot:
        """The funder account's own equity and gross exposure in pUSD, read now. Gross is the summed
        ``currentValue`` of every position the funder holds (a NO position is a held token, so it
        counts at its own value); equity is the collateral balance plus that value. Two venue reads
        (CLOB balance, data-API positions).

        Raises:
            PolymarketPositionsUnavailableError: the positions could not be read.
            KeyError, InvalidOperation: a missing or unparseable field, never read as zero.
        """
        if self._mutation_gateway is not None:
            balance = self._mutation_gateway.read_balance_allowance(
                asset_type=POLYMARKET_COLLATERAL_ASSET,
                token_id=None,
            ).payload
            if not isinstance(balance, dict):
                raise RuntimeError("Polymarket gateway balance response must be a JSON object")
        else:
            balance = self._client.get_balance_allowance(POLYMARKET_COLLATERAL_ASSET)
        collateral = Decimal(str(balance["balance"])) / VENUE_COLLATERAL_UNITS_PER_PUSD
        records = polymarket_positions.fetch_open_positions(
            POSITIONS_SIZE_THRESHOLD_VERIFY,
            timeout_seconds=POSITIONS_READ_TIMEOUT_MIDRUN_SECONDS,
            reads=self._positions_reads,
        )
        gross = sum((abs(Decimal(str(record["currentValue"]))) for record in records), Decimal("0"))
        return AccountSnapshot(equity=collateral + gross, gross_exposure=gross)

    def _record_position(
        self,
        instrument_id: str,
        tracked: _ClientOrderState,
        filled_size: Decimal,
    ) -> None:
        """The fill path's update of routing state — the only writer while
        running besides ``reconcile_holdings``. Stores the filled token's raw
        shares: no threshold, no venue call. Whether a residual is
        dust, and whether both tokens are now routable, is decided by
        ``submit_order`` per order. The order was routed, so the instrument was
        reconciled when it was submitted. Under ``_fill_state_lock``: two fills
        (two threads) must not lose one."""
        with self._fill_state_lock:
            self._activity_at[instrument_id] = time.monotonic()
            token_side = tracked.price.side
            holding = self._holdings.get(instrument_id)
            if holding is None:
                # Already demoted to UNRECONCILED by an oversold fill (below): a
                # later fill cannot make the state trustworthy again.
                logger.error(
                    "polymarket_fill_on_unreconciled_instrument",
                    extra={
                        "instrument_id": instrument_id,
                        "token_side": token_side.value,
                        "venue_side": tracked.venue_side,
                        "filled_size": str(filled_size),
                        "detail": "position unmanaged: routing state unreconciled",
                    },
                )
                return
            held = holding.shares_of(token_side)
            shares = held + filled_size if tracked.venue_side == "BUY" else held - filled_size
            if shares < 0:
                # Each SELL is bounded by the held shares at submit, so the venue
                # sold shares this process never booked (two resting sells of the
                # same shares). The holding is unknown: fail closed, UNRECONCILED.
                logger.error(
                    "polymarket_fill_sold_more_than_held",
                    extra={
                        "instrument_id": instrument_id,
                        "token_side": token_side.value,
                        "held_shares": str(held),
                        "filled_size": str(filled_size),
                        "detail": "position unmanaged: venue sold unbooked shares",
                    },
                )
                del self._holdings[instrument_id]
                for side in ContractSide:
                    self._wallet_sell_caps.pop((instrument_id, side), None)
                return
            updated = holding.with_shares(token_side, shares)
            self._holdings[instrument_id] = updated
            cap_key = (instrument_id, token_side)
            existing_cap = self._wallet_sell_caps.get(cap_key)
            if existing_cap is not None:
                if tracked.venue_side == "BUY":
                    new_cap = existing_cap + filled_size
                    if new_cap >= shares:
                        del self._wallet_sell_caps[cap_key]
                    else:
                        self._wallet_sell_caps[cap_key] = new_cap
                else:
                    self._wallet_sell_caps[cap_key] = max(Decimal("0"), existing_cap - filled_size)
            if updated.yes_shares == 0 or updated.no_shares == 0:
                self._both_held_fills.pop(instrument_id, None)
                return
            # Legal and routable, but the ledger (YES - NO)
            # hides capital tied up in both tokens: say so, rate-limited like
            # the decline log (first and every DECLINE_LOG_EVERY-th fill).
            count = self._both_held_fills.get(instrument_id, 0) + 1
            self._both_held_fills[instrument_id] = count
            if count % DECLINE_LOG_EVERY == 1 or DECLINE_LOG_EVERY == 1:
                logger.warning(
                    "polymarket_both_tokens_held",
                    extra={
                        "instrument_id": instrument_id,
                        "yes_shares": str(updated.yes_shares),
                        "no_shares": str(updated.no_shares),
                        "fills_while_both_held": count,
                    },
                )


def _place_answer(response: object) -> PlaceAnswer:
    """What the post's body proves (the client returns a body only for HTTP 200 and hides the
    status): an order named by ``orderID`` (or ``id``) is accepted. Polymarket sends no body that
    proves nothing was placed, so any other body, ``success: false`` included, carries no
    refusal and is held."""
    if isinstance(response, dict):  # venue JSON boundary
        named = response.get("orderID") or response.get("id")
        if (
            isinstance(named, (str, int))
            and not isinstance(named, bool)
            and named != 0
            and str(named).strip()
        ):
            return PlaceAnswer(str(named), None, None, "the post named the order")
    return PlaceAnswer(None, None, None, f"the post named no order ({type(response).__name__})")


@dataclass(frozen=True)
class _NoPlacementLookup:
    """``settle_place``'s listing for Polymarket CLOB: there is none. No client id reaches the
    venue and the order-hash lookup is not built (``brokers-venues.md``, "Polymarket
    unknown-result orders"), so an order the post did not name is always held. ``post_cause``
    (type and frame of the post's failure, never the live exception) is chained for the halt
    text."""

    answer: PlaceAnswer
    post_cause: Optional[CapturedCauseError]

    def find_placed(
        self, order: Order, *, sent_at: datetime, deadline: float
    ) -> Sequence[ListedPlacement]:
        raise OrderStateUnknownError(
            f"Polymarket order submission for {order.order_id} ambiguous ({self.answer.cause}); "
            "no lookup can find it, may be live at the venue"
        ) from self.post_cause

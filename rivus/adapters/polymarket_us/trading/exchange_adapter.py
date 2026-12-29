"""Polymarket US ``ExchangeAdapter`` over ``PolymarketUsRestClient``.

Shape follows ``RobinhoodExchangeAdapter`` (no client order id either): keyed by the engine order
id, no ``ClientOrderIdLookup``. An order whose record is left by a previous process cannot be asked
about, so it is held and the engine sends no entry.

Built only by :meth:`PolymarketUsExchangeAdapter.for_owner`: the owner's trading authorization
(with its notional caps) is read before any credential, the permit is minted from it, and the
same authorization gates every new-risk order (``order_admission``). Endpoint semantics come from
the venue docs; nothing ran against a real account.

* Tick and quantity step come from the venue's market record, read once per market. A size is
  floored to the step and a limit price rounded to the tick without worsening it; a price outside
  0.01 to 0.99 declines.
* A MARKET order is sent as an IOC limit, so nothing rests: a reduce-only one (every stop) at the
  worst price its side allows, any other at the best opposite price of the venue's public YES book
  (``crossing_limit_price``). An empty opposite side declines. The engine sends again what a thin
  book left.

* One door: the constructor requires exactly a ``PolymarketUsLiveOrderPermit`` (no subclass, no
  mock) and every create carries it.
* Every create first reads ONE open-orders snapshot for its slug (cost: one extra GET per
  submit, on the client's GET lane with its bounded 429 backoff). If that read fails nothing is
  sent: the order is declined ``ORDER_BOOK_UNAVAILABLE`` and nothing is latched.
* Never retried: a parsed 400/401 is a ``VENUE_REJECTED`` decline; an ack is tracked; an ambiguous
  POST does ONE more open-orders read and adopts exactly one fingerprint match whose id was NOT in
  the snapshot and is not already tracked by this adapter (any engine order, terminal or not),
  with insert/create time no earlier than the POST start minus a 30 s skew. Zero matches,
  several, or a failed/unparseable read raise ``OrderStateUnknownError`` and latch the market:
  later submissions for it raise ``PolymarketUsSlugUnreconciledError`` without a request until
  ``reconcile_at_startup`` clears it. Zero matches is never a decline: the open list cannot show
  a filled or IOC order. RESIDUAL RISK: an identical order placed by another actor (web UI,
  another process) between the snapshot and the POST, while our POST did not land, is adopted,
  but an order adopted this way is never cancelled.
* Fills come only from ``GET /v1/order/{id}`` terminal state: one aggregate ``Fill`` with
  ``fill_id="<venue id>:<cumQuantity>"``, signed by side, priced at ``avgPx``, fees = the venue's
  commission. Missing ``avgPx``/commission, a negative commission, a decreasing ``cumQuantity`` or
  an unreadable order raise. Status and cancel confirmation never depend on the commission.
* Long-only: BUY opens with ``BUY_LONG``; SELL closes with ``SELL_LONG`` only within the YES
  holding seeded at startup plus this adapter's own fills. LIMIT with GTC or IOC only.
  Startup refuses a NO holding or one in a market the engine does not trade.
* The account snapshot for the equity ceiling is a bound, never looser than the account: equity is
  the smaller of cash and buying power, gross exposure the venue's ``assetNotional``.
* Caller contract: one caller at a time; there is no lock around the in-memory maps. The live
  engine meets it: every call comes from ``on_event`` / ``on_clock``, which hold the engine's state
  lock, or from startup before the stream runs. ``LiveAdapter.reconcile`` reads outside that lock
  only through ``get_order_by_client_id``, which this adapter does not offer.

Wiring preconditions, all unverified without a real account:

(a) The sign of a maker rebate in ``commissionNotionalTotalCollected``: a negative value raises
    ``PolymarketUsFeesUnknownError`` from ``get_fills``, never booked or clamped.
(b) What ``assetNotional`` counts (face or market value) and that ``cost`` is the cost basis of the
    net position.
(c) Tracked orders and market latches are in-memory only; a restart forgets them. An order a
    previous process left resting is neither adopted nor cancelled: startup reserves the full
    size of every resting SELL against the holding, so those contracts are never sold twice and
    a sell can never run past the holding into a NO position.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING
from uuid import uuid4

import requests

from rivus.adapters.local.brokers.trading_authorization import TradingAuthorizationStore
from rivus.adapters.local.brokers.trading_authorization_gate import TradingAuthorizationGate
from rivus.adapters.polymarket.instrument_prefix import US_PREFIX
from rivus.adapters.polymarket_us.descriptor import POLYMARKET_US, POLYMARKET_US_VENUE_ID
from rivus.adapters.polymarket_us.errors import PolymarketUsRateLimitError
from rivus.adapters.polymarket_us.orders.errors import PolymarketUsOrderRejectedError
from rivus.adapters.polymarket_us.orders.order import PolymarketUsOrder
from rivus.adapters.polymarket_us.orders.request import PolymarketUsOrderRequest
from rivus.adapters.polymarket_us.orders.types import (
    PolymarketUsOrderIntent,
    PolymarketUsOrderSide,
    PolymarketUsOrderState,
)
from rivus.adapters.polymarket_us.trading.constant import (
    VENUE_US_AMBIGUOUS_MATCH_SKEW,
    VENUE_US_MAX_PRICE,
    VENUE_US_MIN_PRICE,
    VENUE_US_ORDER_TYPE_LIMIT,
)
from rivus.adapters.polymarket_us.trading.errors import (
    PolymarketUsAmbiguousPostError,
    PolymarketUsLiveOrdersDisabledError,
    PolymarketUsPaginationError,
)
from rivus.adapters.polymarket_us.trading.live_order_permit import PolymarketUsLiveOrderPermit
from rivus.adapters.polymarket_us.trading.read_client import PolymarketUsPosition
from rivus.adapters.polymarket_us.trading.rest_client import PolymarketUsRestClient
from rivus.adapters.polymarket_us.trading.types import (
    PolymarketUsKeys,
    PolymarketUsMarketRules,
    PolymarketUsTimeInForce,
)
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.contracts.venue.ticker import venue_ticker
from rivus.core.infra.process.deployed_env import require_deployed_env_for
from rivus.core.market_data.exception_label import exception_label
from rivus.core.prediction_markets.market_cross import crossing_limit_price
from rivus.core.trading.engine.account.types import AccountSnapshot
from rivus.core.trading.engine.execution.live_adapter import LiveAdapterPolicy
from rivus.core.trading.engine.orders.admission import OrderAdmissionRequest
from rivus.core.trading.engine.venue.reconciliation import (
    dust_of_listed,
    instruments_to_reconcile,
    positions_to_follow,
    reconcile_flat_instruments,
    reconcile_perp_positions,
)
from rivus.core.trading.exchange import Fill, Order, OrderStatus, limit_price_on_tick
from rivus.core.trading.live.execution_engine import (
    OrderStateUnknownError,
    OrderStatusUpdate,
    OrderSubmission,
    VenuePosition,
)

if TYPE_CHECKING:
    from rivus.core.trading.engine.trading_engine import TradingEngine


from dataclasses import dataclass, replace

from rivus.core.contracts.signal import SignalOrderType


class PolymarketUsFeesUnknownError(RuntimeError):
    """The fill cannot be booked: a missing commission is never zero, a negative one never
    clamped."""

    def __init__(self, venue_order_id: str, reason: str) -> None:
        super().__init__(
            f"Polymarket US order {venue_order_id}: {reason}; fees unknown, refusing to book "
            f"the fill"
        )
        self.venue_order_id = venue_order_id
        self.reason = reason


class PolymarketUsUnexpectedHoldingError(RuntimeError):
    """Startup HALT: the account holds NO contracts, or a market this engine does not trade."""

    def __init__(self, holdings: list[str]) -> None:
        super().__init__(
            f"Polymarket US account holds what this long-only engine cannot manage: {holdings}"
        )
        self.holdings = holdings


class PolymarketUsAccountUnusableError(RuntimeError):
    """The venue answered without a figure the engine needs; none is estimated."""


class PolymarketUsSlugUnreconciledError(OrderStateUnknownError):
    """Nothing was sent: an earlier order on this market may be live and is unresolved.

    An ``OrderStateUnknownError`` so ``ExecutionEngine`` never retries it and ``LiveAdapter``
    holds instead of re-deriving a fresh order on top of the unknown one.
    """

    def __init__(self, slug: str) -> None:
        super().__init__(
            f"Polymarket US market {slug!r} is unreconciled after an ambiguous submission; "
            "no order is sent until reconcile_at_startup clears it"
        )
        self.slug = slug


@dataclass(frozen=True)
class PolymarketUsSubmitBaseline:
    """The ``resting_before`` venue order ids on the market and the ``post_start`` instant,
    taken before the POST so an ambiguous outcome can be matched against what is new."""

    post_start: datetime
    resting_before: frozenset[str]


@dataclass(frozen=True)
class PolymarketUsTrackedOrder:
    venue_order_id: str
    instrument_id: str
    slug: str
    side: PolymarketUsOrderSide
    quantity: Decimal


logger = logging.getLogger(__name__)

POLYMARKET_US_LIVE_ADAPTER_POLICY = LiveAdapterPolicy(
    # Nothing rests between bars: an unfilled limit is cancelled and reconciled at the timeout.
    cancel_unfilled_limit_at_timeout=True,
    populate_requested_trade_fields=True,
)

# REPLACED is absent on purpose: this adapter never replaces, so seeing it raises.
_ORDER_STATUS = {
    PolymarketUsOrderState.NEW: OrderStatus.OPEN,
    PolymarketUsOrderState.PARTIALLY_FILLED: OrderStatus.PARTIALLY_FILLED,
    PolymarketUsOrderState.FILLED: OrderStatus.FILLED,
    PolymarketUsOrderState.CANCELED: OrderStatus.CANCELLED,
    PolymarketUsOrderState.REJECTED: OrderStatus.REJECTED,
    PolymarketUsOrderState.EXPIRED: OrderStatus.EXPIRED,
    PolymarketUsOrderState.PENDING_NEW: OrderStatus.PENDING,
    PolymarketUsOrderState.PENDING_REPLACE: OrderStatus.PENDING,
    PolymarketUsOrderState.PENDING_CANCEL: OrderStatus.OPEN,
    PolymarketUsOrderState.PENDING_RISK: OrderStatus.PENDING,
}
assert set(_ORDER_STATUS) | {PolymarketUsOrderState.REPLACED} == set(PolymarketUsOrderState)
_TERMINAL = frozenset(
    {
        PolymarketUsOrderState.FILLED,
        PolymarketUsOrderState.CANCELED,
        PolymarketUsOrderState.EXPIRED,
        PolymarketUsOrderState.REJECTED,
    }
)
_TIME_IN_FORCE = {
    "GTC": PolymarketUsTimeInForce.GOOD_TILL_CANCEL,
    "IOC": PolymarketUsTimeInForce.IMMEDIATE_OR_CANCEL,
}
# What a client READ can raise for a venue/transport/parse failure. Anything else is an adapter
# bug and propagates unmasked.
_READ_ERRORS = (
    requests.RequestException,
    PolymarketUsRateLimitError,
    PolymarketUsPaginationError,
    ValueError,
    TypeError,
    KeyError,
    InvalidOperation,
)
_SIDES = {
    "buy": (PolymarketUsOrderSide.BUY, PolymarketUsOrderIntent.BUY_LONG),
    "sell": (PolymarketUsOrderSide.SELL, PolymarketUsOrderIntent.SELL_LONG),
}


def _plain(quantity: Decimal) -> str:
    """Fixed-point text with no trailing zeros, so ``10``, ``10.0`` and ``1E+1`` agree."""
    return format(quantity.normalize(), "f")


def _matches(listed: PolymarketUsOrder, request: PolymarketUsOrderRequest, floor: datetime) -> bool:
    return (
        listed.market_slug == request.market_slug
        and listed.intent.value == request.intent.value
        and listed.type == VENUE_US_ORDER_TYPE_LIMIT
        and listed.price == request.price
        and listed.quantity == request.quantity
        and listed.tif.value == request.tif.value
        and listed.insert_time >= floor
        and listed.create_time >= floor
    )


class PolymarketUsExchangeAdapter:
    """Submit, read and cancel Polymarket US orders behind the shared live stack."""

    execution_venue = POLYMARKET_US

    def __init__(
        self,
        *,
        client: PolymarketUsRestClient,
        permit: PolymarketUsLiveOrderPermit,
        now: Callable[[], datetime],
        instrument_ids: list[str],
        authorization_store: TradingAuthorizationStore,
    ) -> None:
        if type(permit) is not PolymarketUsLiveOrderPermit:
            raise PolymarketUsLiveOrdersDisabledError(
                "PolymarketUsExchangeAdapter requires a PolymarketUsLiveOrderPermit"
            )
        self._client = client
        self._permit = permit
        self._now = now
        self._instrument_ids = list(instrument_ids)
        self._gate = TradingAuthorizationGate(
            user_id=permit.issued_to, venue=POLYMARKET_US_VENUE_ID, store=authorization_store
        )
        # Full size of every SELL a previous process left resting, by market (startup read).
        self._resting_sells: defaultdict[str, Decimal] = defaultdict(Decimal)
        # Process-lifetime, never pruned: LiveAdapter re-reads fills right after a cancel.
        # One caller at a time (see the module docstring); there is no lock.
        self._orders: dict[str, PolymarketUsTrackedOrder] = {}
        # Engine order ids found only by what was sent: the order can be the owner's.
        self._matched: set[str] = set()
        self._last_cum: dict[str, Decimal] = {}
        self._settled: set[str] = set()
        self._holdings: defaultdict[str, Decimal] = defaultdict(Decimal)
        self._unreconciled: set[str] = set()
        # A market keeps the tick it was listed with, so one read per market is enough.
        self._rules: dict[str, PolymarketUsMarketRules] = {}

    @classmethod
    def for_owner(
        cls,
        *,
        user_id: str,
        instrument_ids: list[str],
        declared_account_id: str,
        keys_for_user: Callable[[str], PolymarketUsKeys],
        authorization_store: TradingAuthorizationStore,
    ) -> PolymarketUsExchangeAdapter:
        """The adapter for ``user_id``'s own connected Polymarket US key.

        The authorization is read BEFORE the keys: an owner who never enabled live trading (and
        so set no caps) cannot boot an engine, at launch, takeover or restart alike. The account
        a launch declared is the connected key id; a different key refuses.
        """
        authorization = authorization_store.require(user_id, POLYMARKET_US_VENUE_ID)
        permit = PolymarketUsLiveOrderPermit.from_authorization(authorization)
        keys = keys_for_user(user_id)
        if keys.key_id != declared_account_id:
            raise PolymarketUsAccountUnusableError(
                f"Polymarket US key {declared_account_id!r} was declared at launch but the "
                "connected key differs; refusing to trade a different account"
            )
        client = PolymarketUsRestClient(
            requests.Session(), lambda: time.time_ns() // 1_000_000, keys.key_id, keys.secret
        )
        return cls(
            client=client,
            permit=permit,
            now=lambda: datetime.now(timezone.utc),
            instrument_ids=instrument_ids,
            authorization_store=authorization_store,
        )

    @property
    def order_admission(self) -> TradingAuthorizationGate:
        """The owner's authorization and caps, read immediately before every new-risk order."""
        return self._gate

    # ------------------------------------------------------------------ ExchangeAdapter

    def submit_order(self, order: Order) -> OrderSubmission:
        require_deployed_env_for("PolymarketUsExchangeAdapter.submit_order")
        if not order.instrument_id.startswith(US_PREFIX):
            return self._declined(order, OrderDeclineReason.ORDER_KIND_UNSUPPORTED, "not US")
        slug = venue_ticker(order.instrument_id)
        if slug in self._unreconciled:
            raise PolymarketUsSlugUnreconciledError(slug)
        try:
            rules = self._market_rules(slug)
        except _READ_ERRORS as exc:  # nothing was sent: a definite not-sent decline
            return self._declined(
                order,
                OrderDeclineReason.ORDER_BOOK_UNAVAILABLE,
                f"market tick and size read failed ({exception_label(exc)})",
            )
        if order.order_type is SignalOrderType.MARKET:
            priced = self._marketable_limit(order, slug, rules)
            if isinstance(priced, OrderSubmission):
                return priced
            order = priced
        request = self._local_request(order, slug, rules)
        if isinstance(request, OrderSubmission):
            return request
        side = _SIDES[order.side][0]
        try:
            resting_before = {listed.id for listed in self._client.get_open_orders(slugs=(slug,))}
        except _READ_ERRORS as exc:  # nothing was sent: a definite not-sent decline
            return self._declined(
                order,
                OrderDeclineReason.ORDER_BOOK_UNAVAILABLE,
                f"pre-send open-orders read failed ({exception_label(exc)})",
            )
        post_start = self._now()
        try:
            ack = self._client.create_order(request, permit=self._permit)
        except PolymarketUsOrderRejectedError as exc:
            # No document says a market's tick cannot change; the next order re-reads it.
            self._rules.pop(slug, None)
            return OrderSubmission(
                order_id=order.order_id,
                success=False,
                decline_reason=OrderDeclineReason.VENUE_REJECTED,
                error_message=exc.message,
            )
        except PolymarketUsAmbiguousPostError as exc:
            return self._settle_ambiguous(
                order,
                request,
                side,
                PolymarketUsSubmitBaseline(post_start, frozenset(resting_before)),
                exc,
            )
        if any(t.venue_order_id == ack.order_id for t in self._orders.values()):
            # The venue answered with an id another engine order already maps to: booking both
            # would count one venue order's fills twice. Latch and stop rather than guess.
            self._unreconciled.add(request.market_slug)
            raise self._unknown(
                request.market_slug, f"ack returned venue order id {ack.order_id} already tracked"
            )
        self._track(order, ack.order_id, request, side)
        return OrderSubmission(
            order_id=order.order_id, success=True, exchange_order_id=ack.order_id
        )

    def cancel_order(self, order_id: str) -> bool:
        """Single-shot cancel, then a read: ``True`` only once the order is terminal.

        An ambiguous cancel raises ``OrderStateUnknownError`` (never swallowed, never retried).
        """
        tracked = self._orders.get(order_id)
        if tracked is None:
            logger.warning("polymarket_us_cancel_untracked_order", extra={"order_id": order_id})
            return False
        if order_id in self._matched:
            logger.warning("polymarket_us_cancel_not_proven_ours", extra={"order_id": order_id})
            return False
        rejection: PolymarketUsOrderRejectedError | None = None
        try:
            self._client.cancel_order(tracked.venue_order_id, tracked.slug)
        except PolymarketUsAmbiguousPostError as exc:
            raise OrderStateUnknownError(
                f"Polymarket US cancel of {tracked.venue_order_id} outcome unknown: {exc.reason}"
            ) from exc
        except PolymarketUsOrderRejectedError as exc:
            rejection = exc
        if rejection is not None:
            logger.error(
                "polymarket_us_cancel_rejected",
                extra={
                    "order_id": order_id,
                    "venue_order_id": tracked.venue_order_id,
                    "status": rejection.status,
                },
            )
        return self._read(order_id, tracked).state in _TERMINAL

    def get_order_status(self, order_id: str) -> OrderStatusUpdate | None:
        tracked = self._orders.get(order_id)
        if tracked is None:
            return None
        venue = self._read(order_id, tracked)
        return OrderStatusUpdate(
            order_id=order_id,
            exchange_order_id=tracked.venue_order_id,
            status=_ORDER_STATUS[venue.state],
            filled_quantity=venue.cum_quantity,
            average_fill_price=venue.avg_px,
        )

    def cancel_venue_order(self, instrument_id: str, exchange_order_id: str) -> bool:
        """Cancel one Polymarket US order by its saved ``exchange_order_id`` and read back."""
        target_id = exchange_order_id.strip()
        if not target_id:
            raise ValueError("cancel_venue_order requires a non-empty exchange_order_id")
        market_slug = venue_ticker(instrument_id)
        try:
            self._client.cancel_order(target_id, market_slug)
        except PolymarketUsOrderRejectedError as exc:
            if exc.status in (401, 403):
                raise
            logger.warning(
                "polymarket_us_cancel_venue_order_rejected",
                extra={"exchange_order_id": target_id, "status": exc.status},
            )
        venue = self._client.get_order(target_id)
        return venue.state in _TERMINAL

    def get_positions(self) -> dict[str, VenuePosition]:
        """Every non-zero holding in YES contracts, negative for NO. No prices: this is the
        per-order baseline read; ``reconcile_at_startup`` prices what it seeds."""
        return {
            instrument_id: VenuePosition(instrument_id, position.net_position, None, None)
            for instrument_id, position in self._holdings_at_venue().items()
        }

    def get_fills(self, order_id: str) -> list[Fill]:
        """One aggregate fill once the order is terminal with ``cumQuantity > 0``, else ``[]``."""
        tracked = self._orders.get(order_id)
        if tracked is None:
            raise OrderStateUnknownError(
                f"Polymarket US order {order_id} is not tracked by this adapter instance"
            )
        venue = self._read(order_id, tracked)
        if venue.state not in _TERMINAL:
            return []
        if venue.side is not tracked.side:
            raise OrderStateUnknownError(
                f"Polymarket US order {tracked.venue_order_id} reports side {venue.side.value}, "
                f"submitted {tracked.side.value}"
            )
        cum = venue.cum_quantity
        if cum == 0:
            self._settle(order_id, tracked, Decimal("0"))
            return []
        if venue.state is PolymarketUsOrderState.REJECTED:
            raise OrderStateUnknownError(
                f"Polymarket US order {tracked.venue_order_id} is REJECTED with cumQuantity {cum}"
            )
        if venue.avg_px is None:
            raise OrderStateUnknownError(
                f"Polymarket US order {tracked.venue_order_id} filled {cum} with no avgPx"
            )
        fees = venue.commission_notional_total_collected
        if fees is None:
            raise PolymarketUsFeesUnknownError(
                tracked.venue_order_id, "filled but reported no commission"
            )
        if fees < 0:
            raise PolymarketUsFeesUnknownError(
                tracked.venue_order_id,
                f"commission {fees}: negative commission/rebate encoding unverified; "
                "do not wire until verified",
            )
        signed = cum if tracked.side is PolymarketUsOrderSide.BUY else -cum
        self._settle(order_id, tracked, signed)
        return [
            Fill(
                fill_id=f"{tracked.venue_order_id}:{_plain(cum)}",
                order_id=order_id,
                instrument_id=tracked.instrument_id,
                timestamp=self._now(),
                quantity=cum,
                price=venue.avg_px,
                fees=fees,
            )
        ]

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        """UNVERIFIED against a real account: assumes every non-zero position is listed."""
        return Decimal("0")

    def position_quantum(self, instrument_id: str) -> Decimal:
        """Positions and fills are both decimal contracts: no documented gap, compare strictly."""
        return Decimal("0")

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        """The order's own time-in-force is sent (``LiveAdapter`` stamps it from here); only GTC and
        IOC are expressible."""
        return ProposalTimeInForce.GTC

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        """The market's ``minimumTradeQty``: sizes are floored to a multiple of it."""
        return self._market_rules(venue_ticker(instrument_id)).quantity_step

    def read_account_snapshot(self) -> AccountSnapshot:
        """One balances read. ``assetNotional`` may be face or market value (unverified), so
        securities never count towards equity and all of it counts as exposure."""
        balances = self._client.get_balances()
        notional = balances[0].asset_notional if len(balances) == 1 else None
        if notional is None:
            raise PolymarketUsAccountUnusableError(
                "Polymarket US balances need exactly one USD entry carrying assetNotional"
            )
        return AccountSnapshot(
            equity=min(balances[0].current_balance, balances[0].buying_power),
            gross_exposure=notional,
        )

    # ------------------------------------------------------------------ startup

    def reconcile_at_startup(self, engine: TradingEngine) -> None:
        """SEED-ONLY: never places or cancels. Clears latches the venue shows are settled.

        A NO holding, or a holding outside the engine's instruments and its book, raises before
        anything changes. So does a BUY resting on an engine market from outside this process: its
        fill would add exposure no cap check saw. Each YES holding is seeded at its cost basis,
        marked at the best bid; an engine instrument the account does not hold is brought to flat.
        Every resting SELL this process does not track is reserved at its full size (the holding
        was read first, so a fill between the two reads can only over-reserve). A latched market is
        cleared only when it has no open order, no holding and no tracked order this process has
        not yet seen terminal.
        """
        instrument_ids = instruments_to_reconcile(engine, self._instrument_ids)
        held = self._holdings_at_venue()
        unexpected = sorted(
            instrument_id
            for instrument_id, position in held.items()
            if position.net_position < 0 or instrument_id not in instrument_ids
        )
        if unexpected:
            raise PolymarketUsUnexpectedHoldingError(unexpected)
        resting = self._client.get_open_orders()
        ours = {tracked.venue_order_id for tracked in self._orders.values()}
        engine_slugs = {venue_ticker(instrument_id) for instrument_id in instrument_ids}
        stray_buys = sorted(
            listed.id
            for listed in resting
            if listed.side is PolymarketUsOrderSide.BUY
            and listed.id not in ours
            and listed.market_slug in engine_slugs
        )
        if stray_buys:
            # Its fill would add exposure no cap check saw; the owner cancels it, then restarts.
            raise PolymarketUsAccountUnusableError(
                f"Polymarket US BUY orders {stray_buys} rest on this engine's markets from "
                "outside this process; refusing to start until they are cancelled"
            )
        seeds = {
            instrument_id: self._priced(instrument_id, position)
            for instrument_id, position in held.items()
        }
        busy = {listed.market_slug for listed in resting}
        self._resting_sells.clear()
        for listed in resting:
            if listed.side is PolymarketUsOrderSide.SELL and listed.id not in ours:
                self._resting_sells[listed.market_slug] += listed.quantity
        seeds = positions_to_follow(engine, seeds, self._instrument_ids)
        dust = dust_of_listed(self._instrument_ids, self.unplaceable_below)
        reconcile_perp_positions(engine, seeds, dust=dust)
        reconcile_flat_instruments(engine, instrument_ids, seeds.keys(), dust=dust)
        for position in held.values():
            self._holdings[position.slug] = position.net_position
        busy |= {slug for slug, quantity in self._holdings.items() if quantity != 0}
        busy |= {
            tracked.slug
            for order_id, tracked in self._orders.items()
            if order_id not in self._settled
        }
        cleared = sorted(self._unreconciled - busy)
        self._unreconciled &= busy
        logger.info(
            "polymarket_us_startup_reconciliation_complete",
            extra={"cleared": cleared, "still_unreconciled": sorted(self._unreconciled)},
        )

    # ------------------------------------------------------------------ internals

    def _holdings_at_venue(self) -> dict[str, PolymarketUsPosition]:
        return {
            f"{US_PREFIX}{position.slug}": position
            for position in self._client.get_positions()
            if position.net_position != 0
        }

    def _priced(self, instrument_id: str, position: PolymarketUsPosition) -> VenuePosition:
        bid = self._client.get_book(position.slug).best_bid
        if position.cost is None or bid is None:
            raise PolymarketUsAccountUnusableError(
                f"Polymarket US holding {instrument_id} has no cost basis or no bid to mark it at"
            )
        return VenuePosition(
            instrument_id, position.net_position, position.cost / position.net_position, bid
        )

    def _market_rules(self, slug: str) -> PolymarketUsMarketRules:
        if slug not in self._rules:
            self._rules[slug] = self._client.get_market_rules(slug)
        return self._rules[slug]

    def _local_request(
        self, order: Order, slug: str, rules: PolymarketUsMarketRules
    ) -> PolymarketUsOrderRequest | OrderSubmission:
        """The venue request for ``order``, or its decline."""
        if order.order_type is not SignalOrderType.LIMIT:
            return self._declined(
                order, OrderDeclineReason.ORDER_KIND_UNSUPPORTED, "MARKET/LIMIT only"
            )
        if order.limit_price is None:
            return self._declined(order, OrderDeclineReason.LOCAL_VALIDATION_FAILED, "no price")
        if order.time_in_force not in _TIME_IN_FORCE:
            return self._declined(order, OrderDeclineReason.ORDER_KIND_UNSUPPORTED, "GTC/IOC only")
        if order.side not in _SIDES:
            return self._declined(order, OrderDeclineReason.LOCAL_VALIDATION_FAILED, "bad side")
        if order.quantity <= 0:
            return self._declined(order, OrderDeclineReason.ZERO_QUANTITY, "non-positive")
        side, intent = _SIDES[order.side]
        if side is PolymarketUsOrderSide.BUY and order.reduce_only:
            return self._declined(
                order, OrderDeclineReason.REDUCE_ONLY_VIOLATION, "long-only: a buy cannot reduce"
            )
        if side is PolymarketUsOrderSide.SELL and order.quantity > self._sellable(slug):
            return self._declined(
                order, OrderDeclineReason.EXCEEDS_HELD_TOKEN, "long-only: sell exceeds holding"
            )
        quantity = (order.quantity // rules.quantity_step) * rules.quantity_step
        if quantity == 0:
            return self._declined(
                order, OrderDeclineReason.BELOW_VENUE_MINIMUM, "below the market's minimum size"
            )
        try:
            return PolymarketUsOrderRequest(
                market_slug=slug,
                intent=intent,
                tif=_TIME_IN_FORCE[order.time_in_force],
                price=limit_price_on_tick(order.limit_price, rules.tick, order.side),
                quantity=quantity,
                rules=rules,
                idempotency_key=order.client_order_id or uuid4().hex,
            )
        except ValueError as exc:
            return self._declined(order, OrderDeclineReason.LOCAL_VALIDATION_FAILED, str(exc))

    def _marketable_limit(
        self, order: Order, slug: str, rules: PolymarketUsMarketRules
    ) -> Order | OrderSubmission:
        """A MARKET order as an IOC limit (see ``crossing_limit_price`` for the price), so nothing
        rests and a remainder is sent again while the position remains."""
        try:
            book = self._client.get_book(slug)
        except _READ_ERRORS as exc:  # nothing was sent: a definite not-sent decline
            return self._declined(
                order,
                OrderDeclineReason.ORDER_BOOK_UNAVAILABLE,
                f"book read failed ({exception_label(exc)})",
            )
        price = crossing_limit_price(
            order.side, book.best_bid, book.best_offer, rules.tick, reduce_only=order.reduce_only
        )
        if price is None:
            return self._declined(
                order, OrderDeclineReason.PRICE_UNAVAILABLE, "no opposite price to cross"
            )
        if order.reduce_only:  # one tick from 0 or 1 can be outside the venue's own limits
            price = min(max(price, VENUE_US_MIN_PRICE), VENUE_US_MAX_PRICE)
        else:
            # The admission gate valued this order at the bar mark; the price sent can be worse.
            decline = self._gate.admit(
                OrderAdmissionRequest(
                    instrument_id=order.instrument_id,
                    signed_quantity=order.quantity if order.side == "buy" else -order.quantity,
                    limit_price=price,
                    mark_price=price,
                    reduce_only=False,
                    venue_position=self._holdings[slug],
                )
            )
            if decline is not None:
                return self._declined(order, decline, f"the crossing price {price} is past a cap")
        return replace(
            order, order_type=SignalOrderType.LIMIT, limit_price=price, time_in_force="IOC"
        )

    def _sellable(self, slug: str) -> Decimal:
        """The seeded holding plus this adapter's own fills, less SELL orders still in flight and
        the SELLs a previous process left resting."""
        reserved = sum(
            (
                tracked.quantity
                for order_id, tracked in self._orders.items()
                if tracked.slug == slug
                and tracked.side is PolymarketUsOrderSide.SELL
                and order_id not in self._settled
            ),
            Decimal("0"),
        )
        return self._holdings[slug] - reserved - self._resting_sells[slug]

    def _settle_ambiguous(
        self,
        order: Order,
        request: PolymarketUsOrderRequest,
        side: PolymarketUsOrderSide,
        baseline: PolymarketUsSubmitBaseline,
        cause: PolymarketUsAmbiguousPostError,
    ) -> OrderSubmission:
        slug = request.market_slug
        logger.error(
            "polymarket_us_submit_outcome_unknown",
            extra={"order_id": order.order_id, "market_slug": slug, "cause": cause.reason},
        )
        # Latched before the read and lifted only by a clean adoption, so any exception below
        # (an adapter bug included) leaves the market latched.
        self._unreconciled.add(slug)
        try:
            listed = self._client.get_open_orders(slugs=(slug,))
        except _READ_ERRORS as exc:  # indeterministic venue read: a failure leaves it unknown
            raise self._unknown(slug, f"open-orders read failed ({exception_label(exc)})") from exc
        not_ours = baseline.resting_before | {
            tracked.venue_order_id for tracked in self._orders.values()
        }
        floor = baseline.post_start - VENUE_US_AMBIGUOUS_MATCH_SKEW
        matches = [
            listed_order
            for listed_order in listed
            if listed_order.id not in not_ours and _matches(listed_order, request, floor)
        ]
        if len(matches) != 1:
            raise self._unknown(slug, f"{len(matches)} open orders match the submission")
        adopted = matches[0].id
        self._unreconciled.discard(slug)
        self._matched.add(order.order_id)
        self._track(order, adopted, request, side)
        logger.warning(
            "polymarket_us_ambiguous_submit_adopted",
            extra={"order_id": order.order_id, "venue_order_id": adopted, "market_slug": slug},
        )
        return OrderSubmission(
            order_id=order.order_id,
            success=True,
            exchange_order_id=adopted,
            number_from_listing=True,
        )

    @staticmethod
    def _unknown(slug: str, detail: str) -> OrderStateUnknownError:
        logger.error(
            "polymarket_us_market_unreconciled", extra={"market_slug": slug, "detail": detail}
        )
        return OrderStateUnknownError(
            f"Polymarket US submission on {slug!r} has an unknown outcome ({detail}); "
            "never retried, market latched unreconciled"
        )

    def _read(self, order_id: str, tracked: PolymarketUsTrackedOrder) -> PolymarketUsOrder:
        try:
            venue = self._client.get_order(tracked.venue_order_id)
        except _READ_ERRORS as exc:  # indeterministic venue read: unreadable is never "no change"
            raise OrderStateUnknownError(
                f"Polymarket US order {tracked.venue_order_id} unreadable ({exception_label(exc)})"
            ) from exc
        if venue.id != tracked.venue_order_id or venue.market_slug != tracked.slug:
            raise OrderStateUnknownError(
                f"Polymarket US read of {tracked.venue_order_id} answered a different order"
            )
        if venue.state is PolymarketUsOrderState.REPLACED:
            raise OrderStateUnknownError(
                f"Polymarket US order {tracked.venue_order_id} was REPLACED outside this adapter"
            )
        previous = self._last_cum.get(order_id)
        if previous is not None and venue.cum_quantity < previous:
            raise OrderStateUnknownError(
                f"Polymarket US order {tracked.venue_order_id} cumQuantity fell from {previous} "
                f"to {venue.cum_quantity}"
            )
        self._last_cum[order_id] = venue.cum_quantity
        return venue

    def _settle(self, order_id: str, tracked: PolymarketUsTrackedOrder, signed: Decimal) -> None:
        if order_id not in self._settled:
            self._settled.add(order_id)
            self._holdings[tracked.slug] += signed

    def _track(
        self,
        order: Order,
        venue_order_id: str,
        request: PolymarketUsOrderRequest,
        side: PolymarketUsOrderSide,
    ) -> None:
        self._orders[order.order_id] = PolymarketUsTrackedOrder(
            venue_order_id=venue_order_id,
            instrument_id=order.instrument_id,
            slug=request.market_slug,
            side=side,
            quantity=request.quantity,
        )

    @staticmethod
    def _declined(order: Order, reason: OrderDeclineReason, detail: str) -> OrderSubmission:
        logger.warning(
            "polymarket_us_order_declined",
            extra={
                "order_id": order.order_id,
                "instrument_id": order.instrument_id,
                "decline_reason": reason.value,
                "detail": detail,
            },
        )
        return OrderSubmission(
            order_id=order.order_id, success=False, decline_reason=reason, error_message=detail
        )

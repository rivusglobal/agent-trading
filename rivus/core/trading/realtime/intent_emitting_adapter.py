"""``IntentEmittingAdapter``: routes would-be fills to the trade-intent outbox.

Wraps an ``ExecutionAdapter``. For ``execution_owner=user_agent`` +
``signal_delivery=mcp_pull`` instruments a would-be fill goes to :class:`TradeIntentStore`
and returns ``filled=False``; their position changes only through ingested broker events.
Other instruments pass through.

Correlation is by ``PendingOrder.order_id`` (unique, stable across retries). Register
:meth:`observe_order_queued` as ``on_order_queued`` (accepted orders only), which caches the
``Signal`` for ``created_at``/``expires_at``.

Supersession: fills are suppressed, so a strategy re-emits every bar with a new order_id. One
outstanding intent per instrument is tracked by signature ``(direction, quantity,
limit_price)`` (MARKET: no price). Same signature: suppressed. Different: the old one is
CANCELLED (``superseded_intent_ids``) and a new one emitted. Its liveness is re-checked in
the store each time.

Exits are never simulated for target instruments: stop and arm-exit fills return unfilled, (a
simulated fill would flatten a real position and free the strategy to re-enter on top of it), warn
once (``exit_fill_not_routed_to_outbox``) and emit no intent, so a target position has NO protective
exit until one exists broker-side.

``cancel_order``: non-target or never-observed ids are forwarded. For a target instrument it
confirms immediately WITHOUT touching the store: intents end only by their own expiry, broker
fill/cancel or supersession, deliberately decoupled from local ``ttl_bars``.

The ``order_id -> instrument_id`` map is popped once, by ``cancel_order`` or by a non-target
fill (:meth:`_release_instrument_mapping`); a separate timeline from
:meth:`_clear_order_cache`.
"""

from __future__ import annotations

import logging
import uuid
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Callable, Mapping, Optional

from rivus.core.contracts.execution_mode import ExecutionMode
from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Position
from rivus.core.contracts.signal import Signal, SignalOrderType
from rivus.core.contracts.trade_intent import IntentStatus, TradeIntent
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.research.analysis.constant import FLAT_QUANTITY_EPSILON
from rivus.core.trading.engine.execution.adapter import (
    ExecutionAdapter,
    FillResult,
    apply_split_to_adapter,
    bar_volume_scope_for,
    bind_price_scale_factor_resolver_for,
    execution_venue_for,
    fills_market_orders_at_open,
    read_broker_positions_for,
    release_bar_volume_for,
    resolve_split_ratio_for,
    supports_broker_position_reads_for,
)
from rivus.core.trading.engine.fill.allowance import PriceScaleFactorResolver
from rivus.core.trading.engine.orders.limit_request import LimitFillRequest
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.orders.types import MarketFillRequest, SettledOrder
from rivus.core.trading.execution.venue_resolver import VenueResolver
from rivus.core.trading.realtime.constant import (
    EXECUTION_OWNER_USER_AGENT,
    SIGNAL_DELIVERY_MCP_PULL,
)
from rivus.core.trading.realtime.trade_intent_outbox import (
    OutboxIntentRecord,
    TradeIntentConflictError,
    TradeIntentOutbox,
)

if TYPE_CHECKING:
    from rivus.core.trading.engine.trading_engine import TradingEngine
    from rivus.core.trading.live.execution_engine import VenuePosition

logger = logging.getLogger(__name__)

# Suppressed fill: no trade happened this bar, and (per fill_proportion's
# documented contract) an unfilled result carries fill_proportion=0.
_SUPPRESSED_FILL = FillResult(filled=False, fill_proportion=Decimal("0"))

# Store statuses that count as an intent still being "outstanding" (live) —
# anything else (FILLED/CANCELLED/EXPIRED, or a missing record) means the
# tracked outstanding intent is stale and must be cleared before deciding
# whether a re-queued order re-affirms or supersedes it. DELIVERED no longer
# exists: delivery is a pure read, not a status.
_OUTSTANDING_STATUSES = frozenset({IntentStatus.PENDING})

# Economic-signature order-kind tags. A MARKET order's
# reference price is the moving bar close (not part of its identity), so its
# signature omits price; a LIMIT order's fixed price IS part of identity.
_ORDER_KIND_LIMIT = "limit"
_ORDER_KIND_MARKET = "market"

# Exit kinds for the once-per-instrument unrouted-exit warning.
_EXIT_KIND_STOP = "stop"
_EXIT_KIND_MARKET_ON_CLOSE = "market_on_close"

# Economic signature of an order: identical signatures = pure re-affirmation
# (suppress), different = genuine target change (supersede). Signed quantity
# encodes direction, so it alone captures (direction, quantity).
_Signature = tuple


def requests_trade_intent_routing(params: Mapping[str, object]) -> bool:
    """True when an engine booted with ``params`` builds trade-intent routing.

    Exactly the explicit pair, with no case-folding or venue inference.
    """
    return (
        str(params.get("execution_owner", "")).strip() == EXECUTION_OWNER_USER_AGENT
        and str(params.get("signal_delivery", "")).strip() == SIGNAL_DELIVERY_MCP_PULL
    )


@dataclass(frozen=True)
class _OutstandingIntent:
    """The live (non-terminal) intent currently tracked for one target
    instrument, plus the economic signature it was emitted for."""

    intent_id: str
    signature: _Signature


def _order_signature(pending: PendingOrder) -> _Signature:
    """Economic signature of a queued order."""
    if pending.order_type == SignalOrderType.LIMIT:
        return (_ORDER_KIND_LIMIT, pending.quantity, pending.limit_price)
    return (_ORDER_KIND_MARKET, pending.quantity)


def _signature_from_record(record: OutboxIntentRecord) -> _Signature:
    """Reconstruct an economic signature from a durable intent record
    (restart-discovery path — see :meth:`IntentEmittingAdapter._current_outstanding`).

    Every stored intent is delivered with ``SignalOrderType.LIMIT``
    (the venue has no true market order — see ``_emit_intent``), so a
    record's durable economic identity is always its ``(quantity,
    limit_price)`` pair; there is no way to recover whether the originating
    signal was itself a market order once delivered. Treating every
    discovered record as LIMIT-kind is the conservative, safe choice: an
    ambiguous match can only cause an unnecessary re-emission (loud), never a
    silent incorrect re-affirmation.
    """
    return (
        _ORDER_KIND_LIMIT,
        record.quantity,
        record.limit_price,
    )


@dataclass(frozen=True)
class IntentEmissionConfig:
    """Identity fields stamped onto every emitted TradeIntent.

    ``mode`` keys the outbox alongside ``strategy_id`` — the same
    strategy running paper and live simultaneously must never share an
    outbox. ``engine_id`` remains for ``TradeIntent.engine_id`` provenance
    and for correlating this specific engine process's in-memory
    ``_outstanding_by_instrument`` cache; it is no longer part of the store
    key.
    """

    user_id: str
    strategy_id: str
    mode: ExecutionMode
    engine_id: str


@dataclass(frozen=True)
class TradeIntentRouting:
    """Bundles everything ``UnifiedRealtimeEngine`` needs to wrap its
    execution adapter with an :class:`IntentEmittingAdapter`. Grouped into one
    object so the engine constructor gains a single optional parameter
    instead of four."""

    store: TradeIntentOutbox
    resolver: VenueResolver
    config: IntentEmissionConfig
    target_instrument_ids: frozenset[str]
    target_instrument_prefix: Optional[str] = None


class IntentEmittingAdapter:
    """Suppresses simulated fills and emits TradeIntents for target instruments."""

    fills_after_bar = True

    def __init__(
        self,
        wrapped: ExecutionAdapter,
        *,
        routing: TradeIntentRouting,
    ) -> None:
        self._wrapped = wrapped
        self._store = routing.store
        self._resolver = routing.resolver
        self._config = routing.config
        self._targets = routing.target_instrument_ids
        self._target_prefix = routing.target_instrument_prefix
        # order_id -> the Signal that produced that pending order. Populated by
        # observe_order_queued (accept path only) and consumed on first emit.
        self._signal_by_order_id: dict[str, Signal] = {}
        # order_id -> economic signature of that order,
        # computed at observe time from the PendingOrder and consumed on emit.
        self._signature_by_order_id: dict[str, _Signature] = {}
        # order_ids already resolved (emitted OR suppressed as a re-affirmation)
        # — the per-order retry guard. order_id is globally unique and stable
        # across retries, so no compound key is needed.
        self._emitted_order_ids: set[str] = set()
        # instrument_id -> the single outstanding (live) intent for it, keyed by
        # economic signature. Drives re-affirmation-vs-supersession decisions.
        self._outstanding_by_instrument: dict[str, _OutstandingIntent] = {}
        # order_id -> instrument_id for every observed MARKET/LIMIT order
        # (target or not). ExecutionAdapter.cancel_order(order_id) carries no
        # instrument_id, so this is the only way cancel_order can route a
        # call correctly — see the module docstring's "cancel_order" section.
        # Deliberately NOT cleared by ``_clear_order_cache``/``_emit_intent``:
        # a target instrument's local order outlives its emitted intent (see
        # that section), so this entry must survive until the local order
        # itself resolves — see :meth:`_release_instrument_mapping`.
        self._instrument_by_order_id: dict[str, str] = {}
        # (instrument_id, exit kind) pairs already warned about an unrouted exit.
        self._warned_unrouted_exits: set[tuple[str, str]] = set()

    @property
    def store(self) -> TradeIntentOutbox:
        return self._store

    @property
    def config(self) -> IntentEmissionConfig:
        return self._config

    def observe_order_queued(self, pending: PendingOrder) -> None:
        """Wire as the engine's ``on_order_queued`` callback.

        Records ``order_id -> instrument_id`` for every MARKET/LIMIT order
        (target or not — see :meth:`cancel_order`), then caches the
        originating ``Signal`` under the engine-assigned ``order_id`` for
        TARGET instruments only (nothing else is ever emitted). STOP orders
        are excluded from both: they are never emitted as intents (see module
        docstring), so caching them would leak — they are never popped.

        Fails loudly on an ``order_id`` collision (already present in the
        cache) rather than silently overwriting: a fresh ``PendingOrder``
        always carries a newly generated ``order_id`` (see
        ``TradingEngine._process_signal_with_reason``), so seeing one already
        cached here can only mean a genuine UUID collision or the engine
        double-firing this hook for one order — either way, silently
        overwriting would corrupt the FIRST order's correlation without any
        signal something went wrong.
        """
        if pending.order_type not in (SignalOrderType.MARKET, SignalOrderType.LIMIT):
            return
        self._instrument_by_order_id[pending.order_id] = pending.instrument_id
        if not self.is_target(pending.instrument_id):
            return
        if pending.order_id in self._signal_by_order_id:
            raise RuntimeError(
                f"IntentEmittingAdapter: order_id collision on {pending.order_id!r} "
                f"(instrument_id={pending.instrument_id!r}) — a Signal is already "
                "cached for this order_id; refusing to silently overwrite it"
            )
        self._signal_by_order_id[pending.order_id] = pending.signal
        self._signature_by_order_id[pending.order_id] = _order_signature(pending)

    def is_target(self, instrument_id: str) -> bool:
        if instrument_id in self._targets:
            return True
        if self._target_prefix is not None:
            return instrument_id.startswith(self._target_prefix)
        return False

    def _clear_order_cache(self, order_id: str) -> None:
        """Drop an order's cached signal + signature once its INTENT is
        resolved (emitted or suppressed as a re-affirmation).

        Deliberately does NOT touch ``_instrument_by_order_id`` — that dict
        tracks the order's LOCAL (``PendingOrderQueue``) lifecycle, which is
        intentionally decoupled from the intent's lifecycle (see the module
        docstring's "cancel_order" section): a target instrument's local
        order is never actually filled here (``_emit_intent`` always returns
        a suppressed ``FillResult``), so it keeps being retried bar over bar
        until the engine's TTL-expiry or replace-path cancel evicts it —
        long after this method runs. See :meth:`_release_instrument_mapping`
        for that dict's own, separately-timed cleanup.
        """
        self._signal_by_order_id.pop(order_id, None)
        self._signature_by_order_id.pop(order_id, None)

    def _release_instrument_mapping(self, order_id: str) -> Optional[str]:
        """Pop and return ``order_id``'s ``_instrument_by_order_id`` entry,
        if any — the single explicit path that touches that dict.

        * :meth:`cancel_order` — the local order was TTL-evicted or
          replace-path-cancelled (the only way a TARGET instrument's local
          order is ever removed, since its fill is always suppressed).
        * :meth:`try_fill_market_order` / :meth:`try_fill_limit_order`, for a
          NON-target instrument whose fill actually resolved at the wrapped
          adapter — the queue drops a filled order silently, without ever
          calling ``cancel_order``, so that is this dict's only other
          resolution point. A non-target order that does NOT fill this bar
          (kept for retry) must NOT be cleared here — the same ``order_id``
          is retried next bar.
        """
        return self._instrument_by_order_id.pop(order_id, None)

    def _current_outstanding(self, instrument_id: str) -> Optional[_OutstandingIntent]:
        """Return the instrument's outstanding intent, discovering it from the
        store when this process has no local record of one.

        If there is no (or no longer valid) local reference, this then scans
        the store's outstanding intents for the instrument (restart discovery): the
        outbox is keyed by ``(strategy_id, mode)``, not by engine run, so a
        freshly started process (after a crash/restart, with a new
        ``engine_id``) must be able to discover — and later supersede — an
        outstanding intent a PRIOR engine run left resting. Without this, a
        restarted process would treat every instrument as having no
        outstanding intent, orphaning the prior run's real order forever.
        """
        outstanding = self._outstanding_by_instrument.get(instrument_id)
        if outstanding is not None:
            record = self._store.get(
                self._config.user_id,
                self._config.strategy_id,
                self._config.mode,
                outstanding.intent_id,
            )
            if record is not None and record.status in _OUTSTANDING_STATUSES:
                return outstanding
            self._outstanding_by_instrument.pop(instrument_id, None)

        for record in self._store.list_pending(
            self._config.user_id, self._config.strategy_id, self._config.mode
        ):
            if record.instrument_id != instrument_id:
                continue
            discovered = _OutstandingIntent(
                intent_id=record.intent_id, signature=_signature_from_record(record)
            )
            self._outstanding_by_instrument[instrument_id] = discovered
            return discovered
        return None

    def _emit_intent(
        self,
        order_id: str,
        instrument_id: str,
        quantity: Decimal,
        limit_price: Decimal,
    ) -> FillResult:
        if order_id in self._emitted_order_ids:
            # Same order resolved on an earlier bar (emitted, or suppressed as a
            # re-affirmation) and retried. Suppress again without re-deciding.
            return _SUPPRESSED_FILL

        signal = self._signal_by_order_id.get(order_id)
        if signal is None:
            raise RuntimeError(
                f"IntentEmittingAdapter: no observed Signal for order_id={order_id!r} "
                f"(instrument_id={instrument_id!r}) — observe_order_queued must be wired "
                "to the engine's on_order_queued hook before any fill attempt"
            )
        signature = self._signature_by_order_id[order_id]

        # Re-emission supersession: compare this order's
        # economic signature to the instrument's currently-outstanding intent.
        outstanding = self._current_outstanding(instrument_id)
        if outstanding is not None and signature == outstanding.signature:
            # Pure re-affirmation of the same target — the outstanding intent
            # already represents it. Suppress with no new intent and no store
            # write. Mark resolved so retries short-circuit; the outstanding
            # tracking is unchanged.
            self._emitted_order_ids.add(order_id)
            self._clear_order_cache(order_id)
            logger.info(
                "trade_intent_reaffirmed_suppressed",
                extra={
                    "user_id": self._config.user_id,
                    "engine_id": self._config.engine_id,
                    "outstanding_intent_id": outstanding.intent_id,
                    "order_id": order_id,
                    "instrument_id": instrument_id,
                },
            )
            return _SUPPRESSED_FILL

        if outstanding is not None:
            # Genuine target change (direction/size/price moved): supersede the
            # outstanding intent so the outbox's record of "what this strategy
            # wants" changes, and it is surfaced back to the executor. A
            # concurrent MCP-side transition to terminal between the liveness
            # re-check and this call (indeterministic cross-process I/O) is
            # benign — the intent already reached a terminal state on its own,
            # so we log and proceed to emit the new one.
            try:
                self._store.supersede_intent(
                    self._config.user_id,
                    self._config.strategy_id,
                    self._config.mode,
                    outstanding.intent_id,
                )
            except TradeIntentConflictError as exc:
                logger.warning(
                    "trade_intent_supersede_conflict",
                    extra={
                        "outstanding_intent_id": outstanding.intent_id,
                        "instrument_id": instrument_id,
                        "error": str(exc),
                    },
                )
            self._outstanding_by_instrument.pop(instrument_id, None)

        execution = self._resolver.resolve(instrument_id, quantity)
        # created_at is the SIGNAL's origination time, not the (possibly
        # later, next-bar) fill-attempt timestamp: the intent represents the
        # decision made when the signal fired, and expires_at is derived from
        # that same timestamp + horizon_seconds — anchoring both to the fill
        # attempt's bar time instead would let a short horizon relative to the
        # bar-to-bar gap produce an intent that is already "expired" the
        # moment it is created.
        created_at = signal.timestamp
        expires_at = created_at + timedelta(seconds=signal.horizon_seconds)
        intent = TradeIntent(
            intent_id=str(uuid.uuid4()),
            strategy_id=self._config.strategy_id,
            engine_id=self._config.engine_id,
            instrument_id=instrument_id,
            quantity=quantity,
            limit_price=limit_price,
            created_at=created_at,
            expires_at=expires_at,
            execution=execution,
            # The venue has no true market order. Both source MARKET and
            # LIMIT decisions are delivered as broker-side limit orders.
            order_type=SignalOrderType.LIMIT,
        )
        self._store.create_intent(self._config.user_id, self._config.mode, intent)
        self._emitted_order_ids.add(order_id)
        # Any new intent (entry, resize, or exit) may open a new position whose
        # exits are just as unrouted: re-arm the warning for this instrument.
        self._warned_unrouted_exits.difference_update(
            {(instrument_id, _EXIT_KIND_STOP), (instrument_id, _EXIT_KIND_MARKET_ON_CLOSE)}
        )
        # This intent is now the instrument's single outstanding one; later
        # orders re-affirm or supersede it by signature.
        self._outstanding_by_instrument[instrument_id] = _OutstandingIntent(
            intent_id=intent.intent_id, signature=signature
        )
        # Safe to drop now: further fill attempts for this order are guarded by
        # _emitted_order_ids, not by presence in the signal cache.
        self._clear_order_cache(order_id)
        logger.info(
            "trade_intent_emitted",
            extra={
                "user_id": self._config.user_id,
                "engine_id": self._config.engine_id,
                "intent_id": intent.intent_id,
                "order_id": order_id,
                "instrument_id": instrument_id,
                "quantity": str(quantity),
                "limit_price": str(limit_price),
                "expires_at": expires_at.isoformat(),
            },
        )
        return _SUPPRESSED_FILL

    def _remains_queued(self, result: FillResult, reduce_only: bool) -> bool:
        """True when ``PendingOrderQueue`` keeps a simulated closing remainder resting under the
        same ``order_id``, so ``_instrument_by_order_id`` must remain populated until the order
        completes or is cancelled."""
        return (
            result.partial
            and reduce_only
            and self._wrapped.is_simulated
            and abs(result.remaining_quantity) >= FLAT_QUANTITY_EPSILON
        )

    def try_fill_market_order(
        self,
        request: MarketFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        instrument_id = request.instrument_id
        order_id = request.order_id
        quantity = request.quantity
        if not self.is_target(instrument_id):
            result = self._wrapped.try_fill_market_order(request, bar, timestamp)
            if result.filled and not self._remains_queued(result, request.reduce_only):
                # The order just left PendingOrderQueue for good (filled, not
                # retried) without ever calling cancel_order — the only other
                # point that resolves this dict. See
                # _release_instrument_mapping's docstring.
                self._release_instrument_mapping(order_id)
            return result
        # No signal-supplied limit for a market order: use the current bar's
        # close as a marketable reference price for the outbound GTC limit
        # order the executor will place (the venue CLOB has no true market
        # order type — see rivus/entry/cli/prediction_markets/place_order.py).
        limit_price = Decimal(str(bar.close))
        return self._emit_intent(order_id, instrument_id, quantity, limit_price)

    def try_fill_limit_order(
        self,
        request: LimitFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        instrument_id = request.instrument_id
        order_id = request.order_id
        quantity = request.quantity
        limit_price = request.limit_price
        if not self.is_target(instrument_id):
            result = self._wrapped.try_fill_limit_order(request, bar, timestamp)
            if result.filled and not self._remains_queued(result, request.reduce_only):
                # See the matching comment in try_fill_market_order.
                self._release_instrument_mapping(order_id)
            return result
        return self._emit_intent(order_id, instrument_id, quantity, limit_price)

    def try_fill_stop_order(
        self,
        request: StopFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        instrument_id = request.instrument_id
        order_id = request.order_id
        quantity = request.quantity
        stop_price = request.stop_price
        if self.is_target(instrument_id):
            self._warn_unrouted_exit(instrument_id, order_id, _EXIT_KIND_STOP, quantity, stop_price)
            return replace(_SUPPRESSED_FILL, declined=OrderDeclineReason.ORDER_KIND_UNSUPPORTED)
        return self._wrapped.try_fill_stop_order(request, bar, timestamp)

    def try_fill_market_order_on_close(
        self,
        instrument_id: str,
        order_id: str,
        quantity: Decimal,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        if self.is_target(instrument_id):
            self._warn_unrouted_exit(
                instrument_id, order_id, _EXIT_KIND_MARKET_ON_CLOSE, quantity, stop_price=None
            )
            return _SUPPRESSED_FILL
        return self._wrapped.try_fill_market_order_on_close(
            instrument_id, order_id, quantity, bar, timestamp
        )

    def _warn_unrouted_exit(
        self,
        instrument_id: str,
        order_id: str,
        exit_kind: str,
        quantity: Decimal,
        stop_price: Optional[Decimal],
    ) -> None:
        # Once per instrument and exit kind until the next entry intent re-arms it
        # (see _emit_intent): a breached stop is re-evaluated every bar.
        key = (instrument_id, exit_kind)
        if key in self._warned_unrouted_exits:
            return
        self._warned_unrouted_exits.add(key)
        extra: dict[str, str] = {
            "user_id": self._config.user_id,
            "engine_id": self._config.engine_id,
            "instrument_id": instrument_id,
            "order_id": order_id,
            "exit_kind": exit_kind,
            "quantity": str(quantity),
        }
        if stop_price is not None:
            extra["stop_price"] = str(stop_price)
        logger.warning("exit_fill_not_routed_to_outbox", extra=extra)

    def cancel_order(self, order_id: str) -> bool:
        """Confirm cancellation of a locally-evicted ``PendingOrder`` (see
        fill_semantics.md) — TTL expiry via ``TradingEngine._cancel_expired_orders``,
        or the pre-queue replace path via
        ``TradingEngine._cancel_pending_orders_for_instrument``).

        Routes by the instrument the order was queued for, looked up via
        :meth:`observe_order_queued`'s ``order_id -> instrument_id`` record —
        see the module docstring's "cancel_order" section for the full
        rationale of each branch.
        """
        instrument_id = self._release_instrument_mapping(order_id)
        if instrument_id is None or not self.is_target(instrument_id):
            # Non-target instrument, or an order_id this adapter never
            # observed (a STOP order, or one from before this process
            # started) — the wrapped adapter is the one that actually holds
            # any real local/venue order for it.
            return self._wrapped.cancel_order(order_id)
        # Target instrument: no local or venue order exists here to cancel —
        # see the module docstring. Confirm without touching the store.
        return True

    def settle_held_orders(self, position_of: Callable[[str], Decimal]) -> list[SettledOrder]:
        return self._wrapped.settle_held_orders(position_of)

    @property
    def is_simulated(self) -> bool:
        return self._wrapped.is_simulated

    def fills_market_orders_at_open(self) -> bool:
        return fills_market_orders_at_open(self._wrapped)

    def bar_volume_scope(self) -> AbstractContextManager[None]:
        return bar_volume_scope_for(self._wrapped)

    def release_bar_volume(self, bar: Bar, unused_quantity: Decimal) -> None:
        release_bar_volume_for(self._wrapped, bar, unused_quantity)

    def bind_price_scale_factor_resolver(
        self, resolver: Optional[PriceScaleFactorResolver]
    ) -> None:
        bind_price_scale_factor_resolver_for(self._wrapped, resolver)

    def resolve_split_ratio(
        self,
        instrument_id: str,
        position: Optional[Position],
        bar: Bar,
    ) -> Optional[Decimal]:
        return resolve_split_ratio_for(self._wrapped, instrument_id, position, bar)

    def apply_split(self, instrument_id: str, ratio: Decimal) -> None:
        apply_split_to_adapter(self._wrapped, instrument_id, ratio)

    def read_broker_positions(self) -> Optional[Mapping[str, "VenuePosition"]]:
        return read_broker_positions_for(self._wrapped)

    def supports_broker_position_reads(self) -> bool:
        return supports_broker_position_reads_for(self._wrapped)

    def execution_venue_id(self) -> Optional[LiveExecutionVenue]:
        return execution_venue_for(self._wrapped)

    def reconcile_at_startup(self, engine: TradingEngine) -> None:
        """Delegate to the wrapped adapter.

        This adapter only intercepts routing for the target instrument; it
        holds no venue state of its own to reconcile, so startup
        reconciliation is exactly whatever the wrapped adapter (paper's
        ``SimulatedAdapter``, a no-op) decides.
        """
        self._wrapped.reconcile_at_startup(engine)

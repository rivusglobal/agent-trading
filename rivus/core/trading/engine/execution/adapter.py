"""Execution Adapter Protocol + Simulated Adapter

The adapter is the only thing that differs between backtest/paper (simulated from bar OHLC) and
live.
"""

import contextlib
import logging
import math
import uuid
from collections.abc import Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import ROUND_DOWN, Decimal
from typing import (
    TYPE_CHECKING,
    Callable,
    Dict,
    Mapping,
    Optional,
    Protocol,
    Tuple,
    Union,
    cast,
    runtime_checkable,
)

from rivus.core.contracts.portfolio import Position, Trade
from rivus.core.contracts.types import OrderDeclineReason, TimestampSemantic
from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.market_data.fields.book_quote import BookQuote
from rivus.core.trading.engine.binary_payout_bounds import PayoutBoundClamper
from rivus.core.trading.engine.error.errors import SlippedToPayoutBoundError
from rivus.core.trading.engine.fee.model import FeeModelConfig, FeeModelKind, compute_fee
from rivus.core.trading.engine.fee.rate_source import BoundedLogOnce, FeeRateSource, is_priced
from rivus.core.trading.engine.fill.allowance import (
    BarVolumeBudget,
    FillAllowance,
    PriceScaleFactorResolver,
    compute_fill_allowance,
    validate_participation_rate,
)
from rivus.core.trading.engine.fill.modelling import (
    instrument_prefix,
    normalize_fee_model_by_prefix,
    normalize_max_participation_rate_by_prefix,
    normalize_slippage_bps_by_prefix,
)
from rivus.core.trading.engine.fill.reachability import (
    LimitAtOpen,
    accepted_when_sent,
    limit_at_open,
    price_reachability,
    refuses_post_only,
)
from rivus.core.trading.engine.fill.types import FillVolumeBasis, LimitFillPolicy
from rivus.core.trading.engine.orders.limit_request import LimitFillRequest
from rivus.core.trading.engine.orders.stop_types import (
    StopFillModel,
    StopFillRequest,
    stop_crossed,
)
from rivus.core.trading.engine.orders.types import BarTrade, MarketFillRequest, SettledOrder
from rivus.core.trading.engine.risk.pre_trade_admission import BinaryPriceOutOfRangeError
from rivus.core.trading.engine.thin_bar import is_thin_flat_bar
from rivus.core.trading.engine.venue.constraints_source import (
    NoVenueConstraints,
    VenueConstraintsSource,
)
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule
from rivus.core.trading.exchange import Fill, Order
from rivus.core.trading.live.constant import DECLINE_LOG_MAX_INSTRUMENTS
from rivus.core.trading.live.decline_log_throttle import DeclineLogThrottle
from rivus.core.trading.live.order_rejection_log import OrderRejectionLog

if TYPE_CHECKING:
    from rivus.core.trading.engine.trading_engine import TradingEngine
    from rivus.core.trading.live.execution_engine import VenuePosition

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FillResult:
    """Result of attempting to fill an order.

    Type mirrors `Trade.fill_proportion` (`Optional[Decimal]`). Default is
    `Decimal("1")` to represent a full fill; unfilled results MUST set
    `fill_proportion=Decimal("0")` explicitly.
    ``fill_proportion`` is metadata on how realistic the fill is; it never scales ``trade.quantity``
    or ``trade.price``.
    """

    filled: bool
    trade: Optional[Trade] = None
    partial: bool = False
    remaining_quantity: Decimal = Decimal("0")
    fill_proportion: Optional[Decimal] = Decimal("1")
    # Set when the venue (or its simulation) definitively declined the order
    # without it reaching the book; None for every other unfilled outcome.
    declined: Optional[OrderDeclineReason] = None
    # A stop-limit that has triggered and now waits as a limit order.
    stop_triggered: bool = False
    # The customer's own open order that kept an exit from trading (``OrderSubmission``).
    blocked_by: Optional[Order] = None
    # A real venue was asked for a reduce-only market order. An execution policy that works its
    # order with limits never says so.
    market_exit: bool = False
    # What a live exit still has to trade (signed), when its order traded a part before a restart.
    exit_left: Optional[Decimal] = None
    # Underlying per-execution fills preserved verbatim before aggregation into ``trade``.
    raw_fills: tuple[Fill, ...] = ()


@dataclass(frozen=True)
class OrderTelemetryContext:
    """Signal and trigger metadata associated with one engine order id for telemetry."""

    signal_id: Optional[str] = None
    signal_bar_ts: Optional[datetime] = None
    signal_bar_price: Optional[Decimal] = None
    stop_price: Optional[Decimal] = None


@runtime_checkable
class TelemetryContextBindable(Protocol):
    """Optional capability of a live/confirm adapter to receive order and quote telemetry hooks."""

    def bind_telemetry_context(
        self,
        *,
        order_context: Callable[[str], Optional[OrderTelemetryContext]],
        book_quote: Callable[[str], BookQuote],
        mode: str,
    ) -> None: ...


@dataclass(frozen=True)
class _StopPrice:
    """Where a triggered stop fills, and on what terms."""

    price: Decimal
    slippage_bps: Decimal
    proportion: Decimal = Decimal("1")
    is_maker: bool = False


def _slipped_stop_start(
    quantity: Decimal, stop_price: Decimal, bar_open: Decimal, slippage_bps: float
) -> Decimal:
    """The worse of the stop price and the open, slipped adversely."""
    slip = Decimal(str(slippage_bps / 10000))
    # Decimal.min/max return the stop price when the open is NaN.
    if quantity > 0:
        return stop_price.max(bar_open) * (1 + slip)
    return stop_price.min(bar_open) * (1 - slip)


def _post_order_market_slice(
    bar: Bar,
    placed_at: datetime,
    bar_trades: Tuple[BarTrade, ...],
) -> Optional[Tuple[Bar, Decimal]]:
    """Build the post-order OHLCV slice and first eligible price from ``bar_trades``.

    Only trades with ``max(placed_at, bar.timestamp) <= trade.timestamp < bar.end_ts`` are
    eligible. Returns ``None`` when no trade occurred in that window. Stale full-bar
    side/quote/base volumes are cleared to NaN so they cannot leak into post-order allowance
    checks.
    """
    bar_start = bar.timestamp
    bar_end = bar.end_ts
    lower_bound = bar_start if placed_at < bar_start else placed_at
    eligible = sorted(
        (trade for trade in bar_trades if lower_bound <= trade.timestamp < bar_end),
        key=lambda trade: trade.timestamp,
    )
    if not eligible:
        return None
    post_volume = sum((trade.size for trade in eligible), Decimal("0"))
    first_price = eligible[0].price
    last_price = eligible[-1].price
    high_price = max(trade.price for trade in eligible)
    low_price = min(trade.price for trade in eligible)
    vwap_num = sum((trade.price * trade.size for trade in eligible), Decimal("0"))
    nan_value = float("nan")
    post_bar = replace(
        bar,
        open=first_price,
        high=high_price,
        low=low_price,
        close=last_price,
        volume=post_volume,
        trade_count=len(eligible),
        vwap=vwap_num / post_volume,
        quote_volume=nan_value,
        base_volume=nan_value,
        buy_volume=nan_value,
        sell_volume=nan_value,
    )
    return post_bar, first_price


# A binary price that is unusable (bad bar) or not strictly inside (0, 1) after slippage.
PRICE_OUT_OF_DOMAIN_DECLINE = FillResult(
    filled=False,
    fill_proportion=Decimal("0"),
    declined=OrderDeclineReason.PRICE_OUT_OF_DOMAIN,
)


class ExecutionAdapter(Protocol):
    """Pluggable execution — the ONLY thing that differs between modes."""

    @property
    def fills_after_bar(self) -> bool:
        """True where a fill happens after the answered bar has ended (a real venue)."""
        ...

    # ``reduce_only``: the order may only shrink the position (see
    # ``PendingOrderQueue._is_reduce_only``). Live venues enforce it
    # exchange-side where supported, or by routing where the venue has no
    # reduce-only flag; simulated fills ignore it.
    def try_fill_market_order(
        self,
        request: MarketFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult: ...

    def try_fill_market_order_on_close(
        self,
        instrument_id: str,
        order_id: str,
        quantity: Decimal,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult: ...

    def try_fill_limit_order(
        self,
        request: LimitFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult: ...

    def try_fill_stop_order(
        self,
        request: StopFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult: ...

    def cancel_order(self, order_id: str) -> bool: ...

    # Required: at the start of a step and after its exits the engine asks for the orders whose
    # venue fate was unresolved and is now terminal. A wrapper delegates.
    def settle_held_orders(self, position_of: Callable[[str], Decimal]) -> list[SettledOrder]: ...

    # Whether fills are simulated (backtest, paper) or sent to a real venue. The order book
    # reads it to apply the simulated-only fill-time cash guard and to attempt a quote-crossed
    # stop once per quote only on a real venue; a wrapper answers for what it wraps.
    @property
    def is_simulated(self) -> bool: ...

    # A required protocol member, not an optional add-on. Every
    # ExecutionAdapter decides — in code, at its own construction site — what
    # a live engine restart must read back from its venue before the first
    # bar, rather than that decision being discovered ad hoc per venue (a
    # hardcoded exchange allowlist, an ``Optional`` constructor arg nobody
    # remembered to pass, a ``getattr`` capability probe — this is the
    # patch series this closes). ``SimulatedAdapter`` below is the only
    # legitimate no-op: backtest/paper have no external venue state to
    # reconcile. Every live adapter must seed its engine's tracker from real
    # venue state here, not from an empty tracker.
    def reconcile_at_startup(self, engine: "TradingEngine") -> None: ...


@runtime_checkable
class BarVolumeScopedAdapter(Protocol):
    """Optional capability of simulated adapters that share bar volume across competing fills."""

    def bar_volume_scope(self) -> AbstractContextManager[None]: ...

    def release_bar_volume(self, bar: Bar, unused_quantity: Decimal) -> None: ...


@runtime_checkable
class SplitResolvingAdapter(Protocol):
    """Capability of an execution adapter that resolves stock-split ratios before bar evaluation."""

    def resolve_split_ratio(
        self,
        instrument_id: str,
        position: Optional[Position],
        bar: Bar,
    ) -> Optional[Decimal]: ...


def resolve_split_ratio_for(
    adapter: ExecutionAdapter,
    instrument_id: str,
    position: Optional[Position],
    bar: Bar,
) -> Optional[Decimal]:
    """Resolve the stock-split ratio to apply before ``bar`` is evaluated, or ``None``."""
    if issubclass(type(adapter), SplitResolvingAdapter):
        return cast(SplitResolvingAdapter, adapter).resolve_split_ratio(
            instrument_id, position, bar
        )
    return None


@runtime_checkable
class SplitApplyingAdapter(Protocol):
    """OPTIONAL capability: adjust adapter-side resting order records for a stock split."""

    def apply_split(self, instrument_id: str, ratio: Decimal) -> None: ...


def apply_split_to_adapter(
    adapter: ExecutionAdapter,
    instrument_id: str,
    ratio: Decimal,
) -> None:
    """Propagate a stock split to ``adapter`` when it tracks resting venue orders."""
    if issubclass(type(adapter), SplitApplyingAdapter):
        cast(SplitApplyingAdapter, adapter).apply_split(instrument_id, ratio)


@runtime_checkable
class FillsMarketOrdersAtOpen(Protocol):
    """Capability of a simulated adapter that fills a MARKET order at the open of its bar. An
    execution policy that turns it into a limit order does not have it."""

    def fills_market_orders_at_open(self) -> bool: ...


def fills_market_orders_at_open(adapter: ExecutionAdapter) -> bool:
    return (
        issubclass(type(adapter), FillsMarketOrdersAtOpen)
        and cast(FillsMarketOrdersAtOpen, adapter).fills_market_orders_at_open()
    )


_LIVE_EQUITY_EXECUTION_VENUES = frozenset(
    {
        LiveExecutionVenue("alpaca_equity"),
        LiveExecutionVenue("robinhood_equity"),
    }
)


@runtime_checkable
class BrokerPositionReadCapability(Protocol):
    """Optional capability declaring whether an adapter can directly read broker positions."""

    def supports_broker_position_reads(self) -> bool: ...


def supports_broker_position_reads_for(adapter: object) -> bool:
    """True unless ``adapter`` explicitly opts out of direct broker position reads."""
    if issubclass(type(adapter), BrokerPositionReadCapability):
        return cast(BrokerPositionReadCapability, adapter).supports_broker_position_reads()
    return True


@runtime_checkable
class BrokerPositionReadingAdapter(Protocol):
    """Capability of a live adapter that can read broker positions and expose its venue id."""

    def read_broker_positions(self) -> Optional[Mapping[str, "VenuePosition"]]: ...

    def execution_venue_id(self) -> Optional[LiveExecutionVenue]: ...


def read_broker_positions_for(
    adapter: ExecutionAdapter,
) -> Optional[Mapping[str, "VenuePosition"]]:
    """Read current broker positions via ``adapter`` when supported, else ``None``."""
    if not supports_broker_position_reads_for(adapter):
        return None
    if issubclass(type(adapter), BrokerPositionReadingAdapter):
        return cast(BrokerPositionReadingAdapter, adapter).read_broker_positions()
    return None


def execution_venue_for(adapter: ExecutionAdapter) -> Optional[LiveExecutionVenue]:
    """Return ``adapter``'s execution venue id when supported, else ``None``."""
    if issubclass(type(adapter), BrokerPositionReadingAdapter):
        return cast(BrokerPositionReadingAdapter, adapter).execution_venue_id()
    return None


def is_live_equity_adapter(adapter: ExecutionAdapter) -> bool:
    """True when ``adapter`` executes live US equities with direct broker position reads."""
    if adapter.is_simulated or not supports_broker_position_reads_for(adapter):
        return False
    venue = execution_venue_for(adapter)
    return venue in _LIVE_EQUITY_EXECUTION_VENUES


@runtime_checkable
class SentOrderTracker(Protocol):
    """Optional capability of an adapter that sends to a real venue: it knows what it sent. A
    wrapper that adds steps of its own answers for them too."""

    def has_tracked_order(self, engine_order_id: str) -> bool: ...


@runtime_checkable
class FillPersistenceAck(Protocol):
    """Optional capability of a live adapter whose retired filled-order records stay on disk
    until the engine has saved the resulting trades and pending queue."""

    def confirm_fills_saved(self) -> None: ...


@runtime_checkable
class ApprovalGatedAdapter(Protocol):
    """Optional capability of an adapter that holds orders for human approval and manages
    its own proposal lifecycle and drift repricing."""

    def requires_order_approval(self) -> bool: ...


@runtime_checkable
class FeeScheduleAdapter(Protocol):
    """Optional capability of an adapter exposing per-instrument ``VenueFeeSchedule``s."""

    def fee_schedule_for(self, instrument_id: str) -> Optional[VenueFeeSchedule]: ...


def fee_schedule_for_adapter(
    adapter: ExecutionAdapter, instrument_id: str
) -> Optional[VenueFeeSchedule]:
    """Return the adapter's active ``VenueFeeSchedule`` for ``instrument_id``, or ``None``."""
    if issubclass(type(adapter), FeeScheduleAdapter):
        return cast(FeeScheduleAdapter, adapter).fee_schedule_for(instrument_id)
    return None


def sends_after_decision(adapter: ExecutionAdapter) -> bool:
    """Whether the engine sends a decided order through ``adapter`` at the end of the step that
    decided it. A simulated fill, and an adapter that cannot say what it sent, waits for the next
    bar."""
    return not adapter.is_simulated and issubclass(type(adapter), SentOrderTracker)


def is_approval_gated(adapter: ExecutionAdapter) -> bool:
    """Whether ``adapter`` holds orders for human approval rather than resting directly."""
    return (
        issubclass(type(adapter), ApprovalGatedAdapter)
        and cast(ApprovalGatedAdapter, adapter).requires_order_approval()
    )


def is_unsent(adapter: ExecutionAdapter, engine_order_id: str) -> bool:
    """Whether an order waits for that pass: nothing of it is at the venue."""
    return sends_after_decision(adapter) and not cast(SentOrderTracker, adapter).has_tracked_order(
        engine_order_id
    )


def confirm_fills_saved_for(adapter: ExecutionAdapter) -> None:
    """Tell ``adapter`` its returned trades and queue updates are durable, so retired in-flight
    records may clear."""
    if issubclass(type(adapter), FillPersistenceAck):
        cast(FillPersistenceAck, adapter).confirm_fills_saved()


def bar_volume_scope_for(adapter: ExecutionAdapter) -> AbstractContextManager[None]:
    """Return ``adapter.bar_volume_scope()`` when supported, else a no-op context."""
    if issubclass(type(adapter), BarVolumeScopedAdapter):
        return cast(BarVolumeScopedAdapter, adapter).bar_volume_scope()
    return contextlib.nullcontext()


def release_bar_volume_for(adapter: ExecutionAdapter, bar: Bar, unused_quantity: Decimal) -> None:
    """Return unused bar volume to ``adapter`` when it tracks a shared bar-volume budget."""
    if issubclass(type(adapter), BarVolumeScopedAdapter):
        cast(BarVolumeScopedAdapter, adapter).release_bar_volume(bar, unused_quantity)


@runtime_checkable
class ParticipationRateSource(Protocol):
    """Optional capability exposing the active bar-volume participation cap per instrument."""

    def max_participation_rate_for(self, instrument_id: str) -> Decimal: ...


def max_participation_rate_for(adapter: ExecutionAdapter, instrument_id: str) -> Decimal:
    """Return ``adapter``'s participation cap for ``instrument_id``, else ``Decimal('1')``."""
    if issubclass(type(adapter), ParticipationRateSource):
        return cast(ParticipationRateSource, adapter).max_participation_rate_for(instrument_id)
    return Decimal("1")


@runtime_checkable
class PriceScaleFactorBindable(Protocol):
    """Optional capability of a simulated adapter to resolve per-bar price-scale factors."""

    def bind_price_scale_factor_resolver(
        self, resolver: Optional[PriceScaleFactorResolver]
    ) -> None: ...


def bind_price_scale_factor_resolver_for(
    adapter: ExecutionAdapter,
    resolver: Optional[PriceScaleFactorResolver],
) -> None:
    """Bind ``resolver`` onto ``adapter`` when it supports per-bar price-scale resolution."""
    if issubclass(type(adapter), PriceScaleFactorBindable):
        cast(PriceScaleFactorBindable, adapter).bind_price_scale_factor_resolver(resolver)


@runtime_checkable
class DecisionStepRoutingAdapter(Protocol):
    """Capability of a live adapter that routes newly queued MARKET/LIMIT orders on the decision
    step rather than waiting for the next sealed bar."""

    def routes_on_decision_step(self) -> bool: ...


def routes_on_decision_step(adapter: ExecutionAdapter) -> bool:
    """True when a live adapter routes newly queued MARKET/LIMIT orders on the decision step."""
    return (
        not adapter.is_simulated
        and issubclass(type(adapter), DecisionStepRoutingAdapter)
        and cast(DecisionStepRoutingAdapter, adapter).routes_on_decision_step()
    )


_NO_VENUE_CONSTRAINTS = NoVenueConstraints()


def _format_decimal_plain(value: Decimal) -> str:
    """Format a finite Decimal without trailing fractional zeros or exponent notation."""
    return format(value.normalize(), "f")


def format_below_venue_minimum_message(
    *,
    quantity: Decimal,
    minimum: Decimal,
    price: Optional[Decimal] = None,
) -> str:
    """Plain-text refusal describing an order below the venue minimum size."""
    shares = _format_decimal_plain(abs(quantity))
    min_shares = _format_decimal_plain(minimum)
    if price is not None and price.is_finite():
        return (
            f"Order of {shares} shares at ${_format_decimal_plain(price)} "
            f"is below the venue minimum of {min_shares} shares"
        )
    return f"Order of {shares} shares is below the venue minimum of {min_shares} shares"


@dataclass(frozen=True)
class SimulatedFillSettings:
    """How :class:`SimulatedAdapter` prices and sizes a fill. With no ``fee_model`` the fee is
    the FLAT_BPS model built from the two bps rates."""

    fees_maker_bps: float = 5.0  # Maker (resting limit fill) fee rate
    fees_taker_bps: float = 5.0  # Taker (market/triggered-stop fill) fee rate
    slippage_bps: float = 5.0
    fee_model: Optional[FeeModelConfig] = None
    max_participation_rate: Decimal = Decimal("1")
    stop_fill_model: StopFillModel = StopFillModel.LEGACY_STOP_LIMIT
    fill_volume_basis: FillVolumeBasis = FillVolumeBasis.TOTAL
    limit_fill_policy: LimitFillPolicy = LimitFillPolicy.TOUCH
    thin_bar_min_volume: Decimal = Decimal("0")
    # Paper: a market with no tradeable fee schedule is declined (requires ``fee_rates``).
    decline_unpriced: bool = False
    # Optional per-instrument-prefix overrides (keyed by ``instrument_id.split(":", 1)[0]``).
    # Unmapped prefixes and unprefixed instrument ids fall back to the global settings above.
    fee_model_by_prefix: Optional[Mapping[str, FeeModelConfig]] = None
    slippage_bps_by_prefix: Optional[Mapping[str, float]] = None
    max_participation_rate_by_prefix: Optional[Mapping[str, Union[Decimal, float]]] = None


DEFAULT_SIMULATED_FILL_SETTINGS = SimulatedFillSettings()


class SimulatedAdapter:
    """Bar-OHLC-based fill simulation.
    Used for BOTH backtest and paper trading — identical fill logic.

    - A zero-volume bar is a bucket in which nothing changed hands, so no order
      of any type can execute against it. The rule was first set for
      price-triggered orders and exempted market orders; a later rule supersedes that
      exemption and applies the rule uniformly.
    - A fill can never exceed the bar's traded volume in magnitude, optionally
      tightened further by ``max_participation_rate``. A request larger than the
      allowance fills partially (``FillResult.partial``,
      ``FillResult.remaining_quantity``); the adapter carries nothing over:
      the exchange either drops the remainder or keeps it resting and offers it again on a
      later bar (``PartialRemainderPolicy``).

    This is a simulation-only concern — ``LiveAdapter`` and
    every live adapter never consults bar OHLC at all, so a genuine venue
    fill can never be gated here: no live runtime uses this adapter.

    Live execution applies NO synthetic slippage. `LiveAdapter` copies the
    venue's actual fill price into `Trade` and leaves `Trade.slippage_bps`
    as `None`; a live adapter records `slippage_bps=0` because the
    price it reports is the venue's real fill. By design the execution
    adapter is the only component that differs between modes, so this is the
    intended architecture, not a bug.

    Slippage here is synthetic (``slippage_bps``), so live P&L will diverge on illiquid venues:
    validate venue liquidity against it before promoting a strategy.
    """

    fills_after_bar = False

    def __init__(
        self,
        settings: SimulatedFillSettings = DEFAULT_SIMULATED_FILL_SETTINGS,
        *,
        venue_constraints: VenueConstraintsSource = _NO_VENUE_CONSTRAINTS,
        fee_rates: Optional[FeeRateSource] = None,
        order_rejections: Optional[OrderRejectionLog] = None,
    ):
        validate_participation_rate(settings.max_participation_rate)
        self.thin_bar_min_volume = settings.thin_bar_min_volume
        self.fills_blocked_thin_flat_bar = 0
        self.fills_capped_by_participation = 0
        self._payout_clamper = PayoutBoundClamper()
        self.fill_volume_basis = settings.fill_volume_basis
        self.limit_fill_policy = settings.limit_fill_policy
        self.stop_fill_model = settings.stop_fill_model
        self._bar_volume_budget: Optional[BarVolumeBudget] = None
        self._bar_volume_scope_depth: int = 0
        self._price_scale_factor_resolver: Optional[PriceScaleFactorResolver] = None
        self._venue_constraints = venue_constraints
        self._order_rejections = order_rejections or OrderRejectionLog()
        self._below_minimum_warnings = DeclineLogThrottle(
            first_decline_always_logs=False, max_instruments=DECLINE_LOG_MAX_INSTRUMENTS
        )
        self.fees_maker_bps = settings.fees_maker_bps
        self.fees_taker_bps = settings.fees_taker_bps
        self.slippage_bps = settings.slippage_bps
        self.max_participation_rate = settings.max_participation_rate
        self._fee_model_by_prefix: Dict[str, FeeModelConfig] = normalize_fee_model_by_prefix(
            settings.fee_model_by_prefix
        )
        self._slippage_bps_by_prefix: Dict[str, float] = normalize_slippage_bps_by_prefix(
            settings.slippage_bps_by_prefix
        )
        self._max_participation_rate_by_prefix: Dict[str, Decimal] = (
            normalize_max_participation_rate_by_prefix(settings.max_participation_rate_by_prefix)
        )
        # Resolve the fee model once from immutable inputs. When no
        # explicit fee_model is supplied, build the FLAT_BPS model from the bps
        # floats so fee output is byte-identical to the older bps formula.
        self._fee_model: FeeModelConfig = settings.fee_model or FeeModelConfig(
            kind=FeeModelKind.FLAT_BPS,
            taker_rate=settings.fees_taker_bps,
            maker_rate=settings.fees_maker_bps,
        )
        # VENUE_SCHEDULE prices each fill from its market's own schedule, so the
        # source is mandatory for it and meaningless for the other kinds.
        uses_venue_schedule = self._fee_model.kind == FeeModelKind.VENUE_SCHEDULE or any(
            model.kind == FeeModelKind.VENUE_SCHEDULE
            for model in self._fee_model_by_prefix.values()
        )
        if uses_venue_schedule != (fee_rates is not None):
            raise ValueError(
                "fee_rates must be supplied if and only if fee_model.kind is VENUE_SCHEDULE"
            )
        if settings.decline_unpriced and fee_rates is None:
            raise ValueError("decline_unpriced requires fee_rates")
        self._fee_rates = fee_rates
        # Paper: a market with no tradeable schedule is declined, never filled at a guess.
        # Backtest leaves this off so a traded market with no schedule still fails loudly.
        self._decline_unpriced = settings.decline_unpriced
        self._unpriced_logged = BoundedLogOnce()
        self._assumed_schedules: dict[str, VenueFeeSchedule] = {}

    def assumed_fee_schedules(self) -> tuple[VenueFeeSchedule, ...]:
        """Every schedule a fill was priced from so far, ordered by condition id."""
        return tuple(self._assumed_schedules[k] for k in sorted(self._assumed_schedules))

    def _fee_model_for(self, instrument_id: str) -> FeeModelConfig:
        if not self._fee_model_by_prefix:
            return self._fee_model
        prefix = instrument_prefix(instrument_id)
        if prefix is not None and prefix in self._fee_model_by_prefix:
            return self._fee_model_by_prefix[prefix]
        return self._fee_model

    def _slippage_bps_for(self, instrument_id: str) -> float:
        if not self._slippage_bps_by_prefix:
            return self.slippage_bps
        prefix = instrument_prefix(instrument_id)
        if prefix is not None and prefix in self._slippage_bps_by_prefix:
            return self._slippage_bps_by_prefix[prefix]
        return self.slippage_bps

    def max_participation_rate_for(self, instrument_id: str) -> Decimal:
        """Public participation-rate lookup for engine fill-integrity auditing."""
        return self._max_participation_rate_for(instrument_id)

    def _max_participation_rate_for(self, instrument_id: str) -> Decimal:
        if not self._max_participation_rate_by_prefix:
            return self.max_participation_rate
        prefix = instrument_prefix(instrument_id)
        if prefix is not None and prefix in self._max_participation_rate_by_prefix:
            return self._max_participation_rate_by_prefix[prefix]
        return self.max_participation_rate

    def fee_schedule_for(self, instrument_id: str) -> Optional[VenueFeeSchedule]:
        """Return the active ``VenueFeeSchedule`` for ``instrument_id``, or ``None``."""
        if (
            self._fee_model_for(instrument_id).kind != FeeModelKind.VENUE_SCHEDULE
            or self._fee_rates is None
        ):
            return None
        if not is_priced(self._fee_rates, instrument_id):
            return None
        return self._fee_rates.schedule_for(instrument_id)

    def _fee(self, instrument_id: str, shares: Decimal, price: Decimal, is_maker: bool) -> Decimal:
        """Fee for ``shares`` filled at ``price``, by the configured fee model."""
        model = self._fee_model_for(instrument_id)
        if model.kind == FeeModelKind.VENUE_SCHEDULE:
            if self._fee_rates is None:
                raise ValueError("fee_rates is required for VENUE_SCHEDULE fee model")
            schedule = self._fee_rates.schedule_for(instrument_id)
            self._assumed_schedules[schedule.condition_id] = schedule
            return schedule.fee(shares, price, is_maker=is_maker)
        notional = abs(shares) * price
        return compute_fee(model, notional, price, is_maker=is_maker)

    @property
    def fills_declined_slip_to_payout_bound(self) -> int:
        """Fills declined because slippage took a binary price to 1 (buy) or 0 (sell)."""
        return self._payout_clamper.slip_declined_count

    @property
    def fills_declined_binary_reference_out_of_range(self) -> int:
        """Fills declined because a binary instrument's bar price was outside [0, 1]."""
        return self._payout_clamper.declined_count

    def _below_minimum(
        self,
        instrument_id: str,
        quantity: Decimal,
        *,
        price: Optional[Decimal] = None,
    ) -> Optional[FillResult]:
        """Decline an order under the venue minimum exactly as the live venue
        does, so a backtest cannot fill a size live would refuse."""
        constraints = self._venue_constraints.constraints_for(instrument_id)
        if constraints is None or abs(quantity) >= constraints.min_size:
            self._below_minimum_warnings.clear(instrument_id)
            return None
        message = format_below_venue_minimum_message(
            quantity=quantity,
            minimum=constraints.min_size,
            price=price,
        )
        self._order_rejections.record(instrument_id=instrument_id, reason=message)
        decline = self._below_minimum_warnings.record(
            instrument_id, OrderDeclineReason.BELOW_VENUE_MINIMUM
        )
        if decline.due:
            logger.warning(
                "sim_order_below_venue_minimum_declined",
                extra={
                    "instrument_id": instrument_id,
                    "quantity": str(quantity),
                    "venue_minimum": str(constraints.min_size),
                    "price": None if price is None else str(price),
                    "consecutive_declines": decline.count,
                },
            )
        return FillResult(
            filled=False,
            fill_proportion=Decimal("0"),
            declined=OrderDeclineReason.BELOW_VENUE_MINIMUM,
        )

    def _unpriced(self, instrument_id: str) -> Optional[FillResult]:
        """Decline an order whose market has no tradeable fee schedule (paper only)."""
        if self._fee_rates is None or not self._decline_unpriced:
            return None
        if self._fee_model_for(instrument_id).kind != FeeModelKind.VENUE_SCHEDULE:
            return None
        if is_priced(self._fee_rates, instrument_id):
            return None
        if self._unpriced_logged.first_time(instrument_id):
            logger.warning(
                "sim_order_fee_schedule_unavailable_declined",
                extra={"instrument_id": instrument_id},
            )
        return FillResult(
            filled=False,
            fill_proportion=Decimal("0"),
            declined=OrderDeclineReason.FEE_SCHEDULE_UNAVAILABLE,
        )

    def fills_market_orders_at_open(self) -> bool:
        return True

    @contextlib.contextmanager
    def bar_volume_scope(self) -> Iterator[None]:
        """Share the traded volume of a bar across all fills of one instrument within a step."""
        if self._bar_volume_scope_depth == 0:
            self._bar_volume_budget = BarVolumeBudget()
        self._bar_volume_scope_depth += 1
        try:
            yield
        finally:
            self._bar_volume_scope_depth -= 1
            if self._bar_volume_scope_depth == 0:
                self._bar_volume_budget = None

    def release_bar_volume(self, bar: Bar, unused_quantity: Decimal) -> None:
        """Return bar volume debited for a fill later refused or clipped by admission."""
        if self._bar_volume_budget is not None:
            self._bar_volume_budget.release(bar, unused_quantity, self.fill_volume_basis)

    def _record_bar_volume_consumed(self, bar: Bar, filled_quantity: Decimal) -> None:
        if self._bar_volume_budget is not None:
            self._bar_volume_budget.consume(bar, filled_quantity, self.fill_volume_basis)

    def bind_price_scale_factor_resolver(
        self, resolver: Optional[PriceScaleFactorResolver]
    ) -> None:
        """Bind a per-bar price-scale resolver used to align raw-share bar volumes."""
        self._price_scale_factor_resolver = resolver

    def _price_scale_factor_for(self, instrument_id: str, bar: Bar) -> Optional[Decimal]:
        if self._price_scale_factor_resolver is None:
            return None
        return self._price_scale_factor_resolver(instrument_id, bar)

    def _fill_allowance(self, instrument_id: str, bar: Bar, quantity: Decimal) -> FillAllowance:
        """The one gate every fill path asks: how much of this bar may the order take.

        A thin flat bar yields a zero allowance (the order declines); otherwise the participation
        volume cap applies, tightened by ``max_participation_rate`` (or its per-prefix override)
        and by any active shared ``BarVolumeBudget`` across competing fills on the same bar.
        """
        if is_thin_flat_bar(bar, self.thin_bar_min_volume):
            # A zero-volume bar is already no liquidity (a forward-filled carry): not a rule block.
            if float(bar.volume) > 0.0:
                self.fills_blocked_thin_flat_bar += 1
            return FillAllowance(
                fillable_quantity=Decimal("0"),
                requested_quantity=quantity,
                bar_volume=Decimal(str(bar.volume)),
                capped=True,
            )
        rate = self._max_participation_rate_for(instrument_id)
        price_scale = self._price_scale_factor_for(instrument_id, bar)
        allowance = compute_fill_allowance(
            bar,
            quantity,
            rate,
            self.fill_volume_basis,
            price_scale_factor=price_scale,
        )
        if self._bar_volume_budget is not None:
            allowance = self._bar_volume_budget.cap_allowance(
                bar, quantity, rate, self.fill_volume_basis, allowance
            )
        if allowance.capped and allowance.fillable_quantity != Decimal("0"):
            self.fills_capped_by_participation += 1
        return allowance

    def _log_capped_fill(
        self,
        instrument_id: str,
        order_type: str,
        allowance: FillAllowance,
        bar: Bar,
        timestamp: datetime,
    ) -> None:
        """Record that the bar's traded volume reduced a requested fill.

        ``warning`` rather than ``info``: in a backtest it means the strategy's sizing is not
        executable at the modeled scale.
        """
        logger.warning(
            "fill_capped_by_bar_volume",
            extra={
                "instrument_id": instrument_id,
                "order_type": order_type,
                "requested_quantity": str(allowance.requested_quantity),
                "fillable_quantity": str(allowance.fillable_quantity),
                "bar_volume": str(allowance.bar_volume),
                "max_participation_rate": str(self._max_participation_rate_for(instrument_id)),
                # The candidate bar's end/actionable instant (``timestamp``),
                # kept under the legacy field name for wire compatibility.
                "bar_timestamp": timestamp.isoformat(),
            },
        )

    def quantity_for_cash_budget(
        self,
        instrument_id: str,
        bar: Bar,
        cash_budget: Decimal,
    ) -> Optional[Decimal]:
        """Exact share quantity that spends ``cash_budget`` at ``bar.open`` including costs."""
        if cash_budget <= 0:
            return None
        requested_price = Decimal(str(bar.open))
        if requested_price <= 0:
            return None
        slip = Decimal(str(self._slippage_bps_for(instrument_id) / 10000))
        fill_price = requested_price * (Decimal("1") + slip)
        if fill_price <= 0:
            return None
        unit_fee = self._fee(instrument_id, Decimal("1"), fill_price, is_maker=False)
        cost_per_unit = fill_price + unit_fee
        if cost_per_unit <= 0:
            return None
        quantum = Decimal("0.00000001")
        qty = (cash_budget / cost_per_unit).quantize(quantum, rounding=ROUND_DOWN)
        while qty > 0:
            fee = self._fee(instrument_id, qty, fill_price, is_maker=False)
            if qty * fill_price + fee <= cash_budget:
                return qty
            qty -= quantum
        return None

    def try_fill_market_order(
        self,
        request: MarketFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        """Fill market order at bar's OPEN price (OHLCV-only) or first post-order trade.

        When both ``request.placed_at`` and ``request.bar_trades`` are supplied, only trades
        with ``max(placed_at, bar.timestamp) <= trade.timestamp < bar.end_ts`` are eligible: the
        fill uses the first eligible trade's price and counts only volume from that window. If no
        trade in the bar meets that bound, the order remains unfilled without falling back to
        pre-order OHLCV data.

        ``order_id`` (the engine-assigned ``PendingOrder.order_id``) is accepted
        to satisfy the ExecutionAdapter interface but unused here: simulated
        fills need no signal↔order correlation.

        The zero-volume gate and the volume size cap apply to market orders too: filling more than
        the eligible window traded invents liquidity.
        """
        instrument_id = request.instrument_id
        quantity = request.quantity
        below_minimum = self._below_minimum(instrument_id, quantity, price=Decimal(str(bar.open)))
        if below_minimum is not None:
            return below_minimum
        unpriced = self._unpriced(instrument_id)
        if unpriced is not None:
            return unpriced
        effective_bar = bar
        requested_price = Decimal(str(bar.open))
        if request.placed_at is not None and request.bar_trades is not None:
            if self.fill_volume_basis is not FillVolumeBasis.TOTAL:
                raise ValueError(
                    f"fill_volume_basis={self.fill_volume_basis.value} is unsupported with "
                    "bar_trades because BarTrade carries no taker side; "
                    "total post-order volume is never substituted."
                )
            sliced = _post_order_market_slice(bar, request.placed_at, request.bar_trades)
            if sliced is None:
                return FillResult(filled=False, fill_proportion=Decimal("0"))
            effective_bar, requested_price = sliced
        allowance = self._fill_allowance(instrument_id, effective_bar, quantity)
        if allowance.fillable_quantity == Decimal("0"):
            taken = self._bar_volume_budget is not None and self._bar_volume_budget.has_fills(bar)
            return FillResult(
                filled=False,
                fill_proportion=Decimal("0"),
                declined=OrderDeclineReason.BAR_VOLUME_TAKEN if taken else None,
            )

        slippage_bps = self._slippage_bps_for(instrument_id)
        slip = Decimal(str(slippage_bps / 10000))
        if quantity > 0:
            slipped_price = requested_price * (1 + slip)
        else:
            slipped_price = requested_price * (1 - slip)
        try:
            fill_price = self._payout_clamper.executable_price(
                instrument_id, requested_price, slipped_price
            )
        except BinaryPriceOutOfRangeError as exc:
            self._payout_clamper.record_decline(instrument_id, requested_price, exc)
            return PRICE_OUT_OF_DOMAIN_DECLINE
        except SlippedToPayoutBoundError as exc:
            self._payout_clamper.record_slip_decline(instrument_id, requested_price, exc)
            return PRICE_OUT_OF_DOMAIN_DECLINE

        fees = self._fee(instrument_id, allowance.fillable_quantity, fill_price, is_maker=False)
        self._record_bar_volume_consumed(bar, allowance.fillable_quantity)

        trade = Trade(
            trade_id=str(uuid.uuid4())[:8],
            instrument_id=instrument_id,
            timestamp=timestamp,
            quantity=allowance.fillable_quantity,
            price=fill_price,
            fees=fees,
            requested_price=requested_price,
            slippage_bps=Decimal(str(slippage_bps)),
            fill_proportion=Decimal("1"),
            timestamp_semantic=TimestampSemantic.BUCKET_CLOSE,
            is_maker=False,
            ordered_quantity=quantity if allowance.capped else None,
        )
        if allowance.capped:
            self._log_capped_fill(instrument_id, "market", allowance, effective_bar, timestamp)
            return FillResult(
                filled=True,
                trade=trade,
                partial=True,
                remaining_quantity=quantity - allowance.fillable_quantity,
            )
        return FillResult(filled=True, trade=trade)

    def try_fill_market_order_on_close(
        self,
        instrument_id: str,
        order_id: str,
        quantity: Decimal,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        """Fill a market order at THIS bar's CLOSE price (same-bar semantics).

        Distinct from `try_fill_market_order` (next-bar OPEN, volume-capped queued
        semantics). This is the engine's only same-bar-close fill primitive —
        it exists exclusively for `ProtectiveExitEvaluator`'s `exit_on_arm`
        branch, which needs an immediate exit the instant the trail arms,
        matching PineScript's `process_orders_on_close=true` (see this
        module's docstring). A guard test
        (`tests/v3/engine/test_execution_adapter_invariant_guards.py`) asserts
        this method has no callers outside `protective_exit.py` — filling
        against the bar that just produced the evaluating signal is a
        lookahead risk everywhere except this one documented case.
        Bounded by the bar's volume: a thin bar fills partially and the caller re-derives the
        residual next bar.
        """
        below_minimum = self._below_minimum(instrument_id, quantity, price=Decimal(str(bar.close)))
        if below_minimum is not None:
            return below_minimum
        unpriced = self._unpriced(instrument_id)
        if unpriced is not None:
            return unpriced
        allowance = self._fill_allowance(instrument_id, bar, quantity)
        if allowance.fillable_quantity == Decimal("0"):
            return FillResult(filled=False, fill_proportion=Decimal("0"))

        requested_price = Decimal(str(bar.close))
        slippage_bps = self._slippage_bps_for(instrument_id)
        slip = Decimal(str(slippage_bps / 10000))
        if quantity > 0:
            slipped_price = requested_price * (1 + slip)
        else:
            slipped_price = requested_price * (1 - slip)
        try:
            fill_price = self._payout_clamper.executable_price(
                instrument_id, requested_price, slipped_price
            )
        except BinaryPriceOutOfRangeError as exc:
            self._payout_clamper.record_decline(instrument_id, requested_price, exc)
            return PRICE_OUT_OF_DOMAIN_DECLINE
        except SlippedToPayoutBoundError as exc:
            self._payout_clamper.record_slip_decline(instrument_id, requested_price, exc)
            return PRICE_OUT_OF_DOMAIN_DECLINE

        fees = self._fee(instrument_id, allowance.fillable_quantity, fill_price, is_maker=False)
        self._record_bar_volume_consumed(bar, allowance.fillable_quantity)

        trade = Trade(
            trade_id=str(uuid.uuid4())[:8],
            instrument_id=instrument_id,
            timestamp=timestamp,
            quantity=allowance.fillable_quantity,
            price=fill_price,
            fees=fees,
            requested_price=requested_price,
            slippage_bps=Decimal(str(slippage_bps)),
            fill_proportion=Decimal("1"),
            timestamp_semantic=TimestampSemantic.BUCKET_CLOSE,
            is_maker=False,
            ordered_quantity=quantity if allowance.capped else None,
        )
        if allowance.capped:
            self._log_capped_fill(instrument_id, "market_on_close", allowance, bar, timestamp)
            return FillResult(
                filled=True,
                trade=trade,
                partial=True,
                remaining_quantity=quantity - allowance.fillable_quantity,
            )
        return FillResult(filled=True, trade=trade)

    def cancel_order(self, order_id: str) -> bool:
        """Confirm local cancellation for simulated execution."""
        return True

    def settle_held_orders(self, position_of: Callable[[str], Decimal]) -> list[SettledOrder]:
        """Simulated fills are decided at once: nothing is ever held."""
        return []

    @property
    def is_simulated(self) -> bool:
        return True

    def reconcile_at_startup(self, engine: "TradingEngine") -> None:
        """No-op: backtest/paper have no external venue state to reconcile."""
        return None

    def resolve_split_ratio(
        self,
        instrument_id: str,
        position: Optional[Position],
        bar: Bar,
    ) -> Optional[Decimal]:
        """Paper split ratio from ``bar.split_factor`` when carried and not 1.0."""
        del instrument_id, position
        factor = float(bar.split_factor)
        if not math.isfinite(factor) or factor <= 0.0 or math.isclose(factor, 1.0, rel_tol=1e-6):
            return None
        return Decimal(str(factor))

    def try_fill_limit_order(
        self,
        request: LimitFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        """Try to fill limit order against bar OHLC. ``reduce_only`` is ignored
         (see ``try_fill_market_order``).

         A bar with zero traded volume cannot fill the order at all: no trade
         occurred in that bucket, so there was no counterparty to rest against.
        The OHLC comparison below is only reached for bars that
         actually traded. The bar's volume additionally caps the filled QUANTITY:
        a request larger than the bar traded fills partially at the
         allowance, and `fill_proportion` — a price-geometry metric — is
         unaffected by that size cap.

         In our engine this bar is always Bar T+1 (next bar); we do not use
         same-bar OHLC.
        A buy fills when ``bar.low <= limit_price``, a sell when ``bar.high >= limit_price``, at the
        limit price with no slippage. :func:`limit_at_open` names the two exceptions: an order that
        waited for an opening auction gets a better open, and one that the market already accepted
        when it was sent trades at the open as a taker.
        """
        instrument_id = request.instrument_id
        quantity = request.quantity
        limit_price = request.limit_price
        below_minimum = self._below_minimum(instrument_id, quantity, price=limit_price)
        if below_minimum is not None:
            return below_minimum
        unpriced = self._unpriced(instrument_id)
        if unpriced is not None:
            return unpriced

        is_buy = quantity > 0
        is_marketable = request.is_marketable
        if is_marketable is None:
            is_marketable = (
                refuses_post_only(quantity, limit_price, bar, request.reference_bar)
                if request.post_only
                else accepted_when_sent(quantity, limit_price, request.reference_bar)
            )
        if request.post_only and is_marketable:
            return FillResult(
                filled=False,
                fill_proportion=Decimal("0"),
                declined=OrderDeclineReason.POST_ONLY_WOULD_CROSS,
            )

        allowance = self._fill_allowance(instrument_id, bar, quantity)
        if allowance.fillable_quantity == Decimal("0"):
            return FillResult(filled=False, fill_proportion=Decimal("0"))

        at_open = limit_at_open(
            quantity, limit_price, bar, request.reference_bar, is_marketable=is_marketable
        )
        if at_open is LimitAtOpen.TAKER:
            return self._fill_crossing_limit_as_taker(request, bar, allowance, timestamp)

        bar_low = Decimal(str(bar.low))
        bar_high = Decimal(str(bar.high))
        reach = price_reachability(
            bar_low, bar_high, limit_price, is_buy=is_buy, policy=self.limit_fill_policy
        )
        if not reach.reached:
            return FillResult(filled=False, fill_proportion=Decimal("0"))
        proportion_dec = reach.proportion
        price = Decimal(str(bar.open)) if at_open is LimitAtOpen.AUCTION else limit_price

        fees = self._fee(instrument_id, allowance.fillable_quantity, price, is_maker=True)
        self._record_bar_volume_consumed(bar, allowance.fillable_quantity)

        trade = Trade(
            trade_id=str(uuid.uuid4())[:8],
            instrument_id=instrument_id,
            timestamp=timestamp,
            quantity=allowance.fillable_quantity,
            price=price,
            fees=fees,
            requested_price=limit_price,
            slippage_bps=Decimal("0"),
            fill_proportion=proportion_dec,
            timestamp_semantic=TimestampSemantic.BUCKET_CLOSE,
            is_maker=True,
            ordered_quantity=quantity if allowance.capped else None,
        )
        if allowance.capped:
            self._log_capped_fill(instrument_id, "limit", allowance, bar, timestamp)
            return FillResult(
                filled=True,
                trade=trade,
                partial=True,
                remaining_quantity=quantity - allowance.fillable_quantity,
                fill_proportion=proportion_dec,
            )
        return FillResult(filled=True, trade=trade, fill_proportion=proportion_dec)

    def _fill_crossing_limit_as_taker(
        self,
        request: LimitFillRequest,
        bar: Bar,
        allowance: FillAllowance,
        timestamp: datetime,
    ) -> FillResult:
        """Fill a limit order that the market already accepted when it was sent: at the open with
        slippage, never past its limit, for the taker fee."""
        instrument_id = request.instrument_id
        quantity = request.quantity
        limit_price = request.limit_price
        bar_open = Decimal(str(bar.open))
        is_buy = quantity > 0
        slippage_bps = self._slippage_bps_for(instrument_id)
        slip = Decimal(str(slippage_bps / 10000))
        slipped_open = bar_open * (1 + slip) if is_buy else bar_open * (1 - slip)
        capped_price = min(slipped_open, limit_price) if is_buy else max(slipped_open, limit_price)
        try:
            fill_price = self._payout_clamper.executable_price(
                instrument_id, bar_open, capped_price
            )
        except BinaryPriceOutOfRangeError as exc:
            self._payout_clamper.record_decline(instrument_id, bar_open, exc)
            return PRICE_OUT_OF_DOMAIN_DECLINE
        except SlippedToPayoutBoundError as exc:
            self._payout_clamper.record_slip_decline(instrument_id, bar_open, exc)
            return PRICE_OUT_OF_DOMAIN_DECLINE
        if fill_price == slipped_open:
            applied_slippage_bps = Decimal(str(slippage_bps))
        elif bar_open > 0:
            applied_slippage_bps = (abs(fill_price - bar_open) / bar_open) * Decimal("10000")
        else:
            applied_slippage_bps = Decimal("0")
        fees = self._fee(instrument_id, allowance.fillable_quantity, fill_price, is_maker=False)
        self._record_bar_volume_consumed(bar, allowance.fillable_quantity)
        trade = Trade(
            trade_id=str(uuid.uuid4())[:8],
            instrument_id=instrument_id,
            timestamp=timestamp,
            quantity=allowance.fillable_quantity,
            price=fill_price,
            fees=fees,
            requested_price=limit_price,
            slippage_bps=applied_slippage_bps,
            fill_proportion=Decimal("1"),
            timestamp_semantic=TimestampSemantic.BUCKET_CLOSE,
            is_maker=False,
            ordered_quantity=quantity if allowance.capped else None,
        )
        if allowance.capped:
            self._log_capped_fill(instrument_id, "limit", allowance, bar, timestamp)
            return FillResult(
                filled=True,
                trade=trade,
                partial=True,
                remaining_quantity=quantity - allowance.fillable_quantity,
                fill_proportion=Decimal("1"),
            )
        return FillResult(filled=True, trade=trade, fill_proportion=Decimal("1"))

    def try_fill_stop_order(
        self,
        request: StopFillRequest,
        bar: Bar,
        timestamp: datetime,
    ) -> FillResult:
        """Try to fill a stop order against bar OHLC.

        A sell stop (negative quantity) triggers when ``bar.low <= stop_price``, a buy stop when
        ``bar.high >= stop_price``. A bar that did not trade triggers nothing: its level was
        carried forward from an earlier bucket. The bar's volume caps the exited quantity.

        - Pure stop (``limit_price is None``): always fills once triggered. It starts from the
          worse of ``stop_price`` and ``bar.open`` (a bar that opens past the stop never offered
          the stop price), slips adversely, and is clamped into ``[bar.low, bar.high]``.
        - Stop-limit: see :meth:`_try_fill_stop_limit`.
        """
        instrument_id = request.instrument_id
        quantity = request.quantity
        stop_price = request.stop_price
        below_minimum = self._below_minimum(
            instrument_id,
            quantity,
            price=request.limit_price if request.limit_price is not None else stop_price,
        )
        if below_minimum is not None:
            return below_minimum
        unpriced = self._unpriced(instrument_id)
        if unpriced is not None:
            return unpriced
        allowance = self._fill_allowance(instrument_id, bar, quantity)
        if request.limit_price is not None:
            return self._try_fill_stop_limit(
                request, request.limit_price, bar, timestamp, allowance
            )
        if allowance.fillable_quantity == Decimal("0"):
            return FillResult(filled=False, fill_proportion=Decimal("0"))

        bar_low = Decimal(str(bar.low))
        bar_high = Decimal(str(bar.high))
        bar_open = Decimal(str(bar.open))
        market_worst = self.stop_fill_model is StopFillModel.MARKET_WORST_OF_BAR
        if market_worst and (bar_low.is_nan() or bar_high.is_nan() or bar_open.is_nan()):
            # No observed prices: decline, never substitute.
            return FillResult(
                filled=False,
                fill_proportion=Decimal("0"),
                declined=OrderDeclineReason.PRICE_UNAVAILABLE,
            )

        if not stop_crossed(quantity, stop_price, bar_high if quantity > 0 else bar_low):
            return FillResult(filled=False, fill_proportion=Decimal("0"))

        if market_worst:
            # reduce-only market stop. Worst of the observed bar path:
            # a sell fills at the lowest traded price (gapping through the
            # stop if the bar opened below it), a buy at the highest.
            fill_price = min(bar_low, bar_open) if quantity < 0 else max(bar_high, bar_open)
            applied_slippage_bps = Decimal("0")
        else:
            slippage_bps = self._slippage_bps_for(instrument_id)
            slipped = _slipped_stop_start(quantity, stop_price, bar_open, slippage_bps)
            fill_price = min(max(slipped, bar_low), bar_high)
            applied_slippage_bps = Decimal(str(slippage_bps))
        return self._stop_fill(
            request, bar, timestamp, allowance, _StopPrice(fill_price, applied_slippage_bps)
        )

    def _try_fill_stop_limit(
        self,
        request: StopFillRequest,
        limit_price: Decimal,
        bar: Bar,
        timestamp: datetime,
        allowance: FillAllowance,
    ) -> FillResult:
        """Fill a stop-limit only at a price the bar shows was available after the trigger.

        On the bar that triggers it, an order whose limit still accepts the worse of the stop
        price and the open fills there, slipped but never past the limit. Otherwise the price has
        to come back to the limit. Every price of a bar that opened through the stop, or that
        starts after the trigger, is later than the trigger; of a bar that crossed the stop on its
        way, only the close is known to be. An order that does not fill reports
        ``stop_triggered`` and waits like any limit order (:func:`limit_at_open`): on a later
        bar it fills at its limit, or at a better open if the market was closed before the bar.
        """
        quantity = request.quantity
        is_buy = quantity > 0
        bar_low = Decimal(str(bar.low))
        bar_high = Decimal(str(bar.high))
        triggered_at = request.triggered_at
        waiting = FillResult(filled=False, fill_proportion=Decimal("0"), stop_triggered=True)
        if triggered_at is None:
            traded = bar.volume > 0 and not is_thin_flat_bar(bar, self.thin_bar_min_volume)
            if (
                not traded
                or allowance.fillable_quantity == 0
                or not stop_crossed(quantity, request.stop_price, bar_high if is_buy else bar_low)
            ):
                return FillResult(filled=False, fill_proportion=Decimal("0"))
        elif timestamp <= triggered_at:
            return waiting
        if allowance.fillable_quantity == Decimal("0"):
            return waiting

        bar_open = Decimal(str(bar.open))
        fill_price = limit_price
        # The price from which the order trades like a market order, when it does.
        start: Optional[Decimal] = None
        if triggered_at is None:
            rests = bar_open.is_finite() and stop_crossed(quantity, request.stop_price, bar_open)
            start = _slipped_stop_start(quantity, request.stop_price, bar_open, 0.0)
        else:
            rests = bar.timestamp >= triggered_at
            at_open = limit_at_open(
                quantity,
                limit_price,
                bar,
                request.reference_bar,
                is_marketable=request.is_marketable,
            )
            if rests and at_open is LimitAtOpen.AUCTION:
                fill_price = bar_open
            elif rests and at_open is LimitAtOpen.TAKER:
                start = bar_open
        if start is not None and ((start <= limit_price) if is_buy else (start >= limit_price)):
            slippage_bps = self._slippage_bps_for(request.instrument_id)
            slipped = _slipped_stop_start(quantity, start, start, slippage_bps)
            capped = min(slipped, limit_price) if is_buy else max(slipped, limit_price)
            applied_bps = (
                Decimal(str(slippage_bps))
                if capped == slipped
                else abs(capped - start) / start * Decimal("10000")
            )
            if triggered_at is None:
                capped = min(max(capped, bar_low), bar_high)
            return self._stop_fill(
                request, bar, timestamp, allowance, _StopPrice(capped, applied_bps)
            )

        close = Decimal(str(bar.close))
        reach = price_reachability(
            bar_low if rests else close,
            bar_high if rests else close,
            limit_price,
            is_buy=is_buy,
            policy=self.limit_fill_policy,
        )
        if not reach.reached:
            return waiting
        return self._stop_fill(
            request,
            bar,
            timestamp,
            allowance,
            _StopPrice(fill_price, Decimal("0"), reach.proportion, is_maker=rests),
        )

    def _stop_fill(
        self,
        request: StopFillRequest,
        bar: Bar,
        timestamp: datetime,
        allowance: FillAllowance,
        priced: _StopPrice,
    ) -> FillResult:
        """The fill of a triggered stop at ``priced``, for as much as the bar's volume allows."""
        instrument_id = request.instrument_id
        fees = self._fee(
            instrument_id, allowance.fillable_quantity, priced.price, is_maker=priced.is_maker
        )
        self._record_bar_volume_consumed(bar, allowance.fillable_quantity)
        trade = Trade(
            trade_id=str(uuid.uuid4())[:8],
            instrument_id=instrument_id,
            timestamp=timestamp,
            quantity=allowance.fillable_quantity,
            price=priced.price,
            fees=fees,
            requested_price=request.stop_price,
            slippage_bps=priced.slippage_bps,
            fill_proportion=priced.proportion,
            timestamp_semantic=TimestampSemantic.BUCKET_CLOSE,
            is_maker=priced.is_maker,
            ordered_quantity=request.quantity if allowance.capped else None,
        )
        if allowance.capped:
            self._log_capped_fill(instrument_id, "stop", allowance, bar, timestamp)
            return FillResult(
                filled=True,
                trade=trade,
                partial=True,
                remaining_quantity=request.quantity - allowance.fillable_quantity,
                fill_proportion=priced.proportion,
            )
        return FillResult(filled=True, trade=trade, fill_proportion=priced.proportion)

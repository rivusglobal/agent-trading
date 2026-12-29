"""China A-share Execution Policy — pre-trade market-rule enforcement.

1. T+1 settlement — shares bought on an Asia/Shanghai calendar day are not
   sellable until the next trading day. A sell may not exceed
   ``position_quantity - shares_bought_today``.
2. Buy lot size — a buy must be a positive whole multiple of 100 shares; on
   STAR (688/689) a buy is at least 200 shares, then any whole share count.
   Rounding is the sizing layer's responsibility; the policy rejects loudly.
   Sells may be any whole-share quantity up to the sellable amount (odd lots
   from corporate actions are sellable).
3. Daily price-limit bands — a LIMIT price must lie within
   ``[prev_close * (1 - band), prev_close * (1 + band)]`` where band is 10% on the
   main board, 20% for ChiNext (300/301) and STAR (688/689), and 30% for the
   Beijing Stock Exchange (.BJ: 8xxxxx, 4xxxxx, 920xxx). The band boundaries
   follow the A-share convention of rounding to 0.01 CNY. A MARKET order has no
   price to check before it is queued; at its fill bar it is limit-locked instead
   (``market_fill_lock``): no buy fills at an open at/above limit-up, no sell at
   an open at/below limit-down. Not modelled (v1): ST/*ST 5% bands and IPO
   no-limit days (they need listing-status data).
4. No shorting — the resulting position quantity may never go negative.

The policy owns a T+1 ledger reconstructed from the stream of executed
``Trade`` records it observes (``record_trade``). Because ``Position`` /
``Portfolio`` / ``Trade`` are frozen core contracts, purchase-day state cannot
live on them; the policy-owned ledger is the only place it is tracked.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date, datetime
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from enum import StrEnum
from zoneinfo import ZoneInfo

from rivus.core.contracts.portfolio import Portfolio, Trade
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.infra.errors import WrongTypeValueError

logger = logging.getLogger(__name__)

# Asia/Shanghai is the settlement calendar for both the Shanghai (.SH) and
# Shenzhen (.SZ) exchanges. T+1 purchase-day state is keyed by the Shanghai
# calendar day, never the UTC day.
SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

# A-share buy lot size: buys must be positive whole multiples of this many
# shares. Sells are exempt (odd lots from corporate actions are sellable).
BUY_LOT_SIZE = Decimal("100")

# STAR Market (688/689): a buy is at least 200 shares, then 1-share increments.
STAR_MIN_BUY_QUANTITY = Decimal("200")

# Daily price-limit bands as fractions of the previous close.
ST_PRICE_BAND = Decimal("0.05")  # ST / *ST on main board and pre-reform ChiNext
STANDARD_PRICE_BAND = Decimal("0.10")  # Main board (SSE/SZSE) and pre-reform ChiNext
WIDE_PRICE_BAND = Decimal("0.20")  # ChiNext (300/301, post-reform) and STAR (688/689)
BSE_PRICE_BAND = Decimal("0.30")  # Beijing Stock Exchange (.BJ)

# ChiNext switched from 10% (5% ST) to 20% and 5-session IPO no-limit on 2020-08-24.
CHINEXT_REFORM_DATE = date(2020, 8, 24)
# SSE/SZSE main board adopted 5-session IPO no-limit under registration reform on 2023-04-10.
MAINBOARD_REGISTRATION_REFORM_DATE = date(2023, 4, 10)
IPO_NO_LIMIT_SESSIONS = 5

# Numeric code prefixes by board.
CHINEXT_CODE_PREFIXES = ("300", "301")
STAR_CODE_PREFIXES = ("688", "689")
BSE_CODE_PREFIXES = ("8", "4", "920")
BSE_SUFFIX = "BJ"

# Price-band boundaries round to 0.01 CNY (one fen) per A-share convention.
_PRICE_QUANTUM = Decimal("0.01")
# Half-fen tolerance when comparing recovered raw prices against exchange-published limits.
DEFAULT_LIMIT_TICK_TOLERANCE = Decimal("0.004")
# Tolerance for rounding-noise recovery when mapping scaled quantities back to raw whole shares.
_LOT_QUANTITY_TOLERANCE = Decimal("1e-6")


@dataclass(frozen=True)
class AShareSessionContext:
    """Optional per-session exchange metadata for A-share execution and limit checks."""

    up_limit: Decimal | None = None
    down_limit: Decimal | None = None
    is_suspended: bool = False
    is_intraday_halt: bool = False
    is_st: bool = False
    is_ipo_no_limit: bool = False
    session_date: date | None = None
    price_scale_factor: Decimal | None = None
    require_price_scale_factor: bool = False
    limit_tick_tolerance: Decimal = DEFAULT_LIMIT_TICK_TOLERANCE

    def __post_init__(self) -> None:
        if not self.limit_tick_tolerance.is_finite() or self.limit_tick_tolerance < 0:
            raise ValueError(
                f"limit_tick_tolerance must be finite and >= 0, got {self.limit_tick_tolerance!r}"
            )
        if (self.up_limit is None) != (self.down_limit is None):
            raise ValueError(
                "up_limit and down_limit must either both be set or both be None; "
                f"got down_limit={self.down_limit!r}, up_limit={self.up_limit!r}"
            )
        if self.up_limit is not None and self.down_limit is not None:
            if not (
                self.up_limit.is_finite()
                and self.down_limit.is_finite()
                and self.down_limit > 0
                and self.down_limit <= self.up_limit
            ):
                raise ValueError(
                    "invalid exchange price limits: "
                    f"down_limit={self.down_limit!r}, up_limit={self.up_limit!r}"
                )


AShareSessionContextResolver = Callable[[str, datetime, object | None], AShareSessionContext | None]


class _SessionContextRegistry:
    """Thread-safe container holding registered A-share session context resolvers."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.entries: tuple[AShareSessionContextResolver, ...] = ()


_CONTEXT_RESOLVER_REGISTRY = _SessionContextRegistry()


def register_a_share_session_context_resolver(resolver: AShareSessionContextResolver) -> None:
    """Register a process-level resolver supplying per-session A-share execution metadata."""
    with _CONTEXT_RESOLVER_REGISTRY.lock:
        if resolver not in _CONTEXT_RESOLVER_REGISTRY.entries:
            _CONTEXT_RESOLVER_REGISTRY.entries = (*_CONTEXT_RESOLVER_REGISTRY.entries, resolver)


def unregister_a_share_session_context_resolver(resolver: AShareSessionContextResolver) -> None:
    """Remove a previously registered A-share session context resolver (idempotent)."""
    with _CONTEXT_RESOLVER_REGISTRY.lock:
        _CONTEXT_RESOLVER_REGISTRY.entries = tuple(
            existing for existing in _CONTEXT_RESOLVER_REGISTRY.entries if existing is not resolver
        )


def clear_a_share_session_context_resolvers() -> None:
    """Drop all registered A-share session context resolvers (tests)."""
    with _CONTEXT_RESOLVER_REGISTRY.lock:
        _CONTEXT_RESOLVER_REGISTRY.entries = ()


def _valid_scale_factor(factor: Decimal | None) -> Decimal | None:
    if factor is None or not factor.is_finite() or factor <= 0:
        return None
    return factor


def _resolve_scale_factor(
    session_context: AShareSessionContext | None,
) -> tuple[Decimal | None, bool]:
    if session_context is None:
        return None, True
    if session_context.require_price_scale_factor or session_context.price_scale_factor is not None:
        valid = _valid_scale_factor(session_context.price_scale_factor)
        return valid, valid is not None
    return None, True


def recover_raw_price(scaled_price: Decimal, scale_factor: Decimal | None) -> Decimal:
    """Recover raw unadjusted price as ``scaled_price / scale_factor``; fail closed if invalid."""
    if not scaled_price.is_finite():
        raise ValueError(f"scaled_price must be finite, got {scaled_price!r}")
    factor = _valid_scale_factor(scale_factor)
    if factor is None:
        raise ValueError(
            f"price scale factor must be finite and positive for raw-price recovery, "
            f"got {scale_factor!r}"
        )
    return scaled_price / factor


def _snap_near_integer_for_rounding(scaled_quantity: Decimal, factor: Decimal) -> Decimal:
    raw = scaled_quantity * factor
    nearest = raw.to_integral_value(rounding=ROUND_HALF_UP)
    if abs(raw - nearest) <= _LOT_QUANTITY_TOLERANCE and abs(nearest / factor) <= abs(
        scaled_quantity
    ):
        return nearest
    return raw


def is_star_code(instrument_id: str) -> bool:
    """True for a STAR Market (688/689) code."""
    return a_share_numeric_code(instrument_id).startswith(STAR_CODE_PREFIXES)


def is_bse_code(instrument_id: str) -> bool:
    """True for a Beijing Stock Exchange code: a ``.BJ`` suffix, or (no suffix) 8/4/920xxx."""
    feedcode = instrument_id.rsplit(":", 1)[-1]
    if "." in feedcode:
        return feedcode.rsplit(".", 1)[-1].upper() == BSE_SUFFIX
    return feedcode.startswith(BSE_CODE_PREFIXES)


def _round_raw_quantity(quantity: Decimal, instrument_id: str) -> Decimal:
    if quantity > 0:
        if is_star_code(instrument_id):
            whole = quantity.to_integral_value(rounding=ROUND_DOWN)
            return whole if whole >= STAR_MIN_BUY_QUANTITY else Decimal("0")
        return (quantity // BUY_LOT_SIZE) * BUY_LOT_SIZE
    return -((-quantity).to_integral_value(rounding=ROUND_DOWN))


def round_engine_sized_quantity(
    quantity: Decimal,
    instrument_id: str,
    *,
    session_context: AShareSessionContext | None = None,
) -> Decimal:
    """Round an engine-sized (weight/notional/score) order quantity to a legal A-share size.

    Buys round DOWN (never up, so the order stays inside every limit it was admitted under):
    to a whole multiple of :data:`BUY_LOT_SIZE`, or on STAR (688/689) to whole shares with a
    :data:`STAR_MIN_BUY_QUANTITY` minimum. Sells truncate toward zero to whole shares (the
    policy allows odd-lot sells up to the settled amount). An exact caller-chosen quantity
    (TARGET_QUANTITY) is not rounded: the policy still rejects a bad lot loudly there.
    When ``session_context`` carries a backward price scale factor, rounding runs in raw-share
    space (``raw_qty = quantity * factor``) and maps back (``raw_rounded / factor``) so notional
    and lot rules stay consistent; missing/invalid required scale factors or halts fail closed
    to ``0``.
    Returns ``0`` for a buy below the minimum.
    """
    if session_context is not None:
        if session_context.is_suspended or session_context.is_intraday_halt:
            return Decimal("0")
        factor, factor_ok = _resolve_scale_factor(session_context)
        if not factor_ok:
            return Decimal("0")
        if factor is not None:
            raw_rounded = _round_raw_quantity(
                _snap_near_integer_for_rounding(quantity, factor),
                instrument_id,
            )
            return Decimal("0") if raw_rounded == 0 else raw_rounded / factor
    return _round_raw_quantity(quantity, instrument_id)


class AShareRejectReason(StrEnum):
    """Typed rejection reasons for an A-share pre-trade check."""

    T1_NOT_SETTLED = "t1_not_settled"
    BUY_LOT_SIZE = "buy_lot_size"
    NON_WHOLE_SHARE = "non_whole_share"
    PRICE_BAND = "price_band"
    SHORT_NOT_ALLOWED = "short_not_allowed"
    ZERO_QUANTITY = "zero_quantity"
    SUSPENDED = "suspended"
    INTRADAY_HALT = "intraday_halt"
    MISSING_PRICE_SCALE = "missing_price_scale"


class AShareLimitLock(StrEnum):
    """Why a MARKET order did not fill at its fill bar (counted skip, SO-13)."""

    LIMIT_UP_BUY = "limit_up_buy"
    LIMIT_DOWN_SELL = "limit_down_sell"
    SUSPENDED = "suspended"
    INTRADAY_HALT = "intraday_halt"
    MISSING_PRICE_SCALE = "missing_price_scale"


@dataclass(frozen=True)
class AShareOrderIntent:
    """An intended order to be checked against A-share market rules.

    Quantity is signed: positive = buy, negative = sell. ``limit_price`` is
    required for LIMIT orders and ignored for MARKET orders.
    """

    instrument_id: str
    quantity: Decimal
    order_type: SignalOrderType
    limit_price: Decimal | None = None


@dataclass(frozen=True)
class ASharePolicyDecision:
    """Result of an A-share pre-trade check."""

    allowed: bool
    reason: AShareRejectReason | None
    detail: str

    @staticmethod
    def allow() -> "ASharePolicyDecision":
        return ASharePolicyDecision(allowed=True, reason=None, detail="")

    @staticmethod
    def reject(reason: AShareRejectReason, detail: str) -> "ASharePolicyDecision":
        return ASharePolicyDecision(allowed=False, reason=reason, detail=detail)


def shanghai_day(moment: datetime) -> date:
    """Return the Asia/Shanghai calendar day for a timezone-aware datetime.

    The input must be timezone-aware — a naive datetime cannot be converted to
    the Shanghai calendar day without silently assuming a zone, which the
    no-silent-defaults rule forbids.
    """
    if moment.tzinfo is None:
        raise ValueError(
            "shanghai_day requires a timezone-aware datetime; got a naive value "
            f"{moment!r}. Trade/bar timestamps must carry tzinfo."
        )
    return moment.astimezone(SHANGHAI_TZ).date()


def a_share_numeric_code(instrument_id: str) -> str:
    """Extract the 6-digit A-share numeric code from an instrument id.

    ``300750.SZ`` and ``szse:300750.SZ`` both give ``300750``.
    """
    feedcode = instrument_id.rsplit(":", 1)[-1]
    return feedcode.split(".", 1)[0]


def price_band_for(
    instrument_id: str,
    *,
    session_date: date | None = None,
    is_st: bool = False,
) -> Decimal:
    """Return the daily price-limit band fraction for an instrument code.

    Respects ST 5% on mainboard and pre-2020-08-24 ChiNext, 10% pre-reform ChiNext / mainboard,
    20% STAR and post-reform ChiNext, and 30% BSE.
    """
    if is_bse_code(instrument_id):
        return BSE_PRICE_BAND
    numeric_code = a_share_numeric_code(instrument_id)
    if numeric_code.startswith(STAR_CODE_PREFIXES):
        return WIDE_PRICE_BAND
    if numeric_code.startswith(CHINEXT_CODE_PREFIXES):
        if session_date is not None and session_date < CHINEXT_REFORM_DATE:
            return ST_PRICE_BAND if is_st else STANDARD_PRICE_BAND
        return WIDE_PRICE_BAND
    return ST_PRICE_BAND if is_st else STANDARD_PRICE_BAND


def price_band_bounds(
    instrument_id: str,
    prev_close: Decimal,
    *,
    session_date: date | None = None,
    is_st: bool = False,
) -> tuple[Decimal, Decimal]:
    """Return the (lower, upper) price-limit bounds rounded to 0.01 CNY."""
    band = price_band_for(instrument_id, session_date=session_date, is_st=is_st)
    lower = (prev_close * (Decimal("1") - band)).quantize(_PRICE_QUANTUM, rounding=ROUND_HALF_UP)
    upper = (prev_close * (Decimal("1") + band)).quantize(_PRICE_QUANTUM, rounding=ROUND_HALF_UP)
    return lower, upper


def resolve_price_band_bounds(
    instrument_id: str,
    prev_close: Decimal | None,
    *,
    session_context: AShareSessionContext | None = None,
    session_date: date | None = None,
) -> tuple[Decimal, Decimal, Decimal] | None:
    """Resolve ``(lower, upper, tick_tolerance)`` in raw CNY, or ``None`` when no limit applies.

    Returns ``None`` on explicit IPO no-limit sessions or when neither exchange limits nor a
    previous close are available.
    """
    if session_context is not None:
        if session_context.is_ipo_no_limit:
            return None
        up = session_context.up_limit
        down = session_context.down_limit
        if up is not None and down is not None:
            return down, up, session_context.limit_tick_tolerance
    if prev_close is None:
        return None
    effective_date = (
        session_context.session_date
        if (session_context is not None and session_context.session_date is not None)
        else session_date
    )
    lower, upper = price_band_bounds(
        instrument_id,
        prev_close,
        session_date=effective_date,
        is_st=session_context.is_st if session_context is not None else False,
    )
    return lower, upper, Decimal("0")


def _with_session_date(
    session_context: AShareSessionContext | None, now: datetime | None
) -> AShareSessionContext | None:
    if now is None:
        return session_context
    day = shanghai_day(now)
    if session_context is None:
        return AShareSessionContext(session_date=day)
    if session_context.session_date is None:
        return replace(session_context, session_date=day)
    return session_context


def market_fill_lock(
    instrument_id: str,
    quantity: Decimal,
    fill_price: Decimal,
    prev_close: Decimal | None,
    *,
    session_context: AShareSessionContext | None = None,
) -> AShareLimitLock | None:
    """Whether a MARKET order of ``quantity`` is blocked at ``fill_price``.

    ``None`` when the fill may proceed.
    """
    if session_context is not None:
        if session_context.is_suspended:
            return AShareLimitLock.SUSPENDED
        if session_context.is_intraday_halt:
            return AShareLimitLock.INTRADAY_HALT
    factor, factor_ok = _resolve_scale_factor(session_context)
    if not factor_ok:
        return AShareLimitLock.MISSING_PRICE_SCALE
    raw_fill = recover_raw_price(fill_price, factor) if factor is not None else fill_price
    raw_prev = (
        recover_raw_price(prev_close, factor)
        if (factor is not None and prev_close is not None)
        else prev_close
    )
    resolved = resolve_price_band_bounds(
        instrument_id,
        raw_prev,
        session_context=session_context,
    )
    if resolved is None:
        return None
    lower, upper, tick = resolved
    if quantity > 0 and raw_fill >= upper - tick:
        return AShareLimitLock.LIMIT_UP_BUY
    if quantity < 0 and raw_fill <= lower + tick:
        return AShareLimitLock.LIMIT_DOWN_SELL
    return None


class AShareExecutionPolicy:
    """Pre-trade compliance gate enforcing China A-share market rules.

    The policy is stateful: it owns a T+1 ledger mapping each instrument to the
    number of shares bought per Asia/Shanghai calendar day. ``record_trade``
    updates the ledger from executed fills; ``check`` consults it to enforce
    the T+1 sellable-quantity constraint. The ledger is the sanctioned place to
    hold purchase-day state, since the frozen ``Position``/``Trade`` contracts
    cannot carry it.
    """

    def __init__(
        self,
        *,
        session_context_resolver: AShareSessionContextResolver | None = None,
        field_store_getter: Callable[[], object | None] | None = None,
    ) -> None:
        # instrument_id -> {shanghai calendar day -> shares bought that day}
        self._buys_by_day: dict[str, dict[date, Decimal]] = {}
        # MARKET fill attempts refused as limit-locked, by reason (SO-13 counted skip). A run
        # statistic: not part of the T+1 checkpoint schema.
        self.limit_lock_skips: dict[str, int] = {}
        self._session_context_resolver = session_context_resolver
        self._field_store_getter = field_store_getter

    def resolve_session_context(
        self, instrument_id: str, now: datetime | None
    ) -> AShareSessionContext | None:
        """Resolve per-session exchange metadata via the instance or process resolver hook."""
        if now is None:
            return None
        field_store = self._field_store_getter() if self._field_store_getter is not None else None
        if self._session_context_resolver is not None:
            return self._session_context_resolver(instrument_id, now, field_store)
        for resolver in _CONTEXT_RESOLVER_REGISTRY.entries:
            ctx = resolver(instrument_id, now, field_store)
            if ctx is not None:
                return ctx
        return None

    def session_block_reason(
        self,
        instrument_id: str,
        *,
        now: datetime | None = None,
        session_context: AShareSessionContext | None = None,
    ) -> AShareRejectReason | None:
        """Return the session-level block reason (halt/suspension/missing scale), if any."""
        ctx = (
            session_context
            if session_context is not None
            else self.resolve_session_context(instrument_id, now)
        )
        if ctx is not None:
            if ctx.is_suspended:
                return AShareRejectReason.SUSPENDED
            if ctx.is_intraday_halt:
                return AShareRejectReason.INTRADAY_HALT
        _, factor_ok = _resolve_scale_factor(ctx)
        if not factor_ok:
            return AShareRejectReason.MISSING_PRICE_SCALE
        return None

    def round_sized_quantity(
        self,
        quantity: Decimal,
        instrument_id: str,
        *,
        now: datetime | None = None,
        session_context: AShareSessionContext | None = None,
    ) -> Decimal:
        """Round an engine-sized quantity using resolved per-session scale/halt metadata."""
        ctx = (
            session_context
            if session_context is not None
            else self.resolve_session_context(instrument_id, now)
        )
        return round_engine_sized_quantity(quantity, instrument_id, session_context=ctx)

    def check_market_fill(
        self,
        instrument_id: str,
        quantity: Decimal,
        fill_price: Decimal,
        prev_close: Decimal | None,
        *,
        now: datetime | None = None,
    ) -> AShareLimitLock | None:
        """Check whether a MARKET fill is blocked by halt, missing scale factor, or price limits."""
        ctx = _with_session_date(self.resolve_session_context(instrument_id, now), now)
        return market_fill_lock(
            instrument_id,
            quantity,
            fill_price,
            prev_close,
            session_context=ctx,
        )

    def record_limit_lock(
        self, instrument_id: str, order_id: str, lock: AShareLimitLock, detail: str
    ) -> None:
        """Count and log one limit-locked MARKET fill attempt (the order stays queued)."""
        self.limit_lock_skips[lock.value] = self.limit_lock_skips.get(lock.value, 0) + 1
        logger.warning(
            "a_share_market_fill_limit_locked",
            extra={
                "instrument_id": instrument_id,
                "order_id": order_id,
                "reason": lock.value,
                "detail": detail,
                "count": self.limit_lock_skips[lock.value],
            },
        )

    def record_trade(self, trade: Trade, session_day: date | None = None) -> None:
        """Update the T+1 ledger from an executed trade.

        Only buys (positive quantity) add to the purchase-day ledger; sells do
        not, and are not netted here — the sellable-quantity check reads the
        current position (which already reflects sells) minus today's buys.
        ``session_day`` is the Shanghai session the fill traded in; the engine passes it for
        simulated fills, whose timestamp is the bar CLOSE.
        """
        if trade.quantity <= 0:
            return
        day = session_day if session_day is not None else shanghai_day(trade.timestamp)
        per_day = self._buys_by_day.setdefault(trade.instrument_id, {})
        per_day[day] = per_day.get(day, Decimal("0")) + trade.quantity

    def shares_bought_on(self, instrument_id: str, day: date) -> Decimal:
        """Return shares bought for an instrument on a given Shanghai day."""
        return self._buys_by_day.get(instrument_id, {}).get(day, Decimal("0"))

    def export_checkpoint_state(self) -> dict[str, object]:
        return {
            "buys_by_day": [
                {
                    "instrument_id": instrument_id,
                    "day": day.isoformat(),
                    "quantity": str(quantity),
                }
                for instrument_id, per_day in sorted(self._buys_by_day.items())
                for day, quantity in sorted(per_day.items())
            ]
        }

    def restore_checkpoint_state(self, state: dict[str, object]) -> None:
        if set(state) != {"buys_by_day"} or not isinstance(state["buys_by_day"], list):
            raise ValueError("AShareExecutionPolicy checkpoint fields do not match schema")
        restored: dict[str, dict[date, Decimal]] = {}
        for row in state["buys_by_day"]:
            if not isinstance(row, dict) or set(row) != {"instrument_id", "day", "quantity"}:
                raise ValueError("invalid AShareExecutionPolicy checkpoint row")
            instrument_id = row["instrument_id"]
            if not isinstance(instrument_id, str):
                raise WrongTypeValueError("invalid AShareExecutionPolicy instrument_id")
            restored.setdefault(instrument_id, {})[date.fromisoformat(str(row["day"]))] = Decimal(
                str(row["quantity"])
            )
        self._buys_by_day = restored

    def check(
        self,
        intent: AShareOrderIntent,
        portfolio: Portfolio,
        prev_close: Decimal,
        now: datetime,
        *,
        session_context: AShareSessionContext | None = None,
    ) -> ASharePolicyDecision:
        """Check an intended order against all A-share market rules.

        Returns an Allow decision if every rule passes, otherwise the first
        violated rule as a typed Reject decision. Every Reject is logged with
        structured context so skipped orders are auditable.
        """
        if intent.quantity == 0:
            return self._reject(
                intent,
                AShareRejectReason.ZERO_QUANTITY,
                "order quantity is zero",
            )

        ctx = (
            session_context
            if session_context is not None
            else self.resolve_session_context(intent.instrument_id, now)
        )
        if ctx is not None:
            if ctx.is_suspended:
                return self._reject(
                    intent,
                    AShareRejectReason.SUSPENDED,
                    f"{intent.instrument_id} is suspended for this session",
                )
            if ctx.is_intraday_halt:
                return self._reject(
                    intent,
                    AShareRejectReason.INTRADAY_HALT,
                    f"{intent.instrument_id} has an intraday halt for this session",
                )
        factor, factor_ok = _resolve_scale_factor(ctx)
        if not factor_ok:
            return self._reject(
                intent,
                AShareRejectReason.MISSING_PRICE_SCALE,
                f"{intent.instrument_id} is missing a valid positive adjustment factor",
            )

        ctx_with_day = _with_session_date(ctx, now)
        if intent.quantity > 0:
            decision = self._check_buy(intent, prev_close, ctx_with_day)
        else:
            decision = self._check_sell(intent, portfolio, prev_close, now, ctx_with_day)

        return decision

    def _check_buy(
        self,
        intent: AShareOrderIntent,
        prev_close: Decimal,
        session_context: AShareSessionContext | None,
    ) -> ASharePolicyDecision:
        """Enforce buy lot size and the price band (rules 2 and 3)."""
        scale_factor, _ = _resolve_scale_factor(session_context)
        quantity = (
            _snap_near_integer_for_rounding(intent.quantity, scale_factor)
            if scale_factor is not None
            else intent.quantity
        )
        if is_star_code(intent.instrument_id):
            if quantity != quantity.to_integral_value() or quantity < STAR_MIN_BUY_QUANTITY:
                return self._reject(
                    intent,
                    AShareRejectReason.BUY_LOT_SIZE,
                    f"STAR buy quantity {quantity} is not a whole number of at least "
                    f"{STAR_MIN_BUY_QUANTITY} shares",
                )
        elif quantity != quantity.to_integral_value() or quantity % BUY_LOT_SIZE != 0:
            return self._reject(
                intent,
                AShareRejectReason.BUY_LOT_SIZE,
                f"buy quantity {quantity} is not a positive multiple of {BUY_LOT_SIZE}",
            )

        band_decision = self._check_price_band(intent, prev_close, session_context)
        if not band_decision.allowed:
            return band_decision

        return ASharePolicyDecision.allow()

    def _check_sell(
        self,
        intent: AShareOrderIntent,
        portfolio: Portfolio,
        prev_close: Decimal,
        now: datetime,
        session_context: AShareSessionContext | None,
    ) -> ASharePolicyDecision:
        """Enforce whole-share sells, T+1 settlement, no shorting, and limit bands.

        Rules 1 and 4 are enforced by a single sellable-quantity bound:
        ``sellable = position_quantity - shares_bought_today``. A sell whose
        magnitude exceeds ``sellable`` either would settle T+1 shares early
        (T1_NOT_SETTLED, when the position covers it) or would drive the
        position negative (SHORT_NOT_ALLOWED, when it does not).
        """
        scale_factor, _ = _resolve_scale_factor(session_context)
        sell_qty = -intent.quantity  # positive magnitude in engine units
        raw_sell_qty = (
            _snap_near_integer_for_rounding(sell_qty, scale_factor)
            if scale_factor is not None
            else sell_qty
        )
        if raw_sell_qty != raw_sell_qty.to_integral_value():
            return self._reject(
                intent,
                AShareRejectReason.NON_WHOLE_SHARE,
                f"sell quantity {raw_sell_qty} is not a whole number of shares",
            )

        position = portfolio.get_position(intent.instrument_id)
        position_qty = position.quantity if position is not None else Decimal("0")

        if sell_qty > position_qty:
            return self._reject(
                intent,
                AShareRejectReason.SHORT_NOT_ALLOWED,
                f"sell of {sell_qty} exceeds position {position_qty} "
                f"(would produce a short position)",
            )

        bought_today = self.shares_bought_on(intent.instrument_id, shanghai_day(now))
        sellable = position_qty - bought_today
        if sell_qty > sellable:
            return self._reject(
                intent,
                AShareRejectReason.T1_NOT_SETTLED,
                f"sell of {sell_qty} exceeds T+1-settled sellable {sellable} "
                f"(position {position_qty} minus {bought_today} bought today)",
            )

        if session_context is not None and intent.order_type is SignalOrderType.LIMIT:
            band_decision = self._check_price_band(intent, prev_close, session_context)
            if not band_decision.allowed:
                return band_decision

        return ASharePolicyDecision.allow()

    def _check_price_band(
        self,
        intent: AShareOrderIntent,
        prev_close: Decimal,
        session_context: AShareSessionContext | None,
    ) -> ASharePolicyDecision:
        """Enforce the daily price-limit band for LIMIT orders (rule 3).

        A MARKET order has no price yet, so it is not band-checked here: it is
        limit-locked at its fill bar instead (``market_fill_lock``, counted skip).
        """
        if intent.order_type is SignalOrderType.MARKET:
            return ASharePolicyDecision.allow()

        if intent.limit_price is None:
            raise ValueError(
                "AShareOrderIntent with order_type=LIMIT requires a limit_price; "
                f"got None for {intent.instrument_id}"
            )

        scale_factor, _ = _resolve_scale_factor(session_context)
        raw_limit = (
            recover_raw_price(intent.limit_price, scale_factor)
            if scale_factor is not None
            else intent.limit_price
        )
        raw_prev = (
            recover_raw_price(prev_close, scale_factor) if scale_factor is not None else prev_close
        )
        resolved = resolve_price_band_bounds(
            intent.instrument_id,
            raw_prev,
            session_context=session_context,
        )
        if resolved is None:
            return ASharePolicyDecision.allow()
        lower, upper, tick = resolved
        if raw_limit < lower - tick or raw_limit > upper + tick:
            return self._reject(
                intent,
                AShareRejectReason.PRICE_BAND,
                f"limit price {raw_limit} outside band [{lower}, {upper}] (prev_close {raw_prev})",
            )

        return ASharePolicyDecision.allow()

    def _reject(
        self,
        intent: AShareOrderIntent,
        reason: AShareRejectReason,
        detail: str,
    ) -> ASharePolicyDecision:
        """Build a Reject decision and emit a structured rejection log."""
        logger.info(
            "a_share_policy_rejected",
            extra={
                "instrument_id": intent.instrument_id,
                "quantity": str(intent.quantity),
                "order_type": intent.order_type.value,
                "limit_price": (
                    str(intent.limit_price) if intent.limit_price is not None else None
                ),
                "reason": reason.value,
                "detail": detail,
            },
        )
        return ASharePolicyDecision.reject(reason, detail)

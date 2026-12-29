"""Pre-trade admission limits: the exposure an order may add to a book.

Platform ceilings (live only): a backtest or paper run may use any valid limits, for example a
permissive 1,000,000x gross book to study a strategy, but a live engine must not inherit them.
``PLATFORM_LIVE_MAX_GROSS_LEVERAGE`` is the largest ``max_gross_leverage`` a live run may use
(2x equity) and ``PLATFORM_LIVE_ALLOWED_COLLATERAL`` the only collateral mode (fully collateralized:
every increase is paid in cash, cash never negative; ``margin`` is refused). The ceilings are
enforced at the promote / live-launch boundary and in ``RivusConfig.validate`` for
``mode == "live"`` through ``live_limits_ceiling_refusal``, which returns a typed
``LimitCeilingRefusal`` naming the limit. Raising a ceiling is a code change that needs a risk
review; no config key overrides it. The
module refuses attribute stores once the process entry froze it
(``rivus.entry.compose.compose``, ``read_only_module``):
hardening against tenant
code imported in the same process, not a boundary.
"""

from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Mapping, Optional

from rivus.core.infra.errors import WrongTypeValueError
from rivus.core.infra.storage.block_field import enum_value
from rivus.core.infra.wire_adapter import JsonObject
from rivus.core.trading.engine.collateral_mode import CollateralMode
from rivus.core.trading.engine.constant import DEFAULT_CASH_FLOOR, DEFAULT_MAX_GROSS_LEVERAGE


@dataclass(frozen=True)
class PreTradeLimits:
    """Hard bounds on the exposure-increasing part of an order.

    ``max_gross_leverage``: gross (sum of |market value| plus in-flight MARKET
    notional) as a multiple of decision-time equity; 1 means 100%.
    ``instrument_cost_cap_pct``: an instrument's cost basis (quantity x average
    entry price plus in-flight notional at sizing price) as a fraction of
    decision-time equity; None means no per-instrument cap.
    ``cash_floor``: absolute quote-currency cash that must remain after an order
    and its estimated fees (FULLY_COLLATERALIZED only).
    ``instrument_loss_bound_pct``: opt-in (None = off, the default). An increase to a
    same-side position is refused while its unrealised loss, ``(mark - average entry) x
    settled quantity`` below zero, exceeds this fraction of decision-time equity; 0 means
    "never add to a loser". Reductions, adds to a winner and the opening leg of a sign flip
    are unaffected (capability: averaging down under TARGET_WEIGHT re-sizing). It sees the
    settled position only: same-side in-flight orders are not counted as part of the loss.
    ``allow_short``: whether opening or increasing a short position is permitted (default
    True; omitted from ``to_dict()`` when True so existing stored hashes stay byte-identical).
    When False, the short-opening leg of any sell order is clipped to zero (so a long-to-short
    flip closes the long to flat, and a fresh short from flat is suppressed).

    Clipping is order-dependent within a step: legs are admitted against the book as it
    stands, MARKET reductions first and then in signal order, so a step's exits free gross
    room before its entries are admitted and an earlier entry can use room a later one
    would have shared. The order is deterministic.

    Fill-time guard (FULLY_COLLATERALIZED, simulated fills): a fill that reduces
    an existing position is never rejected, but a sign-flipping fill cannot be
    split into its closing and opening legs at fill time, so it stays subject to
    the cash guard. Residual risk: a flip priced up between sizing and fill may
    be refused whole.
    In-flight LIMIT entries elsewhere count for admission only, not sizing.
    """

    max_gross_leverage: Decimal
    instrument_cost_cap_pct: Optional[Decimal]
    cash_floor: Decimal
    collateral: CollateralMode
    instrument_loss_bound_pct: Optional[Decimal] = None
    allow_short: bool = True
    # The loss limits the engine acts on (``loss_guard_steps``): fractions, None = off.
    max_trade_loss_pct: Optional[Decimal] = None
    max_overall_loss_pct: Optional[Decimal] = None
    max_daily_loss_pct: Optional[Decimal] = None

    def __post_init__(self) -> None:
        # Infinity would silently disable a limit while the run still stamps
        # ``limits_enforced: true``; NaN would raise mid-run. Reject both up front.
        for name in ("max_gross_leverage", "cash_floor"):
            if not getattr(self, name).is_finite():
                raise ValueError(f"{name} must be finite, got {getattr(self, name)}")
        cap = self.instrument_cost_cap_pct
        if cap is not None and not cap.is_finite():
            raise ValueError(f"instrument_cost_cap_pct must be finite, got {cap}")
        if self.max_gross_leverage <= 0:
            raise ValueError(f"max_gross_leverage must be > 0, got {self.max_gross_leverage}")
        if self.instrument_cost_cap_pct is not None and self.instrument_cost_cap_pct <= 0:
            raise ValueError(
                f"instrument_cost_cap_pct must be > 0 or None, got {self.instrument_cost_cap_pct}"
            )
        if self.cash_floor < 0:
            raise ValueError(f"cash_floor must be >= 0, got {self.cash_floor}")
        bound = self.instrument_loss_bound_pct
        if bound is not None and (not bound.is_finite() or bound < 0):
            raise ValueError(
                f"instrument_loss_bound_pct must be finite and >= 0 or None, got {bound}"
            )
        if type(self.allow_short) is not bool:
            raise ValueError(f"allow_short must be a bool, got {self.allow_short!r}")
        for name in LOSS_LIMIT_KEYS:
            loss = getattr(self, name)
            if loss is not None and (not loss.is_finite() or not 0 < loss <= 1):
                raise ValueError(
                    f"{name} must be a fraction above 0 and at most 1, or None, got {loss}"
                )

    def to_dict(self) -> JsonObject:
        cap = self.instrument_cost_cap_pct
        data: JsonObject = {
            "max_gross_leverage": str(self.max_gross_leverage),
            "instrument_cost_cap_pct": None if cap is None else str(cap),
            "cash_floor": str(self.cash_floor),
            "collateral": self.collateral.value,
        }
        if self.instrument_loss_bound_pct is not None:  # off: the stamped dict is unchanged
            data["instrument_loss_bound_pct"] = str(self.instrument_loss_bound_pct)
        if not self.allow_short:  # True is default: stamped dict stays byte-identical
            data["allow_short"] = False
        for name in LOSS_LIMIT_KEYS:
            loss = getattr(self, name)
            if loss is not None:
                data[name] = str(loss)
        return data


LOSS_LIMIT_KEYS = ("max_trade_loss_pct", "max_overall_loss_pct", "max_daily_loss_pct")

PLATFORM_LIVE_MAX_GROSS_LEVERAGE = Decimal("2")
PLATFORM_LIVE_ALLOWED_COLLATERAL = CollateralMode.FULLY_COLLATERALIZED


@dataclass(frozen=True)
class LimitCeilingRefusal:
    """A user-supplied limit above a platform ceiling: which limit, its value, the ceiling."""

    limit: str
    value: str
    ceiling: str

    @property
    def message(self) -> str:
        return f"limits.{self.limit}={self.value} is above the platform live ceiling {self.ceiling}"


def live_limits_ceiling_refusal(limits: PreTradeLimits) -> Optional[LimitCeilingRefusal]:
    """The first platform live-ceiling breach in ``limits`` (gross leverage, then collateral),
    or None. Deterministic: the same limits always name the same limit."""
    if limits.max_gross_leverage > PLATFORM_LIVE_MAX_GROSS_LEVERAGE:
        return LimitCeilingRefusal(
            "max_gross_leverage",
            format(limits.max_gross_leverage, "g")[:32],
            str(PLATFORM_LIVE_MAX_GROSS_LEVERAGE),
        )
    if limits.collateral is not PLATFORM_LIVE_ALLOWED_COLLATERAL:
        return LimitCeilingRefusal(
            "collateral", limits.collateral.value, PLATFORM_LIVE_ALLOWED_COLLATERAL.value
        )
    return None


def default_pre_trade_limits() -> PreTradeLimits:
    """The limits every run gets unless it sets its own; there is no unbounded default."""
    return PreTradeLimits(
        max_gross_leverage=DEFAULT_MAX_GROSS_LEVERAGE,
        instrument_cost_cap_pct=None,
        cash_floor=DEFAULT_CASH_FLOOR,
        collateral=CollateralMode.FULLY_COLLATERALIZED,
    )


def pre_trade_limits_for_leverage(leverage: Decimal, *, allow_short: bool = True) -> PreTradeLimits:
    """The run's limits for a strategy spec's ``risk.leverage`` (the single source of
    ``max_gross_leverage``) and optional ``allow_short``. Everything else keeps the always-on
    default: cash floor 0, fully collateralized, no per-instrument cap. Fully collateralized
    means leverage above 1 never lends cash; it only raises the gross ceiling a book may reach.
    Research evidence must be shippable to live, so the value is capped at the platform live
    ceiling; every bad input raises one ``ValueError``."""
    if type(leverage) is not Decimal:
        raise WrongTypeValueError(f"risk.leverage must be a Decimal, got {type(leverage).__name__}")
    if type(allow_short) is not bool:
        raise WrongTypeValueError(f"allow_short must be a bool, got {type(allow_short).__name__}")
    if not leverage.is_finite():
        raise ValueError(f"risk.leverage must be finite, got {leverage}")
    if leverage < DEFAULT_MAX_GROSS_LEVERAGE:
        raise ValueError(f"risk.leverage must be >= {DEFAULT_MAX_GROSS_LEVERAGE}, got {leverage}")
    if leverage > PLATFORM_LIVE_MAX_GROSS_LEVERAGE:
        raise ValueError(
            f"risk.leverage must be <= {PLATFORM_LIVE_MAX_GROSS_LEVERAGE} "
            f"(the platform live ceiling), got {leverage}"
        )
    return replace(default_pre_trade_limits(), max_gross_leverage=leverage, allow_short=allow_short)


_LIMITS_KEYS = frozenset(
    {
        "max_gross_leverage",
        "instrument_cost_cap_pct",
        "cash_floor",
        "collateral",
        "instrument_loss_bound_pct",
        "allow_short",
        *LOSS_LIMIT_KEYS,
    }
)


def pre_trade_limits_from_dict(
    data: Mapping[str, object],
) -> PreTradeLimits:  # dict coercion boundary
    """Reconstruct ``PreTradeLimits`` at the config boundary; every key but
    ``instrument_loss_bound_pct`` and ``allow_short`` is required and
    malformed input raises (``ValueError``/``KeyError``), never defaults."""
    unknown = set(data) - _LIMITS_KEYS
    if unknown:
        raise ValueError(f"unknown limits keys: {sorted(unknown)}")
    cap = data["instrument_cost_cap_pct"]
    allow_short = True
    if "allow_short" in data:
        raw_allow_short = data["allow_short"]
        if type(raw_allow_short) is not bool:
            raise ValueError(f"allow_short must be a bool, got {raw_allow_short!r}")
        allow_short = raw_allow_short
    return PreTradeLimits(
        max_gross_leverage=Decimal(str(data["max_gross_leverage"])),
        instrument_cost_cap_pct=None if cap is None else Decimal(str(cap)),
        cash_floor=Decimal(str(data["cash_floor"])),
        collateral=enum_value(CollateralMode)(data["collateral"]),
        # Optional keys: configs stored before they existed stay valid and unchanged.
        instrument_loss_bound_pct=(
            None
            if data.get("instrument_loss_bound_pct") is None
            else Decimal(str(data["instrument_loss_bound_pct"]))
        ),
        allow_short=allow_short,
        max_trade_loss_pct=_optional_decimal(data, "max_trade_loss_pct"),
        max_overall_loss_pct=_optional_decimal(data, "max_overall_loss_pct"),
        max_daily_loss_pct=_optional_decimal(data, "max_daily_loss_pct"),
    )


def _optional_decimal(data: Mapping[str, object], key: str) -> Optional[Decimal]:
    value = data.get(key)
    return None if value is None else Decimal(str(value))

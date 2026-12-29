"""Shared, pure portfolio-constraint resolver (clamp-and-warn policy).

* A LIMIT breach is clamped to the limit and recorded as a
  :class:`ConstraintAdjustment`; the run carries on. Never silent.
* Integrity problems (non-positive gross, empty book, ``turnover_cap <= 0``,
  neutrality without both legs) stay errors, raised as :class:`ConstraintError`
  with the message ``<CODE>: <field> = <value> is not allowed (allowed: <range>).
  <why>. Fix: <action>.``
Stdlib only, so the vendored wheel closure can carry it.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, replace
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Protocol, runtime_checkable

from rivus.core.infra.numeric_coerce import to_int

logger = logging.getLogger(__name__)

#: A clamp that removes more than this share of requested exposure needs an
#: explicit acknowledgement before a paper/live launch.
ACK_REDUCTION_FRACTION = Decimal("0.10")
_GROSS_QUANTUM = Decimal("1e-12")
_REASON_QUANTUM = Decimal("1e-6")
ERROR_CODE = "CONSTRAINT_VIOLATION"

ZERO = Decimal("0")


def _fmt(value: object) -> str:
    """Plain, noise-free text for a number shown to the user (0.4, not 0.400000000000)."""
    if isinstance(value, Decimal):
        return format(value.normalize(), "f")
    return str(value)


class AdjustmentLayer(StrEnum):
    SPEC_BOUNDARY = "spec_boundary"
    CONSTRUCTOR = "constructor"
    ENGINE = "engine"


class AdjustmentSeverity(StrEnum):
    INFO = "info"
    ADVISORY = "advisory"
    WARN = "warn"


@dataclass(frozen=True)
class ConstraintAdjustment:
    """One limit that was clamped: what was asked, what was applied, and why."""

    code: str
    constraint: str
    requested: str
    applied: str
    reason: str
    layer: AdjustmentLayer
    severity: AdjustmentSeverity = AdjustmentSeverity.WARN
    requires_ack: bool = False
    count: int = 1

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "constraint": self.constraint,
            "requested": self.requested,
            "applied": self.applied,
            "reason": self.reason,
            "layer": self.layer.value,
            "severity": self.severity.value,
            "requires_ack": self.requires_ack,
            "count": self.count,
        }

    @classmethod
    def from_dict(cls, doc: dict[str, object]) -> ConstraintAdjustment:
        return cls(
            code=str(doc["code"]),
            constraint=str(doc["constraint"]),
            requested=str(doc["requested"]),
            applied=str(doc["applied"]),
            reason=str(doc["reason"]),
            layer=AdjustmentLayer(str(doc["layer"])),
            severity=AdjustmentSeverity(str(doc["severity"])),
            requires_ack=bool(doc.get("requires_ack", False)),
            count=to_int(doc.get("count", 1)),
        )


class ConstraintError(ValueError):
    """A constraint violation that cannot be clamped safely."""

    def __init__(self, field: str, value: object, allowed: str, why: str, fix: str) -> None:
        self.field = field
        self.value = value
        self.allowed = allowed
        self.why = why
        self.fix = fix
        super().__init__(f"{ERROR_CODE}: {self.detail()}")

    def detail(self) -> str:
        """The message without the leading code (callers add their own code)."""
        return (
            f"{self.field} = {self.value} is not allowed (allowed: {self.allowed}). "
            f"{self.why}. Fix: {self.fix}."
        )


def merge_adjustments(
    existing: dict[tuple[str, str], ConstraintAdjustment], new: ConstraintAdjustment
) -> None:
    """Fold ``new`` into ``existing`` keyed by (code, constraint)."""
    key = (new.code, new.constraint)
    old = existing.get(key)
    if old is None:
        existing[key] = new
        return
    worse = _cut(new) > _cut(old)
    base = new if worse else old
    existing[key] = replace(
        base,
        count=old.count + new.count,
        requires_ack=old.requires_ack or new.requires_ack,
    )


#: Consecutive bars a constructor may hold its last book on an infeasible bar (D3).
HOLD_LIMIT = 3
LEG_COUNT_CODE = "CLAMP_LEG_COUNT"
WEIGHT_UNIT_CODE = "CLAMP_WEIGHT_TO_UNIT"
HOLD_CODE = "HOLD_LAST_BOOK"


def fit_legs_to_universe(n_long: int, n_short: int, available: int) -> tuple[int, int] | None:
    """Leg counts that fit ``available`` instruments, keeping the long/short proportion.

    ``None`` when the universe cannot carry the book's shape (a two-sided book needs
    at least 2 names, any book at least 1): the caller holds its last book instead.
    """
    needed = n_long + n_short
    if available >= needed:
        return n_long, n_short
    if available < 1 or (n_long and n_short and available < 2):
        return None
    if not n_short:
        return available, 0
    if not n_long:
        return 0, available
    fit_long = max(1, min(n_long, -(-available * n_long // needed)))
    fit_short = min(n_short, available - fit_long)
    if fit_short < 1:
        fit_long, fit_short = available - 1, 1
    return fit_long, fit_short


def leg_count_adjustment(
    requested: tuple[int, int], applied: tuple[int, int], available: int, layer: AdjustmentLayer
) -> ConstraintAdjustment:
    return ConstraintAdjustment(
        code=LEG_COUNT_CODE,
        constraint="portfolio.n_long + portfolio.n_short",
        requested=f"{requested[0]}+{requested[1]}",
        applied=f"{applied[0]}+{applied[1]}",
        reason=f"only {available} instruments are usable this bar; legs shrunk in proportion",
        layer=layer,
    )


def weight_unit_adjustment(
    requested: object, applied: object, layer: AdjustmentLayer
) -> ConstraintAdjustment:
    return ConstraintAdjustment(
        code=WEIGHT_UNIT_CODE,
        constraint="target_weight",
        requested=_fmt(requested),
        applied=_fmt(applied),
        reason="a target weight beyond |w| <= 1 is not admissible; projected onto the bound "
        "(gross_exposure is too large for the number of legs)",
        layer=layer,
        requires_ack=_cut_fraction(requested, applied) > ACK_REDUCTION_FRACTION,
    )


def _cut_fraction(requested: object, applied: object) -> Decimal:
    req = abs(Decimal(str(requested)))
    return (req - abs(Decimal(str(applied)))) / req


class BookHold:
    """Ride out a transient infeasible bar on the last book; error after ``HOLD_LIMIT`` in a row.

    Call ``ok(book)`` after every feasible bar to reset the streak. A bar whose scores give no
    signal is not a failure: ``hold_without_signal`` leaves the streak alone.
    """

    def __init__(self) -> None:
        self._streak = 0
        self._without_signal = False
        self._last: list = []

    def ok(self, book: Iterable) -> None:
        self._streak = 0
        self._without_signal = False
        self._last = list(book)

    def hold(
        self,
        adjustments: dict[tuple[str, str], ConstraintAdjustment],
        *,
        constraint: str,
        reason: str,
        fix: str,
        layer: AdjustmentLayer = AdjustmentLayer.CONSTRUCTOR,
    ) -> list:
        self._streak += 1
        if self._streak > HOLD_LIMIT:
            raise ConstraintError(
                constraint,
                f"{self._streak} consecutive infeasible bars",
                f"at most {HOLD_LIMIT} in a row",
                f"{reason}; the strategy already held the last book {HOLD_LIMIT} bars",
                fix,
            )
        return self._keep_last(adjustments, constraint, reason, layer)

    def hold_without_signal(
        self, adjustments: dict[tuple[str, str], ConstraintAdjustment], reason: str
    ) -> list:
        if not self._without_signal:
            logger.warning("book_held_without_signal", extra={"reason": reason})
        self._without_signal = True
        return self._keep_last(
            adjustments, "construction.signal", reason, AdjustmentLayer.CONSTRUCTOR
        )

    def _keep_last(
        self,
        adjustments: dict[tuple[str, str], ConstraintAdjustment],
        constraint: str,
        reason: str,
        layer: AdjustmentLayer,
    ) -> list:
        merge_adjustments(
            adjustments,
            ConstraintAdjustment(
                code=HOLD_CODE,
                constraint=constraint,
                requested="new book",
                applied="last book held",
                reason=reason,
                layer=layer,
            ),
        )
        return list(self._last)


def _cut(adj: ConstraintAdjustment) -> Decimal:
    try:
        return abs(Decimal(adj.requested) - Decimal(adj.applied))
    except ArithmeticError:
        return ZERO


RISK_ADVISORY_CODE = "ADVISORY_RISK_NOT_ENFORCED"


def risk_advisories(
    *,
    max_drawdown_pct: Decimal | None = None,
    per_trade_loss_pct: Decimal | None = None,
    leverage: Decimal | None = None,
) -> tuple[ConstraintAdjustment, ...]:
    """Typed notice that ``spec.risk`` limits are not enforced at runtime.

    Pass only limits the user stated.
    """
    return tuple(
        ConstraintAdjustment(
            code=RISK_ADVISORY_CODE,
            constraint=f"risk.{name}",
            requested=_fmt(value),
            applied="not enforced",
            reason=(
                f"risk.{name} is recorded for the strategy author; not enforced at runtime "
                "(backtest, paper and live have no engine risk limits)"
            ),
            layer=AdjustmentLayer.SPEC_BOUNDARY,
            severity=AdjustmentSeverity.ADVISORY,
        )
        for name, value in (
            ("max_drawdown_pct", max_drawdown_pct),
            ("per_trade_loss_pct", per_trade_loss_pct),
            ("leverage", leverage),
        )
        if value is not None  # an unstated limit has nothing to disclaim
    )


@dataclass(frozen=True)
class ResolvedPortfolio:
    n_long: int
    n_short: int
    gross_exposure: Decimal
    net_exposure: Decimal | None
    max_weight: Decimal | None
    turnover_cap: Decimal | None
    no_trade_band: Decimal | None
    adjustments: tuple[ConstraintAdjustment, ...]


@dataclass(frozen=True)
class PortfolioLimitsInput:
    """The requested portfolio limits ``resolve_portfolio`` validates and clamps."""

    n_long: int
    n_short: int
    gross_exposure: Decimal
    net_exposure: Decimal | None = None
    max_weight: Decimal | None = None
    turnover_cap: Decimal | None = None
    no_trade_band: Decimal | None = None
    neutral: bool = False
    breadth_is_minimum: bool = False


class _AdjustmentLog:
    """The clamps one resolution applied, stamped with its layer."""

    def __init__(self, layer: AdjustmentLayer) -> None:
        self.layer = layer
        self.rows: list[ConstraintAdjustment] = []

    def clamp(
        self,
        kind: tuple[str, str],
        change: tuple[object, object],
        reason: str,
        *,
        requires_ack: bool = False,
    ) -> None:
        self.rows.append(
            ConstraintAdjustment(
                code=kind[0],
                constraint=kind[1],
                requested=_fmt(change[0]),
                applied=_fmt(change[1]),
                reason=reason,
                layer=self.layer,
                requires_ack=requires_ack,
            )
        )


def _check_portfolio_limits(limits: PortfolioLimitsInput) -> None:
    """The hard rules: none of these can be clamped into a meaningful book."""
    n_long = limits.n_long
    n_short = limits.n_short
    gross_exposure = limits.gross_exposure
    turnover_cap = limits.turnover_cap
    max_weight = limits.max_weight
    breadth_is_minimum = limits.breadth_is_minimum
    if n_long < 0:
        raise ConstraintError(
            "portfolio.n_long", n_long, ">= 0", "a leg count cannot be negative", "set n_long >= 0"
        )
    if n_short < 0:
        raise ConstraintError(
            "portfolio.n_short",
            n_short,
            ">= 0",
            "a leg count cannot be negative",
            "set n_short >= 0",
        )
    if breadth_is_minimum and n_short != 0:
        raise ConstraintError(
            "portfolio.n_short",
            n_short,
            "0 when n_long is a minimum breadth",
            "a minimum-breadth book (n_long = floor on names held) is long-only",
            "set n_short to 0",
        )
    if n_long + n_short < 1:
        raise ConstraintError(
            "portfolio.n_long + portfolio.n_short",
            n_long + n_short,
            ">= 1",
            "an empty book holds nothing",
            "set n_long or n_short to at least 1",
        )
    if gross_exposure <= 0:
        raise ConstraintError(
            "portfolio.gross_exposure",
            gross_exposure,
            "> 0",
            "a book with no gross exposure holds nothing",
            "set gross_exposure to a positive value such as 1.0",
        )
    if turnover_cap is not None and turnover_cap <= 0:
        raise ConstraintError(
            "portfolio.turnover_cap",
            turnover_cap,
            "(0, 1]",
            "0 freezes the book at its current holdings forever",
            "set turnover_cap to e.g. 0.25, or omit it for no cap",
        )
    if max_weight is not None and max_weight <= 0:
        raise ConstraintError(
            "portfolio.max_weight",
            max_weight,
            "(0, 1]",
            "no position could be held",
            "set max_weight to e.g. 0.2",
        )


def _resolve_net(
    limits: PortfolioLimitsInput, gross: Decimal, log: _AdjustmentLog
) -> Decimal | None:
    """``net_exposure`` clamped to the book mode (neutral, long-only, short-only) and gross."""
    n_long = limits.n_long
    n_short = limits.n_short
    net = limits.net_exposure
    clamp = log.clamp
    if limits.neutral:
        if n_long == 0 or n_short == 0:
            raise ConstraintError(
                "construction.neutrality",
                f"n_long={n_long}, n_short={n_short}",
                "n_long > 0 and n_short > 0",
                "a neutral book needs both a long and a short leg",
                "set both n_long and n_short to at least 1, or set neutrality to none",
            )
        if net is not None and net != 0:
            clamp(
                ("CLAMP_NET_TO_MODE", "portfolio.net_exposure"),
                (net, 0),
                "neutrality requires net_exposure == 0",
            )
        net = ZERO
    elif net is not None:
        if abs(net) > gross:
            target = gross if net > 0 else -gross
            clamp(
                ("CLAMP_NET_TO_GROSS", "portfolio.net_exposure"),
                (net, target),
                f"|net_exposure| cannot exceed gross_exposure ({gross})",
            )
            net = target
        if n_short == 0 and net != gross:
            clamp(
                ("CLAMP_NET_TO_MODE", "portfolio.net_exposure"),
                (net, gross),
                "a long-only book (n_short = 0) has net_exposure == gross_exposure",
            )
            net = gross
        if n_long == 0 and net != -gross:
            clamp(
                ("CLAMP_NET_TO_MODE", "portfolio.net_exposure"),
                (net, -gross),
                "a short-only book (n_long = 0) has net_exposure == -gross_exposure",
            )
            net = -gross
    return net


def _clamp_gross_for_max_weight(
    limits: PortfolioLimitsInput, gross: Decimal, net: Decimal | None, log: _AdjustmentLog
) -> tuple[Decimal, Decimal | None]:
    """Largest feasible (gross, net) when the heaviest leg would exceed ``max_weight``."""
    n_long = limits.n_long
    n_short = limits.n_short
    max_weight = limits.max_weight
    clamp = log.clamp
    if max_weight is not None and not limits.breadth_is_minimum:
        # A neutral book's side split is decided per bar, so only the average leg is bounded.
        leg_net = None if limits.neutral else net
        worst = _worst_leg_weight(n_long, n_short, gross, leg_net)
        if worst > max_weight:
            new_gross, new_net = _feasible_book(n_long, n_short, gross, leg_net, max_weight)
            if leg_net is None:
                new_net = net
            reduction = (gross - new_gross) / gross
            clamp(
                ("CLAMP_GROSS_FOR_MAX_WEIGHT", "portfolio.gross_exposure"),
                (gross, new_gross),
                f"per-leg weight {_fmt(worst.quantize(_REASON_QUANTUM))} on the heaviest side "
                f"exceeds max_weight={_fmt(max_weight)} "
                f"with n_long={n_long}, n_short={n_short}; gross_exposure reduced to the "
                "largest feasible value",
                requires_ack=reduction > ACK_REDUCTION_FRACTION,
            )
            if net is not None and new_net != net:
                clamp(
                    ("CLAMP_GROSS_FOR_MAX_WEIGHT", "portfolio.net_exposure"),
                    (net, new_net),
                    "net_exposure scaled with gross_exposure to keep the long/short split",
                    requires_ack=reduction > ACK_REDUCTION_FRACTION,
                )
            gross, net = new_gross, new_net
    return gross, net


def resolve_portfolio(limits: PortfolioLimitsInput, layer: AdjustmentLayer) -> ResolvedPortfolio:
    """Validate the hard rules and clamp the limit breaches.

    ``breadth_is_minimum`` is for long-only books whose ``n_long`` is a floor on
    breadth, not a leg count (``benchmark_tilt`` holds every eligible name): the
    actual leg count is only known per bar and is >= ``n_long``, so per-leg
    ``max_weight`` cannot be judged here (a runtime concern) and gross is never
    shrunk for it. Net and band rules still apply.

    Raises :class:`ConstraintError` for anything that cannot be clamped.
    """
    _check_portfolio_limits(limits)
    log = _AdjustmentLog(layer)
    net = _resolve_net(limits, limits.gross_exposure, log)
    gross, net = _clamp_gross_for_max_weight(limits, limits.gross_exposure, net, log)

    band = limits.no_trade_band
    max_weight = limits.max_weight
    if band is not None and max_weight is not None and band > max_weight:
        log.clamp(
            ("CLAMP_NO_TRADE_BAND", "construction.no_trade_band"),
            (band, max_weight),
            "no_trade_band cannot exceed max_weight",
        )
        band = max_weight

    return ResolvedPortfolio(
        n_long=limits.n_long,
        n_short=limits.n_short,
        gross_exposure=gross,
        net_exposure=net,
        max_weight=max_weight,
        turnover_cap=limits.turnover_cap,
        no_trade_band=band,
        adjustments=tuple(log.rows),
    )


@dataclass(frozen=True)
class ModeStructureInput:
    """The construction options ``check_mode_structure`` validates."""

    mode: str
    weighting: str
    neutrality: str
    n_long: int
    n_short: int
    active_budget: Decimal | None
    active_cap: Decimal | None


def check_mode_structure(options: ModeStructureInput) -> None:
    """Structural mode rules; a mismatch cannot be clamped into a meaningful book."""
    mode = options.mode
    weighting = options.weighting
    neutrality = options.neutrality
    n_long = options.n_long
    n_short = options.n_short
    active_budget = options.active_budget
    active_cap = options.active_cap
    field = "construction.mode"
    if mode == "long_short":
        if active_budget is not None or active_cap is not None:
            raise ConstraintError(
                "construction.active_budget/active_cap",
                "set",
                "mode benchmark_tilt only",
                "the tilt fields are read only by benchmark_tilt",
                "remove them or set mode to benchmark_tilt",
            )
        return
    if n_long < 1 or n_short != 0:
        raise ConstraintError(
            field,
            mode,
            "n_long >= 1 and n_short == 0",
            f"{mode} is long-only (n_long={n_long}, n_short={n_short})",
            "set n_short to 0 and n_long to at least 1, or use mode long_short",
        )
    if neutrality != "none":
        raise ConstraintError(
            "construction.neutrality",
            neutrality,
            "none",
            f"neutrality balances a long and a short side; {mode} has no short side",
            "set neutrality to none, or use mode long_short",
        )
    if mode == "long_only_score":
        if weighting not in ("score_proportional", "inverse_vol"):
            raise ConstraintError(
                "construction.weighting",
                weighting,
                "score_proportional or inverse_vol",
                "long_only_score weights by score distance above the median",
                "set weighting to score_proportional or inverse_vol",
            )
        if active_budget is not None or active_cap is not None:
            raise ConstraintError(
                "construction.active_budget/active_cap",
                "set",
                "mode benchmark_tilt only",
                "the tilt fields are read only by benchmark_tilt",
                "remove them or set mode to benchmark_tilt",
            )
        return
    if weighting != "equal":
        raise ConstraintError(
            "construction.weighting",
            weighting,
            "equal",
            "benchmark_tilt's base book is the equal-weight benchmark",
            "set weighting to equal",
        )
    for name, value in (("active_budget", active_budget), ("active_cap", active_cap)):
        if value is None or value <= 0:
            raise ConstraintError(
                f"construction.{name}",
                value,
                "> 0",
                f"benchmark_tilt needs {name} to size the active tilt",
                f"set {name} to e.g. 0.05",
            )


_VOL_TARGET_BASES = ("basket", "book")
_EXPOSURE_FILTERS = ("none", "trend", "drawdown")
MIN_WINDOW_BARS = 5


@dataclass(frozen=True)
class ExposureOptionsInput:
    """The vol-target and exposure-filter options ``check_exposure_options`` validates."""

    target_vol: Decimal | None
    vol_target_basis: str | None
    vol_target_lookback_bars: int | None
    vol_target_max_scale: Decimal | None
    exposure_filter: str
    filter_lookback_bars: int | None
    filter_scale: Decimal | None
    filter_drawdown: Decimal | None


def check_exposure_options(options: ExposureOptionsInput) -> None:
    """Structural rules: an option set without its enabler, or required companions missing."""
    _check_vol_target_options(options)
    _check_exposure_filter_options(options)


def _check_vol_target_options(options: ExposureOptionsInput) -> None:
    target_vol = options.target_vol
    vol_target_basis = options.vol_target_basis
    vol_target_lookback_bars = options.vol_target_lookback_bars
    vol_target_max_scale = options.vol_target_max_scale
    vt = (vol_target_basis, vol_target_lookback_bars, vol_target_max_scale)
    if target_vol is None:
        if any(x is not None for x in vt):
            raise ConstraintError(
                "construction.vol_target_*",
                "set",
                "only with target_vol",
                "vol_target_basis / vol_target_lookback_bars / vol_target_max_scale are read "
                "only when target_vol is set",
                "set target_vol, or remove the vol_target_* fields",
            )
    else:
        if target_vol <= 0:
            raise ConstraintError(
                "construction.target_vol",
                target_vol,
                "> 0",
                "a zero vol target scales the book to nothing",
                "set target_vol to e.g. 0.5",
            )
        if vol_target_basis not in _VOL_TARGET_BASES:
            raise ConstraintError(
                "construction.vol_target_basis",
                vol_target_basis,
                f"one of {_VOL_TARGET_BASES}",
                "target_vol needs a return series to measure",
                "set vol_target_basis to basket or book",
            )
        if vol_target_lookback_bars is None or vol_target_lookback_bars < MIN_WINDOW_BARS:
            raise ConstraintError(
                "construction.vol_target_lookback_bars",
                vol_target_lookback_bars,
                f">= {MIN_WINDOW_BARS}",
                "too short a window gives a meaningless realised vol",
                "set vol_target_lookback_bars to e.g. 30",
            )
        if vol_target_max_scale is None or vol_target_max_scale <= 0:
            raise ConstraintError(
                "construction.vol_target_max_scale",
                vol_target_max_scale,
                "> 0",
                "the scale cap is the leverage bound of vol targeting",
                "set vol_target_max_scale to e.g. 1.5",
            )


def _check_exposure_filter_options(options: ExposureOptionsInput) -> None:
    exposure_filter = options.exposure_filter
    filter_lookback_bars = options.filter_lookback_bars
    filter_scale = options.filter_scale
    filter_drawdown = options.filter_drawdown
    if exposure_filter not in _EXPOSURE_FILTERS:
        raise ConstraintError(
            "construction.exposure_filter",
            exposure_filter,
            f"one of {_EXPOSURE_FILTERS}",
            "unknown filter",
            "set exposure_filter to none, trend or drawdown",
        )
    if exposure_filter == "none":
        if any(x is not None for x in (filter_lookback_bars, filter_scale, filter_drawdown)):
            raise ConstraintError(
                "construction.filter_*",
                "set",
                "only with exposure_filter trend or drawdown",
                "filter_* fields are read only when a filter is selected",
                "set exposure_filter, or remove the filter_* fields",
            )
    else:
        if filter_lookback_bars is None or filter_lookback_bars < MIN_WINDOW_BARS:
            raise ConstraintError(
                "construction.filter_lookback_bars",
                filter_lookback_bars,
                f">= {MIN_WINDOW_BARS}",
                "the filter needs a trailing window",
                "set filter_lookback_bars to e.g. 60",
            )
        if filter_scale is None:
            raise ConstraintError(
                "construction.filter_scale",
                None,
                "[0, 1]",
                "the filter needs a book multiplier",
                "set filter_scale to e.g. 0.5",
            )
        if exposure_filter == "drawdown":
            if filter_drawdown is None or not (0 < filter_drawdown < 1):
                raise ConstraintError(
                    "construction.filter_drawdown",
                    filter_drawdown,
                    "(0, 1)",
                    "the drawdown filter needs a trigger depth",
                    "set filter_drawdown to e.g. 0.15",
                )
        elif filter_drawdown is not None:
            raise ConstraintError(
                "construction.filter_drawdown",
                filter_drawdown,
                "unset",
                "filter_drawdown is read only by exposure_filter='drawdown'",
                "remove filter_drawdown or select the drawdown filter",
            )


@dataclass(frozen=True)
class ResolvedExposure:
    active_cap: Decimal | None
    vol_target_max_scale: Decimal | None
    filter_scale: Decimal | None
    adjustments: tuple[ConstraintAdjustment, ...]


@dataclass(frozen=True)
class ExposureLimitsInput:
    """The limits and requested exposure-mode values ``resolve_exposure`` clamps."""

    gross_exposure: Decimal
    max_weight: Decimal | None
    leverage: Decimal | None
    active_cap: Decimal | None
    vol_target_max_scale: Decimal | None
    filter_scale: Decimal | None


def resolve_exposure(limits: ExposureLimitsInput, layer: AdjustmentLayer) -> ResolvedExposure:
    """Clamp the exposure-mode limits (tilt cap, vol-target scale, filter scale)."""
    gross_exposure = limits.gross_exposure
    max_weight = limits.max_weight
    leverage = limits.leverage
    active_cap = limits.active_cap
    vol_target_max_scale = limits.vol_target_max_scale
    filter_scale = limits.filter_scale
    out: list[ConstraintAdjustment] = []

    def clamp(
        code: str, constraint: str, requested: Decimal, applied: Decimal, reason: str
    ) -> None:
        out.append(
            ConstraintAdjustment(
                code=code,
                constraint=constraint,
                requested=_fmt(requested),
                applied=_fmt(applied),
                reason=reason,
                layer=layer,
            )
        )

    if active_cap is not None and max_weight is not None and active_cap > max_weight:
        clamp(
            "CLAMP_ACTIVE_CAP",
            "construction.active_cap",
            active_cap,
            max_weight,
            "active_cap cannot exceed portfolio.max_weight",
        )
        active_cap = max_weight
    if vol_target_max_scale is not None:
        ceilings: list[tuple[Decimal, str]] = []
        if leverage is not None:
            ceilings.append(
                (
                    leverage / gross_exposure,
                    f"gross_exposure * scale cannot exceed risk.leverage ({_fmt(leverage)})",
                )
            )
        if max_weight is not None:
            ceilings.append(
                (
                    Decimal(1) / max_weight,
                    f"max_weight * scale cannot exceed 1 (max_weight={_fmt(max_weight)})",
                )
            )
        for ceiling, why in ceilings:
            capped = ceiling.quantize(_GROSS_QUANTUM, rounding=ROUND_DOWN)
            if vol_target_max_scale > capped:
                clamp(
                    "CLAMP_VOL_TARGET_SCALE",
                    "construction.vol_target_max_scale",
                    vol_target_max_scale,
                    capped,
                    why,
                )
                vol_target_max_scale = capped
    if filter_scale is not None and not (ZERO <= filter_scale <= 1):
        bounded = min(max(filter_scale, ZERO), Decimal(1))
        clamp(
            "CLAMP_FILTER_SCALE",
            "construction.filter_scale",
            filter_scale,
            bounded,
            "filter_scale scales exposure down and must be in [0, 1]",
        )
        filter_scale = bounded
    return ResolvedExposure(active_cap, vol_target_max_scale, filter_scale, tuple(out))


def _worst_leg_weight(n_long: int, n_short: int, gross: Decimal, net: Decimal | None) -> Decimal:
    if net is None:
        return gross / Decimal(n_long + n_short)
    long_budget = (gross + net) / 2
    short_budget = (gross - net) / 2
    return max(
        long_budget / Decimal(n_long) if n_long else ZERO,
        short_budget / Decimal(n_short) if n_short else ZERO,
    )


@runtime_checkable
class _AdjustmentRecording(Protocol):
    @property
    def constraint_adjustments(self) -> tuple[ConstraintAdjustment, ...]: ...


@runtime_checkable
class _WrapsStrategy(Protocol):
    _strategy: object


@runtime_checkable
class _WrapsConstructor(Protocol):
    _constructor: object


def collect_constraint_adjustments(strategy: object) -> tuple[ConstraintAdjustment, ...]:
    """Adjustments a strategy (or a strategy it wraps) recorded, else ``()``."""
    node = strategy
    for _ in range(4):
        if isinstance(node, _AdjustmentRecording):
            return tuple(node.constraint_adjustments)
        if isinstance(node, _WrapsStrategy):
            node = node._strategy
        elif isinstance(node, _WrapsConstructor):
            node = node._constructor
        else:
            break
    return ()


def _feasible_book(
    n_long: int, n_short: int, gross: Decimal, net: Decimal | None, max_weight: Decimal
) -> tuple[Decimal, Decimal | None]:
    """Largest gross (and proportionally scaled net) whose heaviest leg fits ``max_weight``.

    Multiplies before dividing and rounds to the nearest 1e-12 so the common exact
    case reads ``0.7`` rather than ``0.699999999999``; falls back to rounding down
    when the nearest value would still breach the cap.
    """
    worst = _worst_leg_weight(n_long, n_short, gross, net)
    for rounding in (ROUND_HALF_UP, ROUND_DOWN):
        new_gross = (gross * max_weight / worst).quantize(_GROSS_QUANTUM, rounding=rounding)
        new_net = (
            None
            if net is None
            else (net * new_gross / gross).quantize(_GROSS_QUANTUM, rounding=rounding)
        )
        if _worst_leg_weight(n_long, n_short, new_gross, new_net) <= max_weight:
            break
    return new_gross, new_net

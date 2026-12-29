"""The single source of truth for "how much of this bar can I have".

Invariant (unconditional, not configurable)
-------------------------------------------
``abs(fillable_quantity) <= bar_volume`` for every allowance this module
produces. ``max_participation_rate`` in ``(0, 1]`` may only TIGHTEN that bound;
there is no configuration path that loosens or disables it.

Volume basis
--------------------------------
Under ``FillVolumeBasis.TOTAL`` (default) the cap is on ``bar.volume``. Under
``SAME_SIDE_TAKER`` a buy (quantity > 0) is capped by the bar's taker-BUY volume and a
sell (quantity < 0) by its taker-SELL volume (what a market order consumes); under
``OPPOSITE_SIDE_TAKER`` a buy is capped by taker-SELL and a sell by taker-BUY volume (a
resting order's counterparties). Both are YES-equivalent shares. A bar that does not carry
the split raises; the total is never substituted.
Order quantities are signed (negative is sell); bar volume is unsigned.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Final, Optional

from rivus.core.contracts.execution_mode import ExecutionMode
from rivus.core.infra.storage.block_field import finite_decimal
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.trading.engine.fill.types import FillVolumeBasis

_ZERO: Final[Decimal] = Decimal("0")
_ONE: Final[Decimal] = Decimal("1")
_SCALE_AGREEMENT_REL_TOL: Final[float] = 1e-9
_SCALE_AGREEMENT_ABS_TOL: Final[float] = 1e-12

PriceScaleFactorResolver = Callable[[str, Bar], Optional[Decimal]]


def _parse_bar_price_scale(bar: Bar) -> float | None:
    """Validate ``bar.price_scale_factor``; return positive float or ``None`` when NaN."""
    raw = bar.price_scale_factor
    bar_scale_f = float("inf") if isinstance(raw, bool) else float(raw)
    if math.isnan(bar_scale_f):
        return None
    if not math.isfinite(bar_scale_f) or bar_scale_f <= 0.0:
        raise ValueError(
            f"Bar for {bar.instrument_id!r} at {bar.timestamp.isoformat()} carries invalid "
            f"price_scale_factor ({raw!r}); price scale factor must be finite and > 0."
        )
    return bar_scale_f


def resolve_volume_price_scale(
    bar: Bar,
    price_scale_factor: Decimal | None = None,
) -> Decimal:
    """Resolve the positive price-adjustment scale factor aligning raw-share volume to bar prices.

    When bar OHLC prices are scaled by ``s`` while ``bar.volume`` stays in raw shares
    (``price_adj = price_raw * s``), engine order quantities are expressed in adjusted share units
    (``qty_adj = raw_shares / s``). Dividing raw bar volume by ``s`` aligns volume to the same
    units so ``qty_adj * price_adj == qty_raw * price_raw``. Returns ``Decimal("1")`` when neither
    an explicit ``price_scale_factor`` nor ``bar.price_scale_factor`` is set.

    Raises:
        ValueError: If an explicit or bar-carried scale factor is a ``bool``, non-finite,
            ``<= 0``, or if both are present and disagree beyond tight floating-point tolerance.
    """
    bar_scale_f = _parse_bar_price_scale(bar)
    if price_scale_factor is not None:
        if (
            isinstance(price_scale_factor, bool)
            or not price_scale_factor.is_finite()
            or price_scale_factor <= _ZERO
        ):
            raise ValueError(
                f"price_scale_factor must be finite and strictly positive, "
                f"got {price_scale_factor!r}"
            )
        if bar_scale_f is not None and not math.isclose(
            bar_scale_f,
            float(price_scale_factor),
            rel_tol=_SCALE_AGREEMENT_REL_TOL,
            abs_tol=_SCALE_AGREEMENT_ABS_TOL,
        ):
            raise ValueError(
                f"Conflicting price_scale_factor for {bar.instrument_id!r} at "
                f"{bar.timestamp.isoformat()}: bar carries {bar.price_scale_factor!r}, "
                f"resolver supplied {price_scale_factor!r}."
            )
        return price_scale_factor
    if bar_scale_f is None:
        return _ONE
    return Decimal(str(bar.price_scale_factor))


def aligned_bar_volume(
    bar: Bar,
    raw_volume: Decimal,
    *,
    price_scale_factor: Decimal | None = None,
) -> Decimal:
    """Express ``raw_volume`` in the bar's price-adjusted share units."""
    scale = resolve_volume_price_scale(bar, price_scale_factor)
    return raw_volume if scale == _ONE else raw_volume / scale


def validate_participation_rate(rate: Decimal) -> None:
    """Raise unless ``rate`` lies in ``(0, 1]``.

    This is the ONE definition of the participation-rate range rule.
    ``EngineConfig``, ``SimulatedAdapter.__init__`` and
    :func:`compute_fill_allowance` all call it rather than each hand-writing a
    range check. A rate of 0 would make every fill impossible and a rate above 1
    would claim more volume than the bar traded, so both fail loud — the value
    is never clamped.

    Raises:
        ValueError: If ``rate`` is not strictly positive or exceeds 1.
    """
    if not rate.is_finite() or not (Decimal("0") < rate <= Decimal("1")):
        raise ValueError(
            f"max_participation_rate must satisfy 0 < rate <= 1, got {rate}. "
            "A rate of 0 makes every fill impossible and a rate above 1 would "
            "fill more than the bar traded; neither is clamped."
        )


def venue_routed_participation_refusal(mode: object, rate: object) -> str | None:
    """Why a declared ``max_participation_rate`` cannot ride a venue-routed mode, else ``None``.

    The ONE owner of the rule: venue fills (live, confirm) are not simulated, so the rate would
    be read by nothing. ``RivusConfig.validate`` (worker boot) and every launch gate call this, so a
    launch is refused up front instead of persisting an engine that fails on every restart.
    """
    if rate is None or not ExecutionMode.routes_to_venue_value(mode):
        return None
    plain_mode = ExecutionMode(str(mode)).value
    return (
        f"max_participation_rate cannot be declared in mode {plain_mode!r}: venue fills are not "
        "simulated, so the rate would be read by nothing; it applies to backtest and paper only. "
        "A strategy that declares it cannot go live (or confirm) until the rate is removed from "
        "the strategy's params."
    )


def parse_declared_participation_rate(raw: Decimal) -> Decimal:
    """A user-declared rate, bounded like the RivusConfig reader and then range-checked.

    Raises:
        ValueError: If ``raw`` fails either check.
    """
    rate = finite_decimal(raw)
    validate_participation_rate(rate)
    return rate


@dataclass(frozen=True)
class FillAllowance:
    """How much of a requested quantity the bar's traded volume can support.

    ``fillable_quantity`` keeps the sign of ``requested_quantity``; ``capped`` is true iff the bar's
    volume reduced the request.
    """

    fillable_quantity: Decimal
    requested_quantity: Decimal
    bar_volume: Decimal
    capped: bool
    price_scale_factor: Decimal | None = None


def compute_fill_allowance(
    bar: Bar,
    requested_quantity: Decimal,
    max_participation_rate: Decimal,
    volume_basis: FillVolumeBasis = FillVolumeBasis.TOTAL,
    *,
    price_scale_factor: Decimal | None = None,
) -> FillAllowance:
    """Cap ``requested_quantity`` against the traded volume of ``bar``.

    Args:
        bar: The candidate fill bar (always Bar T+1 in this engine's next-bar
            fill semantics).
        requested_quantity: Signed quantity the caller wants filled.
        max_participation_rate: Share of the bar's volume a single fill may
            consume, in ``(0, 1]``.
        volume_basis: Which volume the share applies to (see module docstring).
        price_scale_factor: Optional positive multiplier ``price_adj / price_raw``
            for feeds whose OHLC prices are scaled while ``bar.volume`` remains in
            raw shares. Overrides ``bar.price_scale_factor`` when supplied.

    Raises:
        ValueError: If ``max_participation_rate`` is outside ``(0, 1]``, if an
            explicit or bar-carried ``price_scale_factor`` is non-finite or
            ``<= 0``, or if the bar reports negative volume. Negative volume is
            not a "no liquidity" case but an impossible value, so it fails loud
            instead of being silently folded into either answer. Under
            a side basis: if the bar carries no buy/sell split, or the split
            volume is negative or exceeds the bar's total volume.
    """
    # Validate first, so a bad rate or scale raises even on a zero-volume bar rather
    # than being masked by the early return below.
    validate_participation_rate(max_participation_rate)
    scale = resolve_volume_price_scale(bar, price_scale_factor)
    applied_scale = (
        price_scale_factor if price_scale_factor is not None else (scale if scale != _ONE else None)
    )

    # Interrogate volume in float space BEFORE converting to Decimal. A
    # NaN volume must remain "no liquidity" (float('nan') is neither < 0 nor
    # > 0), whereas Decimal('NaN') < 0 raises InvalidOperation — converting
    # first would silently turn a no-fill bar into a crash. Writing the
    # positivity guard as `not (x > 0)` rather than `x == 0` keeps it NaN-safe.
    capped_volume = bar.volume
    if volume_basis is not FillVolumeBasis.TOTAL and requested_quantity != _ZERO:
        capped_volume = _taker_side_volume(bar, requested_quantity, volume_basis)
    volume_f = float(capped_volume)
    if volume_f < 0.0:
        raise ValueError(
            f"Bar for {bar.instrument_id!r} at {bar.timestamp.isoformat()} reports "
            f"negative volume ({volume_f!r}); traded volume can never be negative, so "
            "this is a data-producer defect rather than an absence of liquidity."
        )
    if not (volume_f > 0.0):
        return FillAllowance(
            fillable_quantity=_ZERO,
            requested_quantity=requested_quantity,
            bar_volume=_ZERO,
            capped=requested_quantity != _ZERO,
            price_scale_factor=applied_scale,
        )

    raw_bar_volume = Decimal(str(capped_volume))
    bar_volume = raw_bar_volume if scale == _ONE else raw_bar_volume / scale
    # The outer min() is redundant given validate_participation_rate above, and
    # is here on purpose: it keeps the hard `<= bar_volume` invariant true even
    # if the rate validation is ever loosened or bypassed. Do not "simplify" it.
    allowance = min(bar_volume, bar_volume * max_participation_rate)

    magnitude = abs(requested_quantity)
    fillable_magnitude = min(magnitude, allowance)
    fillable_quantity = -fillable_magnitude if requested_quantity < 0 else fillable_magnitude

    return FillAllowance(
        fillable_quantity=fillable_quantity,
        requested_quantity=requested_quantity,
        bar_volume=bar_volume,
        capped=fillable_magnitude < magnitude,
        price_scale_factor=applied_scale,
    )


def _taker_side_volume(
    bar: Bar, requested_quantity: Decimal, volume_basis: FillVolumeBasis
) -> float:
    """Taker volume that caps ``requested_quantity`` under a non-TOTAL ``volume_basis``.

    SAME_SIDE_TAKER: a buy reads taker-buy volume, a sell taker-sell volume (what a market
    order consumes). OPPOSITE_SIDE_TAKER: the reverse (a resting order's counterparties).
    """
    is_buy = requested_quantity > 0
    reads_buy_volume = is_buy == (volume_basis is FillVolumeBasis.SAME_SIDE_TAKER)
    side_volume = float(bar.buy_volume if reads_buy_volume else bar.sell_volume)
    total_volume = float(bar.volume)
    if math.isnan(side_volume):
        raise ValueError(
            f"fill_volume_basis={volume_basis.value} needs buy_volume/sell_volume on the bar, "
            f"but the bar for {bar.instrument_id!r} at {bar.timestamp.isoformat()} carries none. "
            "The total volume is never substituted; re-produce the bars with the taker split."
        )
    if side_volume < 0.0 or side_volume > total_volume:
        raise ValueError(
            f"Bar for {bar.instrument_id!r} at {bar.timestamp.isoformat()} reports a taker side "
            f"volume of {side_volume!r} against a total of {total_volume!r}; a side volume must "
            "lie in [0, total], so this is a data-producer defect."
        )
    return side_volume


@dataclass
class _BarConsumedVolume:
    """Volume already consumed on one ``(instrument_id, bar.timestamp)`` during a fill pass."""

    total: Decimal = Decimal("0")
    buy_bucket: Decimal = Decimal("0")
    sell_bucket: Decimal = Decimal("0")


class BarVolumeBudget:
    """Shared bar-volume ledger across competing fills on the same ``(instrument_id, bar)``.

    Ensures the sum of filled magnitudes across all competing fills within one bar pass never
    exceeds ``min(bar.volume, bar.volume * max_participation_rate)`` (and, under taker-side bases,
    never exceeds the relevant side's participation cap either).
    """

    def __init__(self) -> None:
        self._consumed: dict[tuple[str, object], _BarConsumedVolume] = {}

    @staticmethod
    def _key(bar: Bar) -> tuple[str, object]:
        return (bar.instrument_id, bar.timestamp)

    @staticmethod
    def _reads_buy_bucket(quantity: Decimal, volume_basis: FillVolumeBasis) -> bool:
        return (quantity > 0) == (volume_basis is FillVolumeBasis.SAME_SIDE_TAKER)

    def cap_allowance(
        self,
        bar: Bar,
        quantity: Decimal,
        max_participation_rate: Decimal,
        volume_basis: FillVolumeBasis,
        raw: FillAllowance,
    ) -> FillAllowance:
        """Tighten ``raw`` by the volume already consumed on this bar."""
        if raw.fillable_quantity == Decimal("0"):
            return raw
        entry = self._consumed.get(self._key(bar))
        if entry is None:
            return raw
        total_bar_vol = aligned_bar_volume(
            bar, Decimal(str(bar.volume)), price_scale_factor=raw.price_scale_factor
        )
        total_cap = min(total_bar_vol, total_bar_vol * max_participation_rate)
        remaining = max(total_cap - entry.total, Decimal("0"))
        if volume_basis is not FillVolumeBasis.TOTAL:
            side_cap = min(raw.bar_volume, raw.bar_volume * max_participation_rate)
            consumed_side = (
                entry.buy_bucket
                if self._reads_buy_bucket(quantity, volume_basis)
                else entry.sell_bucket
            )
            remaining = min(remaining, max(side_cap - consumed_side, Decimal("0")))
        fillable_mag = min(abs(raw.fillable_quantity), remaining)
        fillable_qty = -fillable_mag if quantity < 0 else fillable_mag
        return FillAllowance(
            fillable_quantity=fillable_qty,
            requested_quantity=raw.requested_quantity,
            bar_volume=raw.bar_volume,
            capped=fillable_mag < abs(quantity),
            price_scale_factor=raw.price_scale_factor,
        )

    def has_fills(self, bar: Bar) -> bool:
        return self._key(bar) in self._consumed

    def consume(self, bar: Bar, filled_quantity: Decimal, volume_basis: FillVolumeBasis) -> None:
        """Debit ``abs(filled_quantity)`` from this bar's remaining volume budget."""
        mag = abs(filled_quantity)
        if mag == Decimal("0"):
            return
        key = self._key(bar)
        entry = self._consumed.get(key)
        if entry is None:
            entry = _BarConsumedVolume()
            self._consumed[key] = entry
        entry.total += mag
        if volume_basis is not FillVolumeBasis.TOTAL:
            if self._reads_buy_bucket(filled_quantity, volume_basis):
                entry.buy_bucket += mag
            else:
                entry.sell_bucket += mag

    def release(self, bar: Bar, unused_quantity: Decimal, volume_basis: FillVolumeBasis) -> None:
        """Return volume debited for a fill later refused or clipped by admission."""
        mag = abs(unused_quantity)
        if mag == Decimal("0"):
            return
        entry = self._consumed.get(self._key(bar))
        if entry is None:
            return
        entry.total = max(entry.total - mag, Decimal("0"))
        if volume_basis is not FillVolumeBasis.TOTAL:
            if self._reads_buy_bucket(unused_quantity, volume_basis):
                entry.buy_bucket = max(entry.buy_bucket - mag, Decimal("0"))
            else:
                entry.sell_bucket = max(entry.sell_bucket - mag, Decimal("0"))

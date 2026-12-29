"""``price_reachability`` — the one predicate answering "did this bar's traded
range reach that price" — and ``limit_at_open``, what the bar's open does to a limit order.

A triggered stop-limit's residual order is still a plain buy or sell order at
``limit_price`` — it uses ``is_buy=(quantity > 0)`` for the SAME reason a
plain limit order does, with no inversion. Which side of the stop trigger the
limit price numerically sits on (the slippage tolerance the order was given)
does not change which side of the bar determines a fill — that is decided
purely by whether the resting order is a buy or a sell. See
``SimulatedAdapter._try_fill_stop_limit`` for which prices of a bar count
on the bar that triggers it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from enum import StrEnum
from typing import Optional

from rivus.core.market_data.bars.bar_builder import Bar, Frequency, Numeric
from rivus.core.market_data.trading_calendar import (
    is_calendar_bound_instrument,
    last_session_close,
    last_session_open,
)
from rivus.core.trading.engine.fill.types import LimitFillPolicy

_JUST_BEFORE = timedelta(microseconds=1)


class LimitAtOpen(StrEnum):
    """What the open of a bar does to a limit order that was sent before the bar."""

    # The open is worse than the limit: the rest of the bar decides.
    NOT_BEYOND = "not_beyond"
    # The open is the limit.
    EQUAL = "equal"
    # The market traded on and jumped over the limit. Whoever crossed met the waiting order
    # first, so it fills at its limit, even when no trade of the bar was at that price.
    AT_LIMIT = "at_limit"
    # The market was closed before the bar: the order took part in the opening auction.
    AUCTION = "auction"
    # The last close was already better than the limit when the order was sent, and no bar that
    # traded has opened beyond the limit since: a venue fills such an order at once, like a market
    # order that has a worst price. Bars without a trade, or too thin for all of it, do not change
    # that.
    TAKER = "taker"


def opens_session(bar: Bar, reference_bar: Optional[Bar]) -> bool:
    """Whether ``bar`` opens with its exchange's opening auction: it is the first bar of a session,
    after ``reference_bar``, the instrument's bar before. The calendar decides, never the time
    between the bars; an instrument without one never closes.

    A bar that begins before the session opens, as every hourly one does, is the first only when
    the bar before it began before the last close. A bar in between holds trades from before the
    session, and then this one may open with such a trade, which an ordinary order cannot get."""
    if not is_calendar_bound_instrument(bar.instrument_id):
        return False
    if bar.frequency is Frequency.D_1:
        return True
    opened = last_session_open(bar.instrument_id, bar.end_ts - _JUST_BEFORE)
    if reference_bar is None:
        return opened == bar.timestamp
    if opened <= bar.timestamp:
        return reference_bar.end_ts <= opened
    return reference_bar.timestamp < last_session_close(bar.instrument_id, opened)


def _gain(quantity: Decimal, limit_price: Decimal, price: Numeric) -> Decimal:
    """By how much ``price`` is better than the limit; negative when it is worse or unknown."""
    if not math.isfinite(price):
        return Decimal("-Infinity")
    better = limit_price - Decimal(str(price))
    return better if quantity > 0 else -better


def accepted_when_sent(
    quantity: Decimal, limit_price: Decimal, reference_bar: Optional[Bar]
) -> bool:
    """Whether the market already accepted a limit order when it was sent: ``reference_bar``, the
    instrument's bar before that, closed at a better price. Without that bar the order waits."""
    return reference_bar is not None and _gain(quantity, limit_price, reference_bar.close) > 0


def refuses_post_only(
    quantity: Decimal, limit_price: Decimal, bar: Bar, reference_bar: Optional[Bar]
) -> bool:
    """Whether a venue refuses a post-only order that is sent for ``bar``, because the market would
    accept it at once. ``reference_bar`` decides, the bar before; only without one the open does.
    """
    if reference_bar is None:
        return _gain(quantity, limit_price, bar.open) >= 0
    return accepted_when_sent(quantity, limit_price, reference_bar)


def accepted_after(quantity: Decimal, limit_price: Decimal, bar: Bar, *, accepted: bool) -> bool:
    """Whether the market accepts what ``bar`` left of a waiting limit order at once.

    A bar that reached the limit had no volume for the rest. The price does not pass the limit a
    second time from a close beyond it, so that close decides as the last one did when the order
    was sent. A bar that stayed on the other side of the limit ends the answer from before only
    if it traded."""
    if _gain(quantity, limit_price, bar.low if quantity > 0 else bar.high) >= 0:
        return accepted_when_sent(quantity, limit_price, bar)
    return accepted and bar.volume == 0


def limit_at_open(
    quantity: Decimal,
    limit_price: Decimal,
    bar: Bar,
    reference_bar: Optional[Bar],
    *,
    is_marketable: bool,
) -> LimitAtOpen:
    """The one place that decides whether a limit order fills at the open of ``bar``.

    ``reference_bar`` is the instrument's bar before ``bar``. ``is_marketable``: the market
    accepts the order at once (:func:`accepted_when_sent`, :func:`accepted_after`).
    Every answer but ``NOT_BEYOND`` means that the market has reached the order by the open; when
    a fill needs a price beyond the limit, ``EQUAL`` does not."""
    gain = _gain(quantity, limit_price, bar.open)
    if gain < 0:
        return LimitAtOpen.NOT_BEYOND
    if opens_session(bar, reference_bar):
        return LimitAtOpen.AUCTION if gain else LimitAtOpen.EQUAL
    if is_marketable:
        return LimitAtOpen.TAKER
    return LimitAtOpen.AT_LIMIT if gain else LimitAtOpen.EQUAL


@dataclass(frozen=True)
class PriceReachability:
    """Whether a bar's traded range reached ``price``, and how deep.

    Attributes:
        reached: True iff the bar's range touched or crossed ``price`` on the
            tested side.
        proportion: How far into the bar's range ``price`` sits, in
            ``[0, 1]``. ``Decimal("0")`` when ``reached`` is False. On a
            degenerate bar (``bar_high <= bar_low``) that IS reached,
            ``Decimal("0.5")`` by spec — there is no range to place the price
            within, so neither extreme is preferred. Metadata only — does not
            scale any fill quantity or price.
    """

    reached: bool
    proportion: Decimal


def price_reachability(
    bar_low: Decimal,
    bar_high: Decimal,
    price: Decimal,
    is_buy: bool,
    *,
    policy: LimitFillPolicy = LimitFillPolicy.TOUCH,
) -> PriceReachability:
    """Test whether ``[bar_low, bar_high]`` reached ``price`` on the given side.

    A degenerate bar (``bar_high <= bar_low``) that is reached always reports
    ``proportion = Decimal("0.5")``. ``proportion`` is clamped to
    ``Decimal("1")`` if the formula would otherwise exceed it (``price`` past
    the far extreme — reachability on this side never checks the far bound).

    Not reached returns ``PriceReachability(reached=False,
    proportion=Decimal("0"))``.
    ``is_buy`` picks the side tested, as a plain limit order would: ``True`` (resting buy) tests the
    LOW side; ``False`` (resting sell) tests the HIGH side.
    Under ``LimitFillPolicy.TOUCH`` (default): ``bar_low <= price`` (buy) / ``bar_high >= price``
    (sell). Under ``LimitFillPolicy.STRICT_TOUCH_THROUGH``: strictly ``bar_low < price`` (buy) /
    ``bar_high > price`` (sell) — equality at the boundary never fills.
    """
    if policy is LimitFillPolicy.STRICT_TOUCH_THROUGH:
        reached = (bar_low < price) if is_buy else (bar_high > price)
    else:
        reached = (bar_low <= price) if is_buy else (bar_high >= price)
    if not reached:
        return PriceReachability(reached=False, proportion=Decimal("0"))

    range_ = bar_high - bar_low
    if range_ <= Decimal("0"):
        # Degenerate bar (L == H, any reached P) -> 0.5 by spec.
        proportion = Decimal("0.5")
    else:
        proportion = (price - bar_low) / range_ if is_buy else (bar_high - price) / range_
        if proportion > Decimal("1"):
            proportion = Decimal("1")

    # Round to 12 decimal places to keep the Decimal stable, then normalize so
    # a proportion that lands exactly on zero (e.g. price == bar_low for a
    # low-side test) serializes as "0" rather than the scientific form
    # "0E-12" produced by `round(Decimal("0"), 12)`.
    proportion = Decimal(str(round(proportion, 12))).normalize()
    # Decimal normalize on integers produces scientific notation (e.g.
    # "1E+0"); guard against that by coercing to a fixed-point form.
    if proportion == proportion.to_integral_value():
        proportion = proportion.quantize(Decimal("1"))

    return PriceReachability(reached=True, proportion=proportion)

"""Recurring cash contribution ledger, time-weighted drawdown, and money-weighted return (XIRR)."""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Final, Optional, Sequence, Tuple

# Minimum cash (one cent) treated as spendable or waiting on a recurring monthly schedule.
# Sub-cent residuals left by 1e-8 share quantization must neither trigger phantom buys nor
# stamp dust waiting-cash peaks.
MIN_MONTHLY_CONTRIBUTION_CASH: Final[Decimal] = Decimal("0.01")

_SECONDS_PER_YEAR = 365.0 * 86400.0
_XIRR_MAX_ITERATIONS = 100
_XIRR_TOLERANCE = 1e-10
_XIRR_LOW_BOUND = -0.999999
_XIRR_HIGH_BOUND = 1000.0


@dataclass(frozen=True)
class CashContribution:
    """One scheduled cash contribution credited to the portfolio."""

    timestamp: datetime
    amount: Decimal


@dataclass(frozen=True)
class MonthlyContributionPoint:
    """Month-end snapshot of total contributed, account value, waiting cash, and buys."""

    date: str  # YYYY-MM-DD (last trading day observed in the month)
    year: int
    month: int
    put_in: Decimal
    value: Decimal
    cash_waiting: Decimal
    cash_peak_before_buy: Decimal
    bought: bool
    buys_cumulative: int


@dataclass(frozen=True)
class ContributionSummary:
    """Summary of recurring cash contributions, idle cash, time-weighted drawdown, and XIRR."""

    monthly_contribution: Decimal
    total_contributed: Decimal
    ending_value: Decimal
    cash_remaining: Decimal
    max_cash_waiting: Decimal
    max_cash_waiting_date: Optional[str]
    avg_cash_waiting: Decimal
    num_buys: int
    money_weighted_return_pct: Optional[float]
    time_weighted_max_drawdown_pct: float
    contributions: Tuple[CashContribution, ...] = ()
    monthly_points: Tuple[MonthlyContributionPoint, ...] = ()


def _xirr_npv(
    rate: float,
    flows: Sequence[Tuple[float, float]],
) -> float:
    base = 1.0 + rate
    total = 0.0
    for years, amount in flows:
        total += amount / (base**years)
    return total


def _xirr_npv_derivative(
    rate: float,
    flows: Sequence[Tuple[float, float]],
) -> float:
    base = 1.0 + rate
    total = 0.0
    for years, amount in flows:
        if years != 0.0:
            total -= years * amount / (base ** (years + 1.0))
    return total


def _xirr_bisect(flows: Sequence[Tuple[float, float]], total_in: float) -> Optional[float]:
    low = _XIRR_LOW_BOUND
    high = _XIRR_HIGH_BOUND
    f_low = _xirr_npv(low, flows)
    f_high = _xirr_npv(high, flows)
    if f_low * f_high > 0.0:
        return None
    for _ in range(200):
        mid = 0.5 * (low + high)
        f_mid = _xirr_npv(mid, flows)
        if abs(f_mid) <= _XIRR_TOLERANCE * total_in or (high - low) <= _XIRR_TOLERANCE:
            return mid * 100.0
        if f_low * f_mid <= 0.0:
            high = mid
            f_high = f_mid
        else:
            low = mid
            f_low = f_mid
    return 0.5 * (low + high) * 100.0


def compute_xirr_pct(
    inflows: Sequence[Tuple[datetime, Decimal]],
    terminal_value: Decimal,
    end_time: datetime,
) -> Optional[float]:
    """Annualized money-weighted internal rate of return (XIRR), in percent.

    ``inflows`` lists ``(timestamp, positive_amount)`` cash contributions put into the
    account (including any non-zero initial capital at run start). ``terminal_value`` is
    the ending portfolio value at ``end_time``. Returns ``None`` when there are no
    positive inflows or zero elapsed time.
    """
    positive_inflows = [(ts, float(amount)) for ts, amount in inflows if amount > 0]
    if not positive_inflows:
        return None
    start_ts = min(ts for ts, _ in positive_inflows)
    total_years = (end_time - start_ts).total_seconds() / _SECONDS_PER_YEAR
    if total_years <= 0.0:
        return None

    end_val = float(terminal_value)
    if end_val <= 0.0:
        return -100.0

    # Investor sign convention: contributions are negative outflows, ending value is positive.
    flows: list[Tuple[float, float]] = [
        ((ts - start_ts).total_seconds() / _SECONDS_PER_YEAR, -amount)
        for ts, amount in positive_inflows
    ]
    flows.append((total_years, end_val))

    total_in = sum(amount for _, amount in positive_inflows)
    ratio = end_val / total_in
    guess = (ratio ** (1.0 / max(total_years / 2.0, 0.25))) - 1.0
    rate = guess if _XIRR_LOW_BOUND < guess < _XIRR_HIGH_BOUND else 0.1

    for _ in range(_XIRR_MAX_ITERATIONS):
        npv = _xirr_npv(rate, flows)
        if abs(npv) <= _XIRR_TOLERANCE * total_in:
            return rate * 100.0
        deriv = _xirr_npv_derivative(rate, flows)
        if abs(deriv) < 1e-18:
            break
        next_rate = rate - npv / deriv
        if not (_XIRR_LOW_BOUND < next_rate < _XIRR_HIGH_BOUND):
            break
        if abs(next_rate - rate) <= _XIRR_TOLERANCE:
            return next_rate * 100.0
        rate = next_rate

    return _xirr_bisect(flows, total_in)

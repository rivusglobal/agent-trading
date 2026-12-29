"""Realized position outcome metrics stored as sufficient statistics.

``PositionOutcomeMetrics`` keeps only quantities that can be SUMMED across
independent windows (counts and dollar sums). Every ratio is derived on read, so
merging two blocks is a sum and never an average of ratios.
Everything is REALIZED, net of fees; money and ratios serialize as decimal strings.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from rivus.core.contracts.execution_venue import resolve_live_execution_venue
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.infra.storage.block_field import (
    bounded_count,
    finite_decimal,
    read_block_field,
    require_mapping,
)
from rivus.core.research.analysis.constant import (
    POSITION_OUTCOME_METRICS_VERSION,
    BackedPriceRule,
    PositionSkipCause,
    UnavailableReason,
)
from rivus.core.research.analysis.trade.analyzer import PositionLifecycle, RoundTripTrade
from rivus.core.trading.engine.market.price_domain import PriceDomain

_ZERO = Decimal("0")


@dataclass(frozen=True)
class PositionOutcomeMetrics:
    """Sufficient statistics of realized position outcomes.

    ``sum_win_fees`` / ``sum_loss_fees`` are the fees (``>= 0``) charged on the lifecycles
    counted in ``sum_win_pnl`` / ``sum_loss_pnl``; adding them back gives the gross-of-fee
    payoff. ``None`` on both means the block predates the fields (not reported, never zero).
    ``pnl_hit_rate`` is a FRACTION in [0, 1], unlike ``rt_win_rate`` (percent). Only closed legs
    count.
    A hit is realized net P&L ``> 0`` (not settlement direction); zero P&L is a miss.
    ``mean_backed_price`` is a plain mean over positions, not dollar-weighted. A position open at
    window end counts nowhere. ``n_instrument_windows`` sums over merged windows, so one ticker in
    two windows counts twice.
    """

    metrics_version: int
    backed_price_rule: BackedPriceRule
    capital_base: Decimal
    n_positions: int
    n_instrument_windows: int
    n_pnl_hits: int
    sum_win_pnl: Decimal
    sum_loss_pnl: Decimal
    deployed_usd: Decimal
    sum_backed_price: Decimal
    sum_win_fees: Decimal | None = None
    sum_loss_fees: Decimal | None = None

    def __post_init__(self) -> None:
        if self.metrics_version != POSITION_OUTCOME_METRICS_VERSION:
            raise ValueError(
                "unsupported outcome_metrics version; "
                f"this reader understands {POSITION_OUTCOME_METRICS_VERSION}"
            )
        if self.capital_base <= _ZERO:
            raise ValueError("capital_base must be positive")
        if not 0 <= self.n_pnl_hits <= self.n_positions:
            raise ValueError("n_pnl_hits must be within 0..n_positions")
        if self.n_instrument_windows < 0 or (self.n_positions > 0) != (
            self.n_instrument_windows > 0
        ):
            raise ValueError("n_instrument_windows must be positive exactly when n_positions is")
        if self.sum_win_pnl < _ZERO or self.sum_loss_pnl > _ZERO:
            raise ValueError("sum_win_pnl must be >= 0 and sum_loss_pnl must be <= 0")
        if self.n_pnl_hits == self.n_positions and self.sum_loss_pnl != _ZERO:
            # payoff_ratio divides the loss by the miss count, which is zero here.
            raise ValueError("sum_loss_pnl must be 0 when every position is a pnl hit")
        if self.deployed_usd < _ZERO or self.sum_backed_price < _ZERO:
            raise ValueError("deployed_usd and sum_backed_price must be >= 0")
        if self.sum_win_fees is None or self.sum_loss_fees is None:
            if not (self.sum_win_fees is None and self.sum_loss_fees is None):
                raise ValueError("sum_win_fees and sum_loss_fees must be both set or both None")
        elif not (self.sum_win_fees.is_finite() and self.sum_loss_fees.is_finite()):
            raise ValueError("sum_win_fees and sum_loss_fees must be finite")
        elif self.sum_win_fees < _ZERO or self.sum_loss_fees < _ZERO:
            raise ValueError("sum_win_fees and sum_loss_fees must be >= 0")

    @property
    def realized_net_pnl(self) -> Decimal:
        return self.sum_win_pnl + self.sum_loss_pnl

    @property
    def n_misses(self) -> int:
        return self.n_positions - self.n_pnl_hits

    @property
    def return_on_capital(self) -> Decimal:
        return self.realized_net_pnl / self.capital_base

    @property
    def return_on_deployed(self) -> Decimal | UnavailableReason:
        if self.deployed_usd == _ZERO:
            return UnavailableReason.NO_DEPLOYED_CAPITAL
        return self.realized_net_pnl / self.deployed_usd

    @property
    def pnl_hit_rate(self) -> Decimal | UnavailableReason:
        if self.n_positions == 0:
            return UnavailableReason.NO_POSITIONS
        return Decimal(self.n_pnl_hits) / Decimal(self.n_positions)

    @property
    def mean_backed_price(self) -> Decimal | UnavailableReason:
        if self.n_positions == 0:
            return UnavailableReason.NO_POSITIONS
        return self.sum_backed_price / Decimal(self.n_positions)

    @property
    def payoff_ratio(self) -> Decimal | UnavailableReason:
        """Mean winning P&L over mean absolute losing P&L."""
        if self.n_pnl_hits == 0:
            return UnavailableReason.NO_WINNERS
        if self.sum_loss_pnl == _ZERO:
            return UnavailableReason.NO_LOSERS
        mean_win = self.sum_win_pnl / Decimal(self.n_pnl_hits)
        mean_loss = -self.sum_loss_pnl / Decimal(self.n_misses)
        return mean_win / mean_loss


class PriceOutsideDomainError(ValueError):
    """A leg's entry price is not one its instrument's price domain admits."""


def _inside_open_domain(leg: RoundTripTrade, price_domain: PriceDomain) -> bool:
    return price_domain.min_price < leg.entry_price < price_domain.max_price


def position_skip_cause(
    lifecycle: PositionLifecycle, price_domain: Optional[PriceDomain], exchange: str
) -> PositionSkipCause | None:
    """Why :func:`build_position_outcome_metrics` could not measure this lifecycle, else None."""
    if lifecycle.quantity <= _ZERO:
        return PositionSkipCause.NON_POSITIVE_QUANTITY
    domain = resolve_outcome_price_domain(price_domain, exchange, [lifecycle.instrument_id])
    if domain is not None and not all(_inside_open_domain(leg, domain) for leg in lifecycle.legs):
        return PositionSkipCause.ENTRY_PRICE_OUTSIDE_DOMAIN
    return None


def _backed_price(leg: RoundTripTrade, price_domain: Optional[PriceDomain]) -> Decimal:
    """Price paid for the exposure one FIFO leg held.

    A short in a bounded domain backs the complement of the entry price,
    ``(min_price + max_price) - entry`` (``1 - yes_price`` on ``(0, 1)``). An
    entry outside the open domain cannot be a venue quote and raises.
    """
    if price_domain is None:
        return leg.entry_price
    if not _inside_open_domain(leg, price_domain):
        raise PriceOutsideDomainError(
            f"{leg.instrument_id}: entry price {leg.entry_price} is outside the open price "
            f"domain ({price_domain.min_price}, {price_domain.max_price})"
        )
    if leg.direction == "short":
        return price_domain.min_price + price_domain.max_price - leg.entry_price
    return leg.entry_price


def resolve_outcome_price_domain(
    configured: Optional[PriceDomain], exchange: str, instrument_ids: Sequence[str]
) -> Optional[PriceDomain]:
    """The domain that decides one instrument's backed price.

    The configured ``price_domain`` wins, else a venue quoting binary YES prices gives ``(0, 1)``
    and every other venue ``None`` (linear). Independent of the opt-in admission gate.
    """
    if configured is not None:
        return configured
    venue = resolve_live_execution_venue(exchange=exchange, instruments=instrument_ids)
    if require_venue_descriptors().probability_priced(venue):
        return PriceDomain.probability_scaled()
    return None


def build_position_outcome_metrics(
    lifecycles: Sequence[PositionLifecycle],
    initial_capital: Decimal,
    price_domain: Optional[PriceDomain],
    exchange: str,
) -> PositionOutcomeMetrics:
    """Build the block from closed position lifecycles.

    The domain is decided per lifecycle; the recorded rule is ``DOMAIN_COMPLEMENT_FOR_SHORTS`` when
    any lifecycle used one, else ``ENTRY_PRICE``.
    """
    sum_win = _ZERO
    sum_loss = _ZERO
    deployed = _ZERO
    sum_backed = _ZERO
    win_fees = _ZERO
    loss_fees = _ZERO
    n_pnl_hits = 0
    any_domain = False
    for lifecycle in lifecycles:
        domain = resolve_outcome_price_domain(price_domain, exchange, [lifecycle.instrument_id])
        any_domain = any_domain or domain is not None
        lifecycle_deployed = sum(
            (leg.quantity * _backed_price(leg, domain) for leg in lifecycle.legs), _ZERO
        )
        deployed += lifecycle_deployed
        sum_backed += lifecycle_deployed / lifecycle.quantity
        if lifecycle.is_winner:
            n_pnl_hits += 1
            sum_win += lifecycle.net_pnl
            win_fees += lifecycle.total_fees
        else:
            sum_loss += lifecycle.net_pnl
            loss_fees += lifecycle.total_fees
    return PositionOutcomeMetrics(
        metrics_version=POSITION_OUTCOME_METRICS_VERSION,
        backed_price_rule=(
            BackedPriceRule.DOMAIN_COMPLEMENT_FOR_SHORTS
            if any_domain
            else BackedPriceRule.ENTRY_PRICE
        ),
        capital_base=initial_capital,
        n_positions=len(lifecycles),
        n_instrument_windows=len({lifecycle.instrument_id for lifecycle in lifecycles}),
        n_pnl_hits=n_pnl_hits,
        sum_win_pnl=sum_win,
        sum_loss_pnl=sum_loss,
        deployed_usd=deployed,
        sum_backed_price=sum_backed,
        sum_win_fees=win_fees,
        sum_loss_fees=loss_fees,
    )


def merge_position_outcome_metrics(
    parts: Sequence[PositionOutcomeMetrics],
) -> PositionOutcomeMetrics | UnavailableReason:
    """Sum independent windows' blocks (never average their ratios).

    Windows must share ``capital_base`` (flat capital) and
    ``backed_price_rule``; blocks that disagree cannot be summed meaningfully and
    give ``UnavailableReason.INCONSISTENT_CHILD_BLOCKS`` (never an exception).
    """
    if not parts:
        raise ValueError("cannot merge zero outcome_metrics blocks")
    first = parts[0]
    for part in parts[1:]:
        if (
            part.capital_base != first.capital_base
            or part.backed_price_rule != first.backed_price_rule
        ):
            return UnavailableReason.INCONSISTENT_CHILD_BLOCKS
    win_fees = [p.sum_win_fees for p in parts]
    loss_fees = [p.sum_loss_fees for p in parts]
    fees_reported = all(f is not None for f in win_fees)
    return PositionOutcomeMetrics(
        metrics_version=first.metrics_version,
        backed_price_rule=first.backed_price_rule,
        capital_base=first.capital_base,
        n_positions=sum(p.n_positions for p in parts),
        n_instrument_windows=sum(p.n_instrument_windows for p in parts),
        n_pnl_hits=sum(p.n_pnl_hits for p in parts),
        sum_win_pnl=sum((p.sum_win_pnl for p in parts), _ZERO),
        sum_loss_pnl=sum((p.sum_loss_pnl for p in parts), _ZERO),
        deployed_usd=sum((p.deployed_usd for p in parts), _ZERO),
        sum_backed_price=sum((p.sum_backed_price for p in parts), _ZERO),
        sum_win_fees=(
            sum((f for f in win_fees if f is not None), _ZERO) if fees_reported else None
        ),
        sum_loss_fees=(
            sum((f for f in loss_fees if f is not None), _ZERO) if fees_reported else None
        ),
    )


def position_outcome_metrics_to_block(
    metrics: PositionOutcomeMetrics,
) -> dict[str, object]:
    """Serialize for the stored summary: stats, then derived values."""
    derived: dict[str, Decimal | UnavailableReason] = {
        "return_on_capital": metrics.return_on_capital,
        "return_on_deployed": metrics.return_on_deployed,
        "pnl_hit_rate": metrics.pnl_hit_rate,
        "payoff_ratio": metrics.payoff_ratio,
        "mean_backed_price": metrics.mean_backed_price,
    }
    block: dict[str, object] = {
        "metrics_version": metrics.metrics_version,
        "backed_price_rule": metrics.backed_price_rule.value,
        "capital_base": str(metrics.capital_base),
        "n_positions": metrics.n_positions,
        "n_instrument_windows": metrics.n_instrument_windows,
        "n_pnl_hits": metrics.n_pnl_hits,
        "sum_win_pnl": str(metrics.sum_win_pnl),
        "sum_loss_pnl": str(metrics.sum_loss_pnl),
        "deployed_usd": str(metrics.deployed_usd),
        "sum_backed_price": str(metrics.sum_backed_price),
        "sum_win_fees": None if metrics.sum_win_fees is None else str(metrics.sum_win_fees),
        "sum_loss_fees": None if metrics.sum_loss_fees is None else str(metrics.sum_loss_fees),
        "realized_net_pnl": str(metrics.realized_net_pnl),
    }
    unavailable: dict[str, str] = {}
    for name, value in derived.items():
        if isinstance(value, UnavailableReason):
            block[name] = None
            unavailable[name] = value.value
        else:
            block[name] = str(value)
    block["unavailable"] = unavailable
    return block


def position_outcome_metrics_from_block(
    block: Mapping[str, object],
) -> PositionOutcomeMetrics:
    """Parse a stored block; only the stored statistics are read.

    Raises ``ValueError`` naming the field on a missing or malformed statistic
    and on an unknown ``metrics_version``. The fee sums are the one exception: a
    block stored before they existed has no such key and reads as not reported.
    """
    name = "outcome_metrics"
    require_mapping(block, name)
    win_fees = block.get("sum_win_fees")
    loss_fees = block.get("sum_loss_fees")
    return PositionOutcomeMetrics(
        metrics_version=read_block_field(block, "metrics_version", name, int),
        backed_price_rule=read_block_field(block, "backed_price_rule", name, BackedPriceRule),
        capital_base=read_block_field(block, "capital_base", name, finite_decimal),
        n_positions=read_block_field(block, "n_positions", name, bounded_count),
        n_instrument_windows=read_block_field(block, "n_instrument_windows", name, bounded_count),
        n_pnl_hits=read_block_field(block, "n_pnl_hits", name, bounded_count),
        sum_win_pnl=read_block_field(block, "sum_win_pnl", name, finite_decimal),
        sum_loss_pnl=read_block_field(block, "sum_loss_pnl", name, finite_decimal),
        deployed_usd=read_block_field(block, "deployed_usd", name, finite_decimal),
        sum_backed_price=read_block_field(block, "sum_backed_price", name, finite_decimal),
        sum_win_fees=(
            None
            if win_fees is None
            else read_block_field(block, "sum_win_fees", name, finite_decimal)
        ),
        sum_loss_fees=(
            None
            if loss_fees is None
            else read_block_field(block, "sum_loss_fees", name, finite_decimal)
        ),
    )

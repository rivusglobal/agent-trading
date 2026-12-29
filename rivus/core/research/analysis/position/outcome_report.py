"""Position outcome metrics over the measurable lifecycles, plus the ones left out."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from rivus.core.research.analysis.position.outcome_metrics import (
    PositionOutcomeMetrics,
    build_position_outcome_metrics,
    position_skip_cause,
)
from rivus.core.research.analysis.skipped_position import SkippedPosition
from rivus.core.research.analysis.trade.analyzer import PositionLifecycle
from rivus.core.trading.engine.market.price_domain import PriceDomain


@dataclass(frozen=True)
class PositionOutcomeReport:
    """``metrics`` is computed over the remaining lifecycles only; ``n_lifecycles`` counts all."""

    metrics: PositionOutcomeMetrics
    skipped: tuple[SkippedPosition, ...]
    n_lifecycles: int

    @property
    def skipped_net_pnl(self) -> Decimal:
        return sum((skip.net_pnl for skip in self.skipped), Decimal("0"))

    @property
    def skipped_pnl_hits(self) -> int:
        return sum(1 for skip in self.skipped if skip.net_pnl > 0)


def build_position_outcome_report(
    lifecycles: Sequence[PositionLifecycle],
    initial_capital: Decimal,
    price_domain: Optional[PriceDomain],
    exchange: str,
) -> PositionOutcomeReport:
    """One unmeasurable position never fails the report (standing order 13): it is left out of
    the metrics and listed in ``skipped`` with a fixed cause."""
    kept: list[PositionLifecycle] = []
    skipped: list[SkippedPosition] = []
    for lifecycle in lifecycles:
        cause = position_skip_cause(lifecycle, price_domain, exchange)
        if cause is None:
            kept.append(lifecycle)
        else:
            skipped.append(
                SkippedPosition(
                    lifecycle.instrument_id,
                    lifecycle.entry_timestamp,
                    cause,
                    lifecycle.net_pnl,
                )
            )
    return PositionOutcomeReport(
        metrics=build_position_outcome_metrics(kept, initial_capital, price_domain, exchange),
        skipped=tuple(skipped),
        n_lifecycles=len(lifecycles),
    )

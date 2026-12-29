"""``contract_fetch_window``: the ONE window bound for prediction contract bars.

The parent's prewarm write and the isolated child's read must compute byte-identical
windows so the date-granular cache key matches. Same life rule as
``MarketContext.active_instruments``, so no replayable bar is dropped.
"""

from __future__ import annotations

from datetime import datetime

from rivus.core.prediction_markets.contracts.liveness import overlaps_contract_life
from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
    PredictionContractSpec,
    contract_life_end,
)


def contract_fetch_window(
    spec: PredictionContractSpec,
    backtest_start: datetime,
    backtest_end: datetime,
) -> tuple[datetime, datetime]:
    """Bound ``[backtest_start, backtest_end)`` to ``spec``'s tradeable life.

    Raises:
        ValueError: No overlap (``overlaps_contract_life`` false). The universe resolver
            only admits overlapping contracts, so this is a bug: fail, never skip.
    """
    if not overlaps_contract_life(spec, backtest_start, backtest_end):
        raise ValueError(
            f"Empty contract-fetch window for {spec.instrument_id!r}: contract life "
            f"[{spec.market_start.isoformat()}, {contract_life_end(spec).isoformat()}) does not "
            f"overlap requested window [{backtest_start.isoformat()}, "
            f"{backtest_end.isoformat()}) — the universe resolver should never admit "
            "a contract whose life does not overlap the backtest window (resolution "
            "bug, never a case to silently skip)."
        )
    bounded_start = max(backtest_start, spec.market_start)
    bounded_end = min(backtest_end, contract_life_end(spec))
    return (bounded_start, bounded_end)

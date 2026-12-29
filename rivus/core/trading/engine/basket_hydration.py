"""Shared trading-path basket hydration: declare -> verify coverage -> construct client.

The ONE hydration point for backtest, paper and live. Fails loud BEFORE the engine is
constructed when a strategy declares basket need but the data is missing or unloadable: no
warn-and-substitute-empty.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from rivus.core.market_data.baskets.client import BasketClient
from rivus.core.strategies.capabilities import strategy_declared_basket_etfs

if TYPE_CHECKING:
    from rivus.core.trading.engine.trading_engine import TradingEngine

logger = logging.getLogger(__name__)


def hydrate_basket_client_for_strategy(
    strategy: object,
    engine: "TradingEngine",
    *,
    basket_root: Path | None = None,
) -> None:
    """Verify basket coverage and wire a ``BasketClient`` into ``engine``.

    No-op without declared basket ETFs. Raises ``RuntimeError``, before the run starts, for a
    declared ETF with no coverage in the basket store.
    """
    declared_etfs = strategy_declared_basket_etfs(strategy)
    if not declared_etfs:
        return

    client = BasketClient(basket_root=basket_root)
    missing = [etf_id for etf_id in declared_etfs if not client.has_coverage(etf_id)]
    if missing:
        raise RuntimeError(
            f"Strategy {type(strategy).__name__} declares basket need for "
            f"{missing} but no basket data is available in the store. "
            "Before this run, publish them into the local store: "
            f"python -m rivus.adapters.sec.basket_publisher --etfs {' '.join(missing)}"
        )

    engine.set_basket_client(client)
    logger.info(
        "basket_client_hydrated",
        extra={"strategy": type(strategy).__name__, "declared_etfs": declared_etfs},
    )

"""The non-venue construction a backtest receives from its launcher.

The framework never builds a funding client or derives the data closure itself; the
launcher passes one :class:`BacktestServices` in ``RunWiring.backtest_services``,
and a backtest that needs it and lacks it refuses.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Optional, Protocol

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig
    from rivus.core.market_data.funding_types import FundingBar
    from rivus.core.strategies.capabilities import EngineStrategy


class FundingRateReader(Protocol):
    """The funding history a backtest charges and hands its strategy."""

    def get_funding_rates(
        self, instrument_id: str, start: datetime, end: datetime, use_cache: bool = True
    ) -> list[FundingBar]: ...


@dataclass(frozen=True)
class BacktestServices:
    """``funding_rate_client`` makes a funding-rate client; ``closure_warmup_windows`` derives
    the prewarm start of every declared ``(instrument_id, frequency)`` bar series."""

    funding_rate_client: Callable[[], FundingRateReader]
    closure_warmup_windows: Callable[
        [RivusConfig, EngineStrategy], Mapping[tuple[str, str], datetime]
    ]


def require_backtest_services(
    services: Optional[BacktestServices], needed_by: str
) -> BacktestServices:
    """``services``, or a refusal naming what needed them."""
    if services is None:
        raise RuntimeError(
            f"{needed_by} needs the launcher to wire backtest services "
            "(RunWiring.backtest_services)"
        )
    return services

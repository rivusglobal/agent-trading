"""What ``AlphaIcRunner`` is constructed over."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, List, Mapping, Optional

if TYPE_CHECKING:
    from rivus.core.market_data.bars.provider import BarProvider
    from rivus.core.market_data.catalog.index_membership import MembershipSchedule
    from rivus.core.market_data.trading_calendar import MarketCalendar
    from rivus.core.research.features.alpha.family import AlphaFamily


@dataclass(frozen=True, kw_only=True)
class AlphaIcRunnerSetup:
    """The family, data source and universe split of one ``AlphaIcRunner``.

    ``membership`` (an index universe) shows the family only that day's members and references.
    """

    family: AlphaFamily
    provider: BarProvider
    instruments: List[str]
    market_calendar: MarketCalendar
    frequency: str = "1h"
    basket_root: Optional[Path] = None
    score_instruments: Optional[List[str]] = None
    reference_frequencies: Mapping[str, str] = field(default_factory=dict)
    membership: Optional[MembershipSchedule] = None

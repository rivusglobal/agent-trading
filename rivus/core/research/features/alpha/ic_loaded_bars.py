"""The bars one ``AlphaIcRunner`` run loaded, per usable instrument, and the ones it skipped."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    import pandas as pd

    from rivus.core.market_data.bars.bar_builder import Bar
    from rivus.core.research.features.alpha.columnar_bar_loader import ColumnarInstrumentBars


@dataclass(frozen=True)
class AlphaIcLoadedBars:
    """``all_bars`` keeps the warmup before ``start``; ``closes``/``volumes`` hold
    ``[start, end]``.

    ``first_load_error`` / ``first_grid_skip_cause`` let a run with nothing usable fail
    with the first defect. ``invalid_vendor_ids`` broke an OHLC invariant: skipped, never
    repaired, with their own share cap.
    """

    all_bars: Dict[str, List[Bar]]
    closes: Dict[str, pd.Series]
    volumes: Dict[str, pd.Series]
    skipped_instruments: Dict[str, str]
    first_load_error: Optional[BaseException]
    first_grid_skip_cause: Optional[str]
    invalid_vendor_ids: Tuple[str, ...] = ()
    columnar_bars: Optional[Dict[str, ColumnarInstrumentBars]] = None

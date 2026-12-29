"""No vendor has the required bars; a transport fault is a FAILED outcome.

A ``BarEnsureFailedError`` so every handler of an unensured window still catches it. Each
``lacking`` result names the instrument, the window, the vendors tried and the earliest covered
start.
"""

from __future__ import annotations

from typing import Sequence

from rivus.core.market_data.bars.ensure.bar_ensure_failed_error import BarEnsureFailedError
from rivus.core.market_data.bars.ensure.vendor_lacks_bars_outcome import VendorLacksBarsOutcome


class VendorLacksBarsError(BarEnsureFailedError):
    def __init__(self, lacking: Sequence[VendorLacksBarsOutcome]) -> None:
        super().__init__(lacking)
        self.lacking = tuple(lacking)

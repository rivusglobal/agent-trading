"""Required bars are absent and the source cannot supply them (EMPTY / NOT_YET / DEFERRED / FAILED).

A ``FileNotFoundError`` so a declared object that stays missing fails like the unensured miss did.
"""

from __future__ import annotations

from typing import Sequence

from rivus.core.market_data.bars.ensure.outcome import Outcome


class BarEnsureFailedError(FileNotFoundError):
    def __init__(self, failed: Sequence[Outcome]) -> None:
        lines = "; ".join(result.describe() for result in failed)
        super().__init__(f"{len(failed)} required bar window(s) could not be ensured: {lines}")
        self.failed = tuple(failed)

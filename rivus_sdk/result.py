"""Alpha result object for Rivus local authoring."""

from __future__ import annotations

from rivus_sdk.types import AlphaSignalMap


class AlphaResult(dict):
    """Local-authoring result that satisfies the framework dict contract."""

    signals: AlphaSignalMap

    def __init__(self, *, signals: AlphaSignalMap) -> None:
        super().__init__(signals)
        self.signals = signals

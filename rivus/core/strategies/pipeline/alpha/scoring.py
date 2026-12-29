"""AlphaScoring: where a CombinedAlphaFamily gets its alpha scores."""

from __future__ import annotations

from enum import StrEnum


class AlphaScoring(StrEnum):
    """``STORED`` reads persisted signal parquets; ``INLINE`` runs each alpha's own
    ``compute`` on the engine's ``DataContext`` at the decision instant."""

    STORED = "stored"
    INLINE = "inline"

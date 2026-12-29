"""ScoreSign — the resolved orientation applied to an alpha's scores.

``"auto"`` is deliberately NOT a member: it is a *request* mode for the IC
evaluators ("compare both orientations and pick one"), and has no meaning at
trade-construction time, where only a resolved outcome is admissible.
"""

from __future__ import annotations

from enum import StrEnum


class ScoreSign(StrEnum):
    """Orientation applied to alpha scores before portfolio construction."""

    IDENTITY = "identity"
    NEGATE = "negate"

    @property
    def multiplier(self) -> float:
        """Return the scalar multiplier this orientation applies to a score."""
        if self is ScoreSign.IDENTITY:
            return 1.0
        if self is ScoreSign.NEGATE:
            return -1.0

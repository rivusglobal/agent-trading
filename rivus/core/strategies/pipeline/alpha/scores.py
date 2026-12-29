"""AlphaScores: the output of one alpha family's ``compute``.

A cross-sectional score for every instrument in the universe from a single feature.
This is the IC-gated seam: the evaluator reads the same ``compute`` the trading
wrapper runs, never a post-selection subset (selection bias).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AlphaScores:
    """Per-instrument cross-sectional scores from one feature."""

    feature_name: str
    scores: dict[str, float]

    def __post_init__(self) -> None:
        if not self.feature_name:
            raise ValueError("AlphaScores.feature_name must be non-empty")

"""CombinationMethod — how N alpha signals reduce to one cross-sectional score.

Every member names a real reduction the family implements. There is deliberately
NO ``LLM_FREEHAND`` member here: "let an LLM write the strategy" is a
strategy-authoring choice carried by
:class:`rivus.application.strategies.spec.enums.CombinationMethod` (a separate, same-named enum
at the spec boundary), not a way of combining scores. The two enums are mapped at
the one place that selects a template, never aliased.
"""

from __future__ import annotations

from enum import StrEnum


class CombinationMethod(StrEnum):
    """Per-instrument reduction applied across N alpha score columns.

    Majority vote scores the mean of the agreeing alphas; an exact tie is 0.0.
    """

    EQUAL_WEIGHT = "equal_weight"
    MAJORITY_VOTE = "majority_vote"

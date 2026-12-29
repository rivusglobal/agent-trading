"""The identity of a signal that was calculated again after a calculation was corrected."""

from __future__ import annotations

import hashlib
from collections.abc import Collection

from rivus.core.research.analysis.constant import CALCULATION_RULES


def recalculated_alpha_id(alpha_id: str, rules: int = CALCULATION_RULES) -> str:
    """One id per old signal and rules number, so asking twice can only give one new signal."""
    digest = hashlib.sha256(f"recalculated\0{alpha_id}\0{rules}".encode()).hexdigest()
    return f"v-{digest[:16]}"


def replaced_alpha_ids(accepted_ids: Collection[str]) -> frozenset[str]:
    """Each old signal of ``accepted_ids`` whose recalculation is among them as well.

    The two are almost equal, so a choice by correlation would keep the old one and drop the new.
    """
    present = frozenset(accepted_ids)
    return frozenset(
        alpha_id
        for alpha_id in present
        if not present.isdisjoint(
            recalculated_alpha_id(alpha_id, rules) for rules in range(1, CALCULATION_RULES + 1)
        )
    )

"""A signal that was calculated again takes the place of the old one, and of no other."""

from __future__ import annotations

from rivus.core.research.analysis.constant import CALCULATION_RULES
from rivus.core.research.analysis.recalculated import recalculated_alpha_id, replaced_alpha_ids


def test_one_id_for_each_old_signal_and_rules_number() -> None:
    ids = {recalculated_alpha_id(a, r) for a in ("v-1", "v-2") for r in (1, 2)}
    assert len(ids) == 4
    assert recalculated_alpha_id("v-1") == recalculated_alpha_id("v-1", CALCULATION_RULES)


def test_only_the_old_signal_of_an_accepted_pair_is_left_out() -> None:
    new = recalculated_alpha_id("old")
    assert replaced_alpha_ids(["other", "old", new]) == {"old"}
    assert replaced_alpha_ids(["other", "old"]) == set(), "the new one is not accepted"
    assert replaced_alpha_ids(["old", recalculated_alpha_id("old", 1)]) == {"old"}

"""A duration that is not a whole number of bars is the author's error, with its numbers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from rivus.core.contracts.errors import CandidateContractViolationError
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.fields.data_context import DataContext


def test_a_fractional_bar_duration_is_a_candidate_contract_violation() -> None:
    context = SimpleNamespace(
        bar_frequency="1h", bar_grid=SimpleNamespace(bar_frequency=Frequency.H_1)
    )
    with pytest.raises(CandidateContractViolationError, match="1400 min .* 1h bars"):
        DataContext.bars_for_minutes(cast(DataContext, context), 1400)

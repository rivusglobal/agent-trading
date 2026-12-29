"""A PARTIAL ensure outcome is stored data that is not the whole window."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from rivus.core.market_data.bars.ensure.bar_ensure_failed_error import BarEnsureFailedError
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.outcome import Outcome, OutcomeStatus
from rivus.core.market_data.bars.ensure.types import Outcomes

T0 = datetime(2026, 9, 1, tzinfo=timezone.utc)
T1 = datetime(2026, 12, 8, tzinfo=timezone.utc)
SPAN = "stored 2026-09-24..2026-11-24, requested from 2026-09-01"


def _partial() -> Outcome:
    request = BarEnsureRequest("finra_short_interest", "AAPL", "field", T0, T1)
    return Outcome(request, OutcomeStatus.PARTIAL, "v1", T1, SPAN)


def test_a_partial_unit_is_not_a_success_and_names_its_span() -> None:
    outcomes = Outcomes((_partial(),))

    assert outcomes.failed() == (_partial(),)
    with pytest.raises(BarEnsureFailedError, match="2026-09-24"):
        outcomes.require_all()


def test_a_partial_unit_is_counted_apart_and_its_version_is_in_the_digest() -> None:
    outcomes = Outcomes((_partial(),))

    assert (outcomes.count(OutcomeStatus.PARTIAL), outcomes.count(OutcomeStatus.FETCHED)) == (1, 0)
    assert outcomes.versions_digest()[0] == 1

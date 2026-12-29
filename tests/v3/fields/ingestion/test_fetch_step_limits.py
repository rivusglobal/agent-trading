"""The limits of one fetch-step look are the numbers the design section states."""

from __future__ import annotations

from rivus.core.contracts import rivus_constant


def test_a_fetch_step_look_is_bounded_as_the_design_states() -> None:
    assert rivus_constant.FIELD_FETCH_STEP_ROUTE_PATH == "/fields/fetch-step"
    assert rivus_constant.FIELD_FETCH_STEP_MAX_FIELDS == 200
    assert rivus_constant.FIELD_FETCH_STEP_MAX_INSTRUMENTS == 1000
    assert rivus_constant.FIELD_FETCH_STEP_MIN_INTERVAL_SECONDS == 30.0

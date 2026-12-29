"""A Polymarket live engine gets its order-placing builder only from the engine child entry."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from rivus.adapters.polymarket.execution import (
    EngineChildEntryRequiredError,
    polymarket_components,
)


def test_a_run_without_the_engine_child_builder_refuses_a_live_engine() -> None:
    runner = cast(Any, SimpleNamespace(_live_components=None))
    with pytest.raises(EngineChildEntryRequiredError):
        polymarket_components(cast(Any, object()), runner, None, cast(Any, object()))


def test_the_engine_child_builder_gets_the_launcher_objects_and_its_product_returns() -> None:
    produced = cast(Any, object())
    seen: list[tuple[object, ...]] = []

    def builder(*args: object) -> object:
        seen.append(args)
        return produced

    runner = cast(Any, SimpleNamespace(_live_components=builder))
    config, recorder, state = (cast(Any, object()) for _ in range(3))

    assert polymarket_components(config, runner, recorder, state) is produced
    assert len(seen) == 1
    assert all(a is b for a, b in zip(seen[0], (config, runner, recorder, state), strict=True))

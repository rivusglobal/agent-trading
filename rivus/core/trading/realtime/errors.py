"""Errors of ``rivus.core.trading.realtime``."""

from __future__ import annotations

from typing import Tuple


class EngineFieldNotDeclaredError(RuntimeError):
    def __init__(self, missing_fields: Tuple[str, ...]) -> None:
        self.missing_fields = missing_fields
        super().__init__(
            f"The strategy declares external fields {list(missing_fields)} that are not in "
            "config.required_fields, so the engine FieldStore would not register them and the "
            "first decision bar would raise UnknownFieldError. Add them to "
            "config.required_fields before starting the engine."
        )


class WarmupEmptyHistoryError(RuntimeError):
    """Empty source-of-truth history for a stream whose feed is continuous (a real gap)."""


class WarmupPlanError(RuntimeError):
    """A planned warmup window is inverted: a planner bug, never a per-contract data absence.

    Deliberately NOT a ``EmptyWindowError`` (and not in the warmup skip fault set), so a
    window-arithmetic bug stops the engine instead of being skipped as "no trades in the window".
    """

"""Errors of ``rivus.core.trading.engine.field``."""

from __future__ import annotations


class FieldNotLiveCapableError(RuntimeError):
    def __init__(self, field_names: tuple[str, ...]) -> None:
        self.field_names = field_names
        super().__init__(
            f"declared external field(s) {list(field_names)} have no live producer: they are "
            "BAR-cadence or LAST_IN_GRID/SUM_IN_GRID (no live writer fills the current bar "
            "bucket), or a wallet-flow field (no engine writes it any more). A paper/live "
            "engine would silently read NaN or hold forever, so Rivus refuses to run one "
            "that requires such a field."
        )

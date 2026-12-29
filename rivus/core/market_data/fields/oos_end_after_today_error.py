"""Raised when an alpha-eval with external fields declares an ``oos_end`` after today."""

from __future__ import annotations

from datetime import date


class OosEndAfterTodayError(ValueError):
    """No field series can be proven to reach a future ``oos_end``."""

    def __init__(self, oos_end: date, today: date) -> None:
        self.oos_end = oos_end
        self.today = today
        super().__init__(
            f"oos_end {oos_end.isoformat()} is after today ({today.isoformat()} UTC): no field "
            "series can be proven to reach it. Declare an oos_end on or before today."
        )

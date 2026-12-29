"""ReturnForecast — a forecaster's expected-return output."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReturnForecast:
    """Per-instrument expected returns over a fixed horizon.

    Returns are fractions (``0.01`` = 1%).
    """

    horizon: int
    expected_returns: dict[str, float]

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError(f"ReturnForecast.horizon must be >= 1, got {self.horizon}")

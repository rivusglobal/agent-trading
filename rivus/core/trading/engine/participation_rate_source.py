"""Where a backtest's resolved participation rate came from."""

from __future__ import annotations

from enum import StrEnum


class ParticipationRateSource(StrEnum):
    """DECLARED: the launch named a rate. DEFAULT: resolved from the exchange."""

    DECLARED = "declared"
    DEFAULT = "default"

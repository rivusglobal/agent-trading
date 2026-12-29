"""The execution path a live engine builds for its orders, as an opaque id.

A venue package declares the paths it serves (``VenueRoute.execution_venue``); the framework only
compares them. The generic path is the exchange named by ``RivusConfig.exchange``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, NewType, Protocol

LiveExecutionVenue = NewType("LiveExecutionVenue", str)

EXCHANGE_ADAPTER: Final[LiveExecutionVenue] = LiveExecutionVenue("exchange_adapter")


class ExecutionPathResolver(Protocol):
    """A venue's rule for claiming a config: its path, or ``None`` when the config is not its."""

    def __call__(
        self, *, exchange: str, instruments: Sequence[str], declares_prediction_universe: bool
    ) -> LiveExecutionVenue | None: ...

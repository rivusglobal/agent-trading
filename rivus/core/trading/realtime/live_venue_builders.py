"""The per-venue builders of live and confirm components, installed from ``compose``.

A venue package owns how its live engine stack is built; ``create_runtime_components`` only asks
for the builder of the resolved execution path. An unmapped path is a ``KeyError``, never a silent
fall-through to the exchange adapter.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig
    from rivus.core.trading.live.io import StateStore
    from rivus.core.trading.realtime.live_recorder import LiveRecorder
    from rivus.core.trading.realtime.live_runner import LiveRunner
    from rivus.core.trading.realtime.runtime_components import RealtimeRuntimeComponents

LiveComponentsBuilder = Callable[
    ["RivusConfig", "LiveRunner", Optional["LiveRecorder"], "StateStore"],
    "RealtimeRuntimeComponents",
]
ConfirmComponentsBuilder = Callable[
    ["RivusConfig", Optional["LiveRecorder"]], "RealtimeRuntimeComponents"
]


@dataclass(frozen=True)
class LiveVenueBuilders:
    """``live`` has an entry for every execution path; ``confirm`` one per confirm-eligible path."""

    live: Mapping[LiveExecutionVenue, LiveComponentsBuilder]
    confirm: Mapping[LiveExecutionVenue, ConfirmComponentsBuilder]


_builders: LiveVenueBuilders | None = None


def set_live_venue_builders(builders: LiveVenueBuilders) -> None:
    """Install the process's live and confirm component builders."""
    global _builders
    _builders = builders


def require_live_venue_builders() -> LiveVenueBuilders:
    """The installed builders; raises when this process never installed them."""
    if _builders is None:
        raise RuntimeError(
            "live venue builders are not installed; the program's start-up code must install them"
        )
    return _builders

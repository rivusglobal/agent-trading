"""The venue and vendor URLs the entry point installs for the engine egress allowlist."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from rivus.core.contracts.venue.constant import VenueId

_source: EngineEgressUrlSource | None = None


@dataclass(frozen=True)
class EngineEgressUrlSource:
    venue_urls: Callable[[VenueId], tuple[str, ...]]
    public_market_data_urls: Callable[[VenueId], tuple[str, ...]]
    vendor_urls: Callable[[], tuple[str, ...]]


def set_engine_egress_url_source(source: EngineEgressUrlSource) -> None:
    """Install the process's engine egress URL source."""
    global _source
    _source = source


def require_engine_egress_url_source() -> EngineEgressUrlSource:
    """The installed source; raises when this process never installed one."""
    if _source is None:
        raise RuntimeError(
            "engine egress url source is not installed; "
            "the program's start-up code must install it "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _source

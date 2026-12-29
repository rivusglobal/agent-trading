"""Small OKX value types: connection, signed request, client settings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from rivus.core.market_data.types import ReconnectPolicy


@dataclass(frozen=True)
class OkxConnection:
    """Where the OKX adapter connects and how fast it may call."""

    base_url: str
    rate_limit_per_second: int
    simulated: bool = False


@dataclass(frozen=True)
class OkxRequest:
    """One signed OKX HTTP request as the transport sends it."""

    method: str
    url: str
    request_path: str
    body_str: str


@dataclass(frozen=True)
class OkxConnectionSettings:
    """Endpoints, reconnect policy and heartbeat of an ``OKXClient``."""

    websocket_url: Optional[str] = None
    rest_base_url: Optional[str] = None
    reconnect: ReconnectPolicy = ReconnectPolicy(delay_seconds=5.0, max_reconnects=1000)
    ping_interval: float = 25.0

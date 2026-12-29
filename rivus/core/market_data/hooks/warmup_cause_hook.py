"""The process facts a ``WarmupSeedError`` reads: the environment and a ``requests`` exchange."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class HttpExchange:
    """The status and request URL of the HTTP exchange a transport exception carries."""

    status: int | None
    url: str | None


@dataclass(frozen=True)
class WarmupCauseReaders:
    """``environment`` returns the process environment; ``http_exchange`` reads a transport
    exception's exchange, or ``None`` when the exception is not a transport exception."""

    environment: Callable[[], Mapping[str, str]]
    http_exchange: Callable[[BaseException], HttpExchange | None]


_readers: WarmupCauseReaders | None = None


def set_warmup_cause_readers(readers: WarmupCauseReaders) -> None:
    """Install the app-side readers."""
    global _readers
    _readers = readers


def require_warmup_cause_readers() -> WarmupCauseReaders:
    """Return the installed readers, or raise if unwired."""
    if _readers is None:
        raise RuntimeError(
            "warmup cause readers are not installed; "
            "the program's start-up code must install them "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _readers

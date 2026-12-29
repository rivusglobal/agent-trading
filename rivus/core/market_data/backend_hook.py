"""The cross-process coordination backend the fetch claim and rate-limit cooldown use."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

# pk -> the partition's backend (``PostgresBackend``), or ``None``.
CoordinationBackendFactory = Callable[[str], Any | None]

_factory: CoordinationBackendFactory | None = None
_FACTORY_OVERRIDE: ContextVar[CoordinationBackendFactory | None] = ContextVar(
    "rivus_coordination_backend_factory_override", default=None
)


def set_coordination_backend_factory(factory: CoordinationBackendFactory) -> None:
    """Install the app-side partition-backend builder."""
    global _factory
    _factory = factory


@contextmanager
def override_coordination_backend_factory(
    factory: CoordinationBackendFactory,
) -> Iterator[None]:
    """Temporarily install ``factory`` in the active context and restore on exit."""
    token = _FACTORY_OVERRIDE.set(factory)
    try:
        yield
    finally:
        _FACTORY_OVERRIDE.reset(token)


def require_coordination_backend_factory() -> CoordinationBackendFactory:
    """Return the active partition-backend builder, or raise if unwired."""
    factory = _FACTORY_OVERRIDE.get()
    if factory is None:
        factory = _factory
    if factory is None:
        raise RuntimeError(
            "coordination backend factory is not installed; "
            "the program's start-up code must install it "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return factory


def clear_coordination_backend_factory() -> None:
    """Drop the installed builder (tests)."""
    global _factory
    _factory = None

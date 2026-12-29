"""Hooks for reproducibility stamps and worldview horizon, installed by the app at
process start so ``ReportWriter`` need not import app services.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rivus.core.backtesting.reproducibility.constant import UnstampedReason
    from rivus.core.backtesting.reproducibility.types import UnstampedMarker

_BuildStamp = Callable[..., Any]
_ResolveHorizon = Callable[..., Any]

_build_stamp: _BuildStamp | None = None
_unstamped_marker_factory: Callable[[UnstampedReason], UnstampedMarker] | None = None
_unstamped_reason_sandbox: UnstampedReason | None = None
_resolve_horizon: _ResolveHorizon | None = None


def set_reproducibility_hooks(
    *,
    build_stamp: _BuildStamp,
    unstamped_marker_factory: Callable[[UnstampedReason], UnstampedMarker],
    unstamped_reason_sandbox: UnstampedReason,
    resolve_horizon: _ResolveHorizon,
) -> None:
    """Install app-side reproducibility helpers used by ``ReportWriter``."""
    global _build_stamp, _unstamped_marker_factory, _unstamped_reason_sandbox, _resolve_horizon
    _build_stamp = build_stamp
    _unstamped_marker_factory = unstamped_marker_factory
    _unstamped_reason_sandbox = unstamped_reason_sandbox
    _resolve_horizon = resolve_horizon


def clear_reproducibility_hooks() -> None:
    """Drop installed hooks (tests)."""
    global _build_stamp, _unstamped_marker_factory, _unstamped_reason_sandbox, _resolve_horizon
    _build_stamp = None
    _unstamped_marker_factory = None
    _unstamped_reason_sandbox = None
    _resolve_horizon = None


def require_build_reproducibility_stamp() -> _BuildStamp:
    if _build_stamp is None:
        raise RuntimeError(
            "reproducibility hooks are not installed; the program's start-up code must install them"
        )
    return _build_stamp


def require_sandbox_unstamped_marker() -> UnstampedMarker:
    if _unstamped_marker_factory is None or _unstamped_reason_sandbox is None:
        raise RuntimeError(
            "reproducibility hooks are not installed; the program's start-up code must install them"
        )
    return _unstamped_marker_factory(_unstamped_reason_sandbox)


def require_resolve_worldview_horizon() -> _ResolveHorizon:
    if _resolve_horizon is None:
        raise RuntimeError(
            "reproducibility hooks are not installed; the program's start-up code must install them"
        )
    return _resolve_horizon

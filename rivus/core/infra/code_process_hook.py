"""The in-process tenant-code guard the entry point installs for library callers."""

from __future__ import annotations

from typing import Callable

_guard: Callable[[str], None] | None = None


def set_user_code_process_guard(guard: Callable[[str], None]) -> None:
    """Install the process's guard that refuses an in-process tenant-code import."""
    global _guard
    _guard = guard


def require_user_code_process(site: str) -> None:
    """Run the installed guard; raises when this process never installed one."""
    if _guard is None:
        raise RuntimeError(
            "user-code process guard is not installed; the program's start-up code must install it"
        )
    _guard(site)

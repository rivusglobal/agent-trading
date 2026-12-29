"""The process-environment reader the entry point installs for library callers.

Library modules never touch ``os.environ``.
"""

from __future__ import annotations

from collections.abc import Callable

_reader: Callable[[str], str | None] | None = None


def set_process_env_reader(reader: Callable[[str], str | None]) -> None:
    """Install the reader of this process's environment (``None`` when a variable is unset)."""
    global _reader
    _reader = reader


def read_process_env(name: str) -> str | None:
    """The variable's value now, ``None`` when unset; raises when no reader was installed."""
    if _reader is None:
        raise RuntimeError(
            "process env reader is not installed; "
            "the program's start-up code must install it "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _reader(name)

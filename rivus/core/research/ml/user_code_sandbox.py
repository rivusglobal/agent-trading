"""The platform hooks a bounded user-code child is launched under."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class UserCodeSandbox:
    """Injected by the caller.

    ``verify`` returns None or raises; any other return value is a contract
    violation and refuses the spawn. It may harden the parent (e.g. make it
    non-dumpable). ``wrap_command`` returns the base child argv wrapped in the
    caller's isolation prefix.
    """

    verify: Callable[[], object]
    wrap_command: Callable[[list[str]], list[str]]


# A command that is itself the PID namespace's init loses its signals: the kernel drops every
# signal PID 1 has no handler for (SIGXCPU at the CPU soft limit), and util-linux ``unshare``
# reports a signal-killed init inconsistently across versions (rc 1 with a sigprocmask error
# on 2.39, never SIGXCPU on 2.41). A shell init keeps the command at PID 2, where signals
# behave as usual, and reports its death as the shell convention ``128 + signal``.
_INIT_SCRIPT = '"$@"; exit $?'
NAMESPACE_INIT_ARGV: tuple[str, ...] = ("sh", "-c", _INIT_SCRIPT, "rivus-namespace-init")
_SHELL_SIGNAL_EXIT_BASE = 128
_MAX_SIGNAL_NUMBER = 64


def namespace_init_command(base_cmd: list[str]) -> list[str]:
    """``base_cmd`` run as the child of a shell that is the PID namespace's init."""
    return [*NAMESPACE_INIT_ARGV, *base_cmd]


def namespace_child_returncode(cmd: list[str], returncode: int) -> int:
    """The ``Popen`` returncode a command run directly would have had.

    Only a command launched through :func:`namespace_init_command` is translated (``128 + signal``
    becomes ``-signal``).
    """
    signal_number = returncode - _SHELL_SIGNAL_EXIT_BASE
    if _INIT_SCRIPT in cmd and 0 < signal_number <= _MAX_SIGNAL_NUMBER:
        return -signal_number
    return returncode

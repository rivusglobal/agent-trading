"""What one boot-time confinement probe observed."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ProbeOutcome(StrEnum):
    CONFINED = "confined"
    INCOMPLETE = "incomplete"
    UNAVAILABLE = "unavailable"
    UNSUPPORTED_PLATFORM = "unsupported_platform"
    PROBE_FAILED = "probe_failed"


@dataclass(frozen=True)
class ConfinementProbeResult:
    """``outcome`` CONFINED means every check held; otherwise ``detail`` says why and the
    check booleans are False (not observed).

    ``parent_environ_blocked`` also holds via the non-dumpable flag; only
    ``outside_read_blocked`` proves Landlock (ENOENT is not a denial). Seccomp checks
    count only EPERM. Controlled checks (inet socket, unshare, ptrace, execve) are re-run
    unconfined: ``<check>_inconclusive`` means the control was refused too, so
    ``*_blocked`` is False and the outcome INCOMPLETE (except ``unshare``, which is
    informational). Landlock, AF_UNIX and file-mutation checks have no control; mutation
    checks use a file the probe owns outside the Landlock roots.
    """

    outcome: ProbeOutcome
    kernel_release: str
    detail: str
    af_unix_works: bool
    inet_socket_blocked: bool
    parent_environ_blocked: bool
    outside_read_blocked: bool
    tmp_write_blocked: bool
    truncate_blocked: bool
    chmod_blocked: bool
    chown_blocked: bool
    utime_blocked: bool
    xattr_blocked: bool
    unshare_blocked: bool
    ptrace_blocked: bool
    execve_blocked: bool
    inet_socket_inconclusive: bool
    unshare_inconclusive: bool
    ptrace_inconclusive: bool
    execve_inconclusive: bool

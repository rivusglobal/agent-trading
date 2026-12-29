"""Resource-bounded subprocess execution of user-submitted ml_label code.

One subprocess computes all user feature columns for all bars, a second the label targets
(per run, not per bar). The child:

- sets CPU-time and open-file rlimits first, before importing rivus.core
  (:func:`_rlimit_prelude`; never ``preexec_fn``);
- inherits only an ALLOWLIST of infra env vars, so no secret is in its environment;
- is killed on a wall-clock timeout;
- runs under ``unshare --net`` when the host can create a network namespace.

Built-in label transforms are trusted and never routed here. The credentialed parent never
imports or instantiates user code: it materializes and hash-verifies the source, and
import, ``__init__`` and ``calculate()`` all happen in the child; the child needs no store
credentials.

This is not a security boundary: run untrusted user code only inside your own
operating-system isolation.

The caller installs a :class:`UserCodeSandbox` (:func:`set_user_code_sandbox`) and a
:class:`BoundedChildRunner`; without both, every spawn is refused. Before each spawn ``verify``
must return None, and the child runs under ``wrap_command``.
"""

from __future__ import annotations

import logging
import signal
import sys
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import IO, TYPE_CHECKING, Any, Sequence, cast

from rivus.core.infra.process.deployed_env import get_rivus_env
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.research.ml.bounded_user_ml_result import read_label_results
from rivus.core.research.ml.user_code_sandbox import UserCodeSandbox

if TYPE_CHECKING:
    import pandas as pd

    from rivus.core.research.ml.target.result import TargetResult
    from rivus.core.research.ml.target.spec import TargetSpec

logger = logging.getLogger(__name__)

# Internal parent→child payload contract. Not a product boundary — this dict is
# pickled by the parent and read by the child WE spawn, never crosses an API or
# reaches user code. ``sources`` is a list of (source_code, class_name)
# pairs; the remaining keys are mode-specific inputs.
_Payload = dict[str, Any]


# How much of the child's last stderr line survives into the parent's error.
# Named because a test pins that this module's own diagnostics fit inside it: a
# message longer than this loses its tail exactly where an operator reads it, and
# a duplicated literal would let the two drift apart silently.
BOUNDED_CHILD_DETAIL_MAX_CHARS = 500


class BoundedUserMLMode(StrEnum):
    """What the bounded child computes; the payload's ``mode`` value."""

    LABEL = "label"


class BoundedUserMLExecError(RuntimeError):
    """Raised when the bounded user-ml-code subprocess fails, hangs, or is killed."""


@dataclass(frozen=True)
class BoundedChildRequest:
    """One bounded child to spawn: its pickled ``payload`` and its limits."""

    payload: _Payload
    wrap_command: Callable[[list[str]], list[str]]
    cpu_time_limit_s: int
    wall_clock_timeout_s: float


@dataclass(frozen=True)
class BoundedChildRun:
    """A finished child: exit code, escaped output tails, and the untrusted result file.

    ``open_result`` opens the result once (no symlink follow, no FIFO hang) and raises
    ValueError for a non-regular or oversized file; it is valid only while the run is being
    interpreted.
    """

    returncode: int
    stdout_text: str
    stderr_text: str
    result_present: bool
    open_result: Callable[[], IO[bytes]]


@dataclass(frozen=True)
class BoundedChildRunner:
    """The process-spawning port the entry point installs.

    ``run`` spawns the child, hands the finished :class:`BoundedChildRun` to ``interpret``
    before its scratch space is removed, and returns what ``interpret`` returns; it raises
    :class:`BoundedUserMLExecError` on a wall-clock timeout. ``network_isolation_available``
    says whether a network namespace can be created for the child.
    """

    network_isolation_available: Callable[[], bool]
    run: Callable[[BoundedChildRequest, Callable[[BoundedChildRun], object]], object]


# Installed once per process by the platform worker; None = refuse every spawn.
_user_code_sandbox: UserCodeSandbox | None = None
_bounded_child_runner: BoundedChildRunner | None = None


def set_user_code_sandbox(sandbox: UserCodeSandbox) -> None:
    """Install the sandbox :func:`_run_bounded` verifies and launches under."""
    global _user_code_sandbox
    _user_code_sandbox = sandbox


def set_bounded_child_runner(runner: BoundedChildRunner) -> None:
    """Install the runner that spawns the bounded child."""
    global _bounded_child_runner
    _bounded_child_runner = runner


# CPU-time ceiling for the whole per-run user-code call. Computing every user
# feature column across a multi-year hourly panel (one ``compute()`` per bar) or
# a full-panel label ``calculate()`` is far heavier than the 30-second interface
# smoke check, but it is still not unbounded: 20 minutes of CPU time comfortably
# covers a real training panel while guaranteeing a transform stuck in a
# CPU-bound infinite loop is killed by SIGXCPU rather than pinning a core
# forever. It is deliberately below the sibling strategy-backtest bound (1800s):
# a single user family/label call is one stage of an ML job, not a whole backtest,
# and the ML job's own outer pod deadline is the coarser bound. This ceiling can
# be relaxed per-call via the ``cpu_time_limit_s`` argument for unusually large
# panels.
_RLIMIT_CPU_SECONDS: int = 1200

# Wall-clock hard-kill for the subprocess. Larger than the CPU-time limit because
# a legitimate call spends wall-clock time on interpreter start, imports (numpy /
# pandas / rivus.core), and un/pickling the panel that does not count against
# CPU time.
_WALL_CLOCK_TIMEOUT_S: float = 1500.0

# ``RIVUS_ENV`` values where a missing network namespace refuses the run.
_NETWORK_ISOLATION_REQUIRED_ENVS: frozenset[str] = frozenset({"prod", "staging"})


# Every forwarded child line is prefixed so user code cannot forge worker log lines.
_CHILD_OUTPUT_LINE_PREFIX = "[user-code] "


def _forward_child_output(text: str, stream: IO[str]) -> None:
    """Write ``text`` to the worker's ``stream``, one prefixed line per child line."""
    for line in text.splitlines():
        stream.write(f"{_CHILD_OUTPUT_LINE_PREFIX}{line}\n")


def _requires_network_isolation(rivus_env: "str | None") -> bool:
    """Return True when the deploy environment mandates network isolation."""
    return (rivus_env or "").strip().lower() in _NETWORK_ISOLATION_REQUIRED_ENVS


def _read_child_result(run: BoundedChildRun, payload: _Payload) -> object:
    """Read the UNTRUSTED child's result in the credentialed parent: never unpickle.

    A genuine untrusted-input boundary: numpy/zipfile parsing of child-controlled
    bytes can raise more than ValueError (TypeError, NotImplementedError,
    RuntimeError, EOFError, ...), so this one call maps them all to
    BoundedUserMLExecError. The wrapper covers only the open and the reader call.
    """
    try:
        with run.open_result() as fh:
            return read_label_results(fh, payload["instruments"])
    except (
        ValueError,
        TypeError,
        NotImplementedError,
        RuntimeError,
        EOFError,
        OSError,
        MemoryError,
        zipfile.BadZipFile,
    ) as exc:
        raise BoundedUserMLExecError(
            f"bounded user {payload['mode']} code wrote an invalid result: "
            f"{stored_class_name(exc)}: {str(exc)[:BOUNDED_CHILD_DETAIL_MAX_CHARS]}"
        ) from exc


def _interpret_run(
    run: BoundedChildRun, payload: _Payload, *, cpu_time_limit_s: int, network_isolated: bool
) -> object:
    """Map a finished child to its typed result, or to the failure it died of."""
    # Forward the bounded, escaped child output so the worker's log tail still sees it.
    _forward_child_output(run.stdout_text, sys.stdout)
    _forward_child_output(run.stderr_text, sys.stderr)

    returncode = run.returncode
    if returncode != 0:
        tail = (run.stderr_text or run.stdout_text).strip().splitlines()
        detail = tail[-1][:BOUNDED_CHILD_DETAIL_MAX_CHARS] if tail else "no diagnostic output"
        # A CPU-time rlimit kill delivers SIGXCPU (signal 24); subprocess
        # reports it as returncode -24. Surface that explicitly.
        if returncode == -24:
            raise BoundedUserMLExecError(
                f"bounded user {payload['mode']} code was killed by the CPU-time rlimit "
                f"({cpu_time_limit_s}s of CPU) — user code is compute-bound"
            )
        # ``unshare`` exits non-zero before the child runs if it cannot create the namespace.
        if network_isolated and returncode == 1 and "unshare" in run.stderr_text.lower():
            raise BoundedUserMLExecError(
                f"bounded user {payload['mode']} code could not create a "
                "network-isolation namespace via 'unshare --net' (the container "
                f"likely lacks CAP_SYS_ADMIN or user-namespace support): {detail}"
            )
        # Any other signal death is NOT user code misbehaving inside the
        # bounds — it is an external kill (memory pressure, a stray
        # process-group signal, host-level cleanup). Name the signal so an
        # intermittent failure is attributable from the test/worker log
        # alone instead of reading as a bare negative exit code.
        if returncode < 0:
            signum = -returncode
            # Real-time signals (SIGRTMIN+n on Linux) have no Signals
            # member; label those by number alone rather than crashing the
            # diagnostic path on a ValueError.
            sig_label = (
                f"{signum} ({signal.Signals(signum).name})"
                if signum in signal.Signals
                else str(signum)
            )
            raise BoundedUserMLExecError(
                f"bounded user {payload['mode']} code was killed by signal "
                f"{sig_label} — external kill, not a resource-bound "
                f"violation: {detail}"
            )
        raise BoundedUserMLExecError(
            f"bounded user {payload['mode']} code exited with code {returncode}: {detail}"
        )

    if not run.result_present:
        raise BoundedUserMLExecError(
            f"bounded user {payload['mode']} code produced no result file "
            "(child exited 0 but wrote nothing)"
        )
    return _read_child_result(run, payload)


def _run_bounded(
    payload: _Payload, *, cpu_time_limit_s: int, wall_clock_timeout_s: float
) -> object:
    """Run one bounded child over ``payload`` and return the validated typed result.

    Refuses unless the platform installed a sandbox and a runner, then asks the runner to
    spawn the resource-bounded/env-scrubbed child and reads the child's typed .npz result
    back. Raises :class:`BoundedUserMLExecError` on timeout, resource-kill, non-zero exit, or —
    in a deployed environment (``RIVUS_ENV`` ``prod``/``staging``) — when the
    outbound-network namespace cannot be created (fail closed).
    """
    # Refuse BEFORE any payload is written or child spawned unless the platform
    # installed a sandbox and its verify() confirms the posture (None or raise).
    sandbox = _user_code_sandbox
    if sandbox is None:
        raise BoundedUserMLExecError(
            f"refusing to run user-submitted ML {payload['mode']} code: no user-code "
            "sandbox is installed (the platform worker must call "
            "set_user_code_sandbox before training on user code)"
        )
    runner = _bounded_child_runner
    if runner is None:
        raise BoundedUserMLExecError(
            f"refusing to run user-submitted ML {payload['mode']} code: no bounded child "
            "runner is installed (the process entry point must call "
            "set_bounded_child_runner via compose)"
        )
    verdict = sandbox.verify()
    if verdict is not None:
        raise BoundedUserMLExecError(
            f"refusing to run user-submitted ML {payload['mode']} code: the sandbox "
            f"verifier returned {verdict!r}; its contract is to return None or raise"
        )

    # Fail closed before launching any subprocess.
    network_isolated = runner.network_isolation_available()
    rivus_env = get_rivus_env()
    if not network_isolated and _requires_network_isolation(rivus_env):
        raise BoundedUserMLExecError(
            "refusing to run user-submitted ML "
            f"{payload['mode']} code without outbound-network isolation in a "
            f"deployed environment (RIVUS_ENV={rivus_env!r}): 'unshare' is "
            "unavailable, so a network namespace cannot be created. Ensure the "
            "worker image ships 'unshare' with CAP_SYS_ADMIN / user-namespace "
            "support before running untrusted feature/label code."
        )

    logger.info(
        "bounded_user_ml_start",
        extra={
            "mode": payload["mode"],
            "cpu_limit_s": cpu_time_limit_s,
            "wall_clock_timeout_s": wall_clock_timeout_s,
            "network_isolated": network_isolated,
        },
    )
    request = BoundedChildRequest(
        payload=payload,
        wrap_command=sandbox.wrap_command,
        cpu_time_limit_s=cpu_time_limit_s,
        wall_clock_timeout_s=wall_clock_timeout_s,
    )
    return runner.run(
        request,
        lambda run: _interpret_run(
            run, payload, cpu_time_limit_s=cpu_time_limit_s, network_isolated=network_isolated
        ),
    )


@dataclass(frozen=True)
class LabelPrices:
    close_prices: "dict[str, pd.Series]"
    volumes: "dict[str, pd.Series]"


@dataclass(frozen=True)
class BoundedLimits:
    cpu_time_limit_s: "int | None" = None
    wall_clock_timeout_s: "float | None" = None


def run_user_label_calculator_bounded(
    *,
    source: tuple[str, str],
    prices: LabelPrices,
    instruments: Sequence[str],
    spec: "TargetSpec",
    limits: BoundedLimits,
) -> "dict[str, TargetResult]":
    """Compute user TargetCalculator label targets inside a bounded subprocess."""
    payload = {
        "mode": BoundedUserMLMode.LABEL,
        "sources": [source],
        "close_prices": prices.close_prices,
        "volumes": prices.volumes,
        "instruments": list(instruments),
        "spec": spec,
    }
    result = _run_bounded(
        payload,
        cpu_time_limit_s=(
            _RLIMIT_CPU_SECONDS if limits.cpu_time_limit_s is None else limits.cpu_time_limit_s
        ),
        wall_clock_timeout_s=(
            _WALL_CLOCK_TIMEOUT_S
            if limits.wall_clock_timeout_s is None
            else limits.wall_clock_timeout_s
        ),
    )
    return cast("dict[str, TargetResult]", result)

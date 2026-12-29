"""The subprocess side of resource-bounded user-submitted ml_label code.

:mod:`rivus.core.research.ml.bounded_user_ml_exec` owns the contract and refusal
policy; this module owns every effect, and the process entry point installs
:data:`BOUNDED_CHILD_RUNNER` into that seam.

* ``resource.setrlimit`` is applied by the child as the first statements of its
  ``-c`` harness, before importing anything of ours or user code; never via
  ``preexec_fn`` (see :func:`_rlimit_prelude`);
* the child inherits only an ALLOWLIST of env vars, never a credential;
* a wall-clock timeout kills the whole process group.
"""

from __future__ import annotations

import logging
import os
import pickle
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from typing import IO, TYPE_CHECKING, Any, Callable, cast

from rivus.core.research.ml.bounded_user_ml_exec import (
    BoundedChildRequest,
    BoundedChildRun,
    BoundedChildRunner,
    BoundedUserMLExecError,
    BoundedUserMLMode,
)
from rivus.core.research.ml.bounded_user_ml_result import (
    MAX_RESULT_FILE_BYTES,
    write_label_results,
)
from rivus.core.research.ml.user_code_sandbox import namespace_child_returncode

if TYPE_CHECKING:
    from rivus.core.research.ml.target.calculator import TargetCalculator
    from rivus.core.research.ml.target.result import TargetResult

logger = logging.getLogger(__name__)

_Payload = dict[str, Any]

# Open-file-descriptor ceiling — bounds fd exhaustion from the child.
_RLIMIT_OPEN_FILES: int = 4096

# Largest file the child may write (SIGXFSZ beyond it): the typed result is the
# only legitimate output, so its own parse ceiling bounds every file the child
# creates, its stdout/stderr logs included.
_RLIMIT_FILE_SIZE_BYTES: int = MAX_RESULT_FILE_BYTES

# Address-space ceiling, Linux only (macOS kills the interpreter during numpy
# import under RLIMIT_AS). A runaway-virtual-memory backstop, not the memory
# bound: the container cgroup cap binds first.
_RLIMIT_ADDRESS_SPACE_BYTES: int = 32 * 1024**3

# Child stdout/stderr go to unlinked scratch files; only this many trailing
# bytes of each reach the parent log, escaped and prefixed so user code cannot
# forge worker log lines or inject terminal control sequences.
_CHILD_OUTPUT_TAIL_BYTES: int = 64 * 1024


# Infra env the child legitimately needs to import rivus, resolve the
# data root, and locate the interpreter. This is an ALLOWLIST: anything not
# listed here (every credential-shaped secret) is absent from the child's
# environment, so user code cannot read it from os.environ. The child
# re-materializes nothing from the object store (source is passed on the payload)
# so it needs no AWS/Postgres credentials at all.
_ENV_PASSTHROUGH: tuple[str, ...] = (
    "PATH",
    "PYTHONPATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "VIRTUAL_ENV",
    "RIVUS_DATA_ROOT",
)

# Child harness body: reads a single pickle payload path from argv, dispatches on the payload's
# ``mode`` and writes the typed .npz result to the output path. Kept as a tiny ``-c`` payload so
# the parent controls exactly what the child does; the heavy lifting stays in this importable
# module (:func:`run_child_main`). The child exits non-zero on any error so the parent surfaces a
# clean failure. Prefixed with :func:`_rlimit_prelude` at call time (rlimits must land BEFORE
# this body's ``import`` even starts).
_CHILD_HARNESS_BODY = (
    "import sys; "
    "from rivus.adapters.local.process.bounded_user_ml_subprocess import run_child_main; "
    "run_child_main(sys.argv[1], sys.argv[2])"
)


def _rlimit_prelude(cpu_time_limit_s: int) -> str:
    """Return the child-harness source that applies OS resource limits.

    It must run as the FIRST statements of the child interpreter (before importing rivus.core),
    never as ``subprocess(preexec_fn=...)``: that runs Python between ``fork`` and ``exec`` in a
    copy of a multi-threaded parent, where fork hooks (ddtrace restarts its tokio runtime) make
    the child intermittently panic and exit -5.

    Caps CPU seconds (``cpu_time_limit_s``, so a large panel can raise it) and open file
    descriptors. The hard CPU limit sits one second above the soft one: Linux delivers SIGKILL the
    moment a process reaches an equal hard limit, never the SIGXCPU the caller classifies. A
    failed ``setrlimit`` raises uncaught, so the child exits non-zero and the user command
    never runs unbounded (fail closed).
    """
    return (
        "import os as _rlimit_os\n"
        'if _rlimit_os.name == "posix":\n'
        "    import resource as _rlimit_resource\n"
        "    _rlimit_resource.setrlimit(\n"
        f"        _rlimit_resource.RLIMIT_CPU, ({cpu_time_limit_s}, {cpu_time_limit_s + 1})\n"
        "    )\n"
        "    _rlimit_resource.setrlimit(\n"
        f"        _rlimit_resource.RLIMIT_NOFILE, ({_RLIMIT_OPEN_FILES}, {_RLIMIT_OPEN_FILES})\n"
        "    )\n"
        "    _rlimit_resource.setrlimit(\n"
        f"        _rlimit_resource.RLIMIT_FSIZE, ({_RLIMIT_FILE_SIZE_BYTES}, "
        f"{_RLIMIT_FILE_SIZE_BYTES})\n"
        "    )\n"
        + (
            "    _rlimit_resource.setrlimit(\n"
            f"        _rlimit_resource.RLIMIT_AS, ({_RLIMIT_ADDRESS_SPACE_BYTES}, "
            f"{_RLIMIT_ADDRESS_SPACE_BYTES})\n"
            "    )\n"
            if sys.platform.startswith("linux")
            else ""
        )
    )


def _child_output_tail(fh: IO[bytes]) -> str:
    """Return the last ``_CHILD_OUTPUT_TAIL_BYTES`` of ``fh`` with control characters escaped."""
    size = fh.seek(0, os.SEEK_END)
    fh.seek(max(0, size - _CHILD_OUTPUT_TAIL_BYTES))
    text = fh.read().decode("utf-8", errors="replace")
    return "".join(
        ch if ch in "\n\t" or ch.isprintable() else ch.encode("unicode_escape").decode("ascii")
        for ch in text
    )


def _child_env() -> dict[str, str]:
    """Return the scrubbed environment for the bounded child (allowlist only)."""
    env = {key: os.environ[key] for key in _ENV_PASSTHROUGH if key in os.environ}
    # PYTHONUNBUFFERED keeps the child's stdout/stderr flowing to the captured
    # log in real time; it carries no secret.
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _network_isolated() -> bool:
    """Return True when ``unshare`` is available to isolate the network namespace."""
    return shutil.which("unshare") is not None


def _command(request: BoundedChildRequest, payload_path: str, output_path: str) -> list[str]:
    """Build the child argv, wrapped in the platform's isolation prefix.

    The interpreter is ``RIVUS_PYTHON_BIN`` when set, else ``sys.executable`` (this is
    only reached from a running ``MLTrainer``).
    """
    python_bin = (os.environ.get("RIVUS_PYTHON_BIN") or "").strip() or sys.executable
    harness = _rlimit_prelude(request.cpu_time_limit_s) + _CHILD_HARNESS_BODY
    return request.wrap_command([python_bin, "-c", harness, payload_path, output_path])


def _run_in_own_process_group(
    cmd: list[str], out_fh: IO[bytes], err_fh: IO[bytes], timeout_s: float
) -> int:
    """Run ``cmd`` as its own session leader; SIGKILL the whole group on exit or timeout.

    A plain ``subprocess.run`` timeout kills only the direct child, so a grandchild
    the user code forked outlives the run holding the worker's resources. Every
    process that stays in the child's process group dies with it. A grandchild
    that calls ``setsid`` leaves the group; the sandbox prefix's PID namespace
    (``unshare --pid --fork --kill-child``, Linux-only) reaps those.
    """
    with subprocess.Popen(
        cmd, stdout=out_fh, stderr=err_fh, env=_child_env(), start_new_session=True
    ) as proc:
        try:
            returncode = proc.wait(timeout=timeout_s)
        finally:
            _kill_process_group(proc.pid)
    return namespace_child_returncode(cmd, returncode)


def _kill_process_group(pgid: int) -> None:
    """SIGKILL every member of ``pgid``; an already-empty group is not an error."""
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return


def _open_untrusted_result(path: str) -> IO[bytes]:
    """Open the UNTRUSTED child's result once: no symlink follow, a FIFO cannot hang the open.

    The returned stream serves the type/size check and every later read, so the file cannot be
    swapped between check and use. Raises ValueError for a non-regular or oversized file.
    """
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    fh = os.fdopen(fd, "rb")
    try:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("result path is not a regular file")
        if st.st_size > MAX_RESULT_FILE_BYTES:
            raise ValueError(f"result file is {st.st_size} bytes, exceeds {MAX_RESULT_FILE_BYTES}")
    except ValueError:
        fh.close()
        raise
    return fh


def run_bounded_child(
    request: BoundedChildRequest, interpret: Callable[[BoundedChildRun], object]
) -> object:
    """Spawn one bounded child over ``request`` and return ``interpret`` of its finished run.

    ``interpret`` runs before the scratch directory is removed.
    """
    scratch_dir = tempfile.mkdtemp(prefix="rivus-ml-usercode-")
    payload_path = os.path.join(scratch_dir, "payload.pkl")
    output_path = os.path.join(scratch_dir, "result.npz")
    try:
        with open(payload_path, "wb") as fh:
            pickle.dump(request.payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

        cmd = _command(request, payload_path, output_path)
        # try/except wraps only the real subprocess boundary (non-deterministic
        # I/O), per the code-quality charter.
        try:
            with (
                tempfile.TemporaryFile(dir=scratch_dir) as out_fh,
                tempfile.TemporaryFile(dir=scratch_dir) as err_fh,
            ):
                returncode = _run_in_own_process_group(
                    cmd, out_fh, err_fh, request.wall_clock_timeout_s
                )
                stdout_text = _child_output_tail(out_fh)
                stderr_text = _child_output_tail(err_fh)
        except subprocess.TimeoutExpired as exc:
            raise BoundedUserMLExecError(
                f"bounded user {request.payload['mode']} code exceeded the "
                f"{request.wall_clock_timeout_s:.0f}s wall-clock limit and was killed "
                "(possible infinite loop or hang in user code)"
            ) from exc
        return interpret(
            BoundedChildRun(
                returncode=returncode,
                stdout_text=stdout_text,
                stderr_text=stderr_text,
                result_present=os.path.exists(output_path),
                open_result=lambda: _open_untrusted_result(output_path),
            )
        )
    finally:
        # rmtree never follows a symlink the child planted; a cleanup failure is
        # logged, not swallowed, and never masks the run's own outcome.
        try:
            shutil.rmtree(scratch_dir)
        except OSError:
            logger.warning(
                "bounded_user_ml_scratch_cleanup_failed",
                extra={"scratch_dir": scratch_dir},
                exc_info=True,
            )


BOUNDED_CHILD_RUNNER = BoundedChildRunner(
    network_isolation_available=_network_isolated, run=run_bounded_child
)


def _instantiate_user_class(source_code: str, class_name: str) -> object:
    """Exec ``source_code`` into a fresh namespace and instantiate ``class_name``.

    Only in the bounded child, over hash-verified source, so the broad exec is contained.
    """
    namespace: dict[str, object] = {}
    exec(compile(source_code, f"<user_ml:{class_name}>", "exec"), namespace)
    cls = namespace.get(class_name)
    if cls is None:
        raise BoundedUserMLExecError(
            f"class {class_name!r} is not defined by the materialized user source"
        )
    if not callable(cls):
        raise BoundedUserMLExecError(
            f"{class_name!r} is defined but is not a class/callable in the user source"
        )
    return cls()


def _child_compute_labels(payload: _Payload) -> "dict[str, TargetResult]":
    """Call the user label calculator's ``calculate`` inside the child."""
    source_code, class_name = payload["sources"][0]
    # cast relies on the parent + submission-time validators having confirmed the
    # TargetCalculator protocol (calculate) before the source reached this child.
    calculator = cast("TargetCalculator", _instantiate_user_class(source_code, class_name))
    return calculator.calculate(
        payload["close_prices"],
        payload["volumes"],
        payload["instruments"],
        payload["spec"],
    )


def run_child_main(payload_path: str, output_path: str) -> None:  # pragma: no cover - child process
    """Entry point executed inside the bounded subprocess."""
    with open(payload_path, "rb") as fh:
        payload = pickle.load(fh)

    # "feature" mode is gone with the engineered-family path; label is the only remaining
    # bounded user-ml mode, and an unknown mode raises ValueError here.
    BoundedUserMLMode(payload["mode"])
    result: object = _child_compute_labels(payload)

    with open(output_path, "wb") as out:
        write_label_results(result, out)

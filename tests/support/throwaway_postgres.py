"""Lifecycle guard for throwaway Postgres clusters started by test fixtures.

A cluster holds a SysV shared-memory segment (macOS allows 32 in total), so one leaked by a
killed pytest run starves every later ``initdb``. A fixture creates its cluster directory with
:func:`make_cluster_root`, which records the owning pytest pid in a marker file, and registers
the cluster with :func:`guard_cluster`, which stops it and removes the directory at exit and on
SIGTERM. :func:`reap_stale_clusters` runs at session start and stops only the postmasters whose
``-D`` directory sits under a fixture prefix in the temp dir and whose recorded owner is dead.
"""

from __future__ import annotations

import atexit
import contextlib
import fcntl
import itertools
import os
import shutil
import signal
import socket
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import IO

CAMPAIGN_PREFIX = "rivus_campaigns_pg_"
BACKTEST_PREFIX = "rivus_pgb_"
FIXTURE_PREFIXES = (CAMPAIGN_PREFIX, BACKTEST_PREFIX)
OWNER_MARKER = "rivus_owner_pid"
STOP_TIMEOUT_SECONDS = 30
REAP_WAIT_SECONDS = 10.0
_POLL_SECONDS = 0.1
SHM_EXHAUSTED_MESSAGE = "could not create shared memory segment"
SHM_RETRY_ATTEMPTS = 8
SHM_RETRY_SECONDS = 3.0
_OUTPUT_TAIL_CHARS = 2000
SHARED_DIR_NAME = "rivus_shared_pg"
SHARED_MAX_CONNECTIONS = 300
_HOMEBREW_BINS = (Path("/opt/homebrew/bin"), Path("/opt/homebrew/opt/postgresql@16/bin"))


def make_cluster_root(prefix: str) -> Path:
    """Create ``<tmp>/<prefix>XXXX`` holding this process's pid as the owner marker."""
    root = Path(tempfile.mkdtemp(prefix=prefix))
    (root / OWNER_MARKER).write_text(str(os.getpid()))
    return root


def run_postgres_tool(command: Sequence[str], log: Path | None = None) -> None:
    """Run initdb/pg_ctl/createdb; a failure raises with the tool's own output.

    macOS allows 32 SysV shared-memory IDs for the whole host and every postmaster takes one, so
    a start fails with ``could not create shared memory segment`` while other clusters hold the
    IDs. Only that message is retried (``SHM_RETRY_ATTEMPTS`` tries, ``SHM_RETRY_SECONDS``
    apart); ``log`` is the postmaster log ``pg_ctl start`` writes the message to.
    """
    for attempt in range(1, SHM_RETRY_ATTEMPTS + 1):
        done = subprocess.run(command, check=False, capture_output=True, text=True)
        if done.returncode == 0:
            return
        logged = log.read_text() if log is not None and log.exists() else ""
        output = done.stdout + done.stderr + logged
        if SHM_EXHAUSTED_MESSAGE not in output or attempt == SHM_RETRY_ATTEMPTS:
            raise RuntimeError(
                f"{Path(command[0]).name} exited {done.returncode}: {output[-_OUTPUT_TAIL_CHARS:]}"
            )
        time.sleep(SHM_RETRY_SECONDS)


def stop_cluster(pg_ctl: str, data: Path, root: Path) -> None:
    """Immediate-stop the cluster (bounded wait) and remove its root directory."""
    if (data / "postmaster.pid").exists():
        subprocess.run(
            [pg_ctl, "-D", str(data), "-m", "immediate", "-t", str(STOP_TIMEOUT_SECONDS), "stop"],
            check=False,
            capture_output=True,
        )
    shutil.rmtree(root, ignore_errors=True)


def guard_cluster(pg_ctl: str, data: Path, root: Path) -> Callable[[], None]:
    """Stop the cluster at interpreter exit and on SIGTERM; returns the idempotent stopper."""
    done = False

    def stop() -> None:
        nonlocal done
        if not done:
            done = True
            stop_cluster(pg_ctl, data, root)

    atexit.register(stop)
    if (
        threading.current_thread() is threading.main_thread()
        and signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
    ):
        signal.signal(signal.SIGTERM, lambda _signum, _frame: raise_exit())
    return stop


def raise_exit() -> None:
    """Turn SIGTERM into a normal interpreter exit so ``atexit`` stoppers run."""
    raise SystemExit(128 + signal.SIGTERM)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _owned_root(command: str, tmp_root: Path, prefixes: Sequence[str]) -> Path | None:
    """The fixture root a ``postgres -D <dir>`` command line belongs to, else None."""
    parts = command.split()
    if not parts or os.path.basename(parts[0]) != "postgres" or "-D" not in parts[:-1]:
        return None
    data = Path(os.path.realpath(parts[parts.index("-D") + 1]))
    try:
        relative = data.relative_to(os.path.realpath(tmp_root))
    except ValueError:
        return None
    if not relative.parts or not relative.parts[0].startswith(tuple(prefixes)):
        return None
    return Path(os.path.realpath(tmp_root)) / relative.parts[0]


def _ps_commands() -> list[tuple[int, str]]:
    out = subprocess.run(
        ["ps", "-axo", "pid=,command="], check=True, capture_output=True, text=True
    ).stdout
    return [
        (int(line.split(None, 1)[0]), line.split(None, 1)[1])
        for line in out.splitlines()
        if len(line.split(None, 1)) == 2
    ]


def reap_stale_clusters(
    tmp_root: Path | None = None,
    prefixes: Sequence[str] = FIXTURE_PREFIXES,
    list_processes: Callable[[], list[tuple[int, str]]] = _ps_commands,
    pid_alive: Callable[[int], bool] = _pid_alive,
    kill: Callable[[int, int], None] = os.kill,
) -> list[Path]:
    """Stop and delete fixture clusters whose recorded owner pid is dead; returns their roots.

    A root without a readable marker, or with a live owner, is left alone, as is every
    postgres whose ``-D`` is not under ``<tmp>/<fixture prefix>*``.
    """
    root_dir = Path(tempfile.gettempdir()) if tmp_root is None else tmp_root
    reaped: list[Path] = []
    postmasters: list[tuple[int, Path]] = []
    for pid, command in list_processes():
        root = _owned_root(command, root_dir, prefixes)
        if root is not None:
            postmasters.append((pid, root))
    candidates = {root for _, root in postmasters}
    candidates.update(
        path
        for path in root_dir.iterdir()
        if path.name.startswith(tuple(prefixes)) and path.is_dir()
    )
    for root in sorted(candidates):
        marker = root / OWNER_MARKER
        if not marker.is_file() or not marker.read_text().strip().isdigit():
            continue
        if pid_alive(int(marker.read_text())):
            continue
        pids = [pid for pid, owned in postmasters if owned == root]
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                kill(pid, signal.SIGQUIT)
        deadline = time.monotonic() + REAP_WAIT_SECONDS
        for pid in pids:
            while pid_alive(pid) and time.monotonic() < deadline:
                time.sleep(_POLL_SECONDS)
            if pid_alive(pid):
                with contextlib.suppress(ProcessLookupError):
                    kill(pid, signal.SIGKILL)
        shutil.rmtree(root, ignore_errors=True)
        reaped.append(root)
    return reaped


def find_postgres_tool(name: str) -> str | None:
    """``name`` on PATH, else in a Homebrew PostgreSQL bin directory, else None."""
    return shutil.which(name) or next(
        (str(path / name) for path in _HOMEBREW_BINS if (path / name).exists()), None
    )


@contextlib.contextmanager
def _flock(path: Path, mode: int) -> Iterator[None]:
    with path.open("a") as handle:
        fcntl.flock(handle, mode)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _free_port() -> int:
    with contextlib.closing(socket.socket()) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class SharedPostgres:
    """One throwaway postmaster per host, one database per user.

    macOS gives the whole host 32 SysV shared-memory IDs and every postmaster takes one, so a
    cluster per xdist worker starves whenever dev clusters hold the IDs. Every pytest process
    on the host instead shares the cluster in ``<tmp>/rivus_shared_pg``: the first user starts
    it, each user holds a shared flock on ``users.lock`` for the life of its process, and the
    last user to drop its database stops it. ``admin.lock`` serialises start, create and stop.
    A cluster left by crashed users is reused as is and stopped by the next last user.
    """

    def __init__(self, base: Path | None = None) -> None:
        default = Path(tempfile.gettempdir()) / f"{SHARED_DIR_NAME}_{os.getuid()}"
        self._base = default if base is None else base
        self._holder: IO[str] | None = None
        self._databases: set[str] = set()
        self._names = itertools.count()

    @staticmethod
    def _tool(name: str) -> str:
        found = find_postgres_tool(name)
        if found is None:
            raise RuntimeError(f"{name!r} not found: install PostgreSQL to run database tests")
        return found

    def _ensure_running(self) -> int:
        data, port_file = self._base / "data", self._base / "port"
        pg_ctl = self._tool("pg_ctl")
        running = subprocess.run(
            [pg_ctl, "-D", str(data), "status"], check=False, capture_output=True
        )
        if running.returncode == 0:
            return int(port_file.read_text())
        shutil.rmtree(data, ignore_errors=True)
        run_postgres_tool(
            [
                self._tool("initdb"),
                "-D",
                str(data),
                "-U",
                "postgres",
                "-A",
                "trust",
                "--no-sync",
                "-E",
                "UTF8",
            ]
            + ["--locale=C"]
        )
        port = _free_port()
        log = self._base / "postgres.log"
        run_postgres_tool(
            [pg_ctl, "-D", str(data), "-w", "-l", str(log), "start"]
            + ["-o", f"-p {port} -h 127.0.0.1 -c max_connections={SHARED_MAX_CONNECTIONS}"],
            log=log,
        )
        port_file.write_text(str(port))
        return port

    def _claim_base(self) -> None:
        """Create the per-user directory 0700; refuse a symlink or one another user owns."""
        self._base.mkdir(mode=0o700, exist_ok=True)
        info = os.lstat(self._base)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise RuntimeError(f"{self._base} is not a private directory of this user")

    def create_database(self) -> str:
        """A new empty database on the shared cluster; returns its DSN. Dropped at exit."""
        self._claim_base()
        with _flock(self._base / "admin.lock", fcntl.LOCK_EX):
            port = self._ensure_running()
            if self._holder is None:
                self._holder = (self._base / "users.lock").open("a")
                fcntl.flock(self._holder, fcntl.LOCK_SH)
            name = f"rivus_test_{os.getpid()}_{next(self._names)}"
            run_postgres_tool(
                [self._tool("createdb"), "-h", "127.0.0.1", "-p", str(port), "-U", "postgres", name]
            )
            self._databases.add(name)
        if len(self._databases) == 1:
            atexit.register(self.drop_all)
        return f"postgresql://postgres@127.0.0.1:{port}/{name}"

    def drop_database(self, dsn: str) -> None:
        """Drop one database ``create_database`` returned, ahead of exit."""
        name = dsn.rsplit("/", 1)[1]
        with _flock(self._base / "admin.lock", fcntl.LOCK_EX):
            port = int((self._base / "port").read_text())
            self._dropdb(port, name)
            self._databases.discard(name)

    def _dropdb(self, port: int, name: str) -> None:
        subprocess.run(
            [self._tool("dropdb"), "-h", "127.0.0.1", "-p", str(port), "-U", "postgres"]
            + ["--if-exists", "--force", name],
            check=False,
            capture_output=True,
        )

    def drop_all(self) -> None:
        """Drop this process's databases, release its hold, stop the cluster if it was the last."""
        if self._holder is None:
            return
        with _flock(self._base / "admin.lock", fcntl.LOCK_EX):
            port = int((self._base / "port").read_text())
            for name in sorted(self._databases):
                self._dropdb(port, name)
            self._databases.clear()
            self._holder.close()
            self._holder = None
            with (self._base / "users.lock").open("a") as probe:
                try:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return
                subprocess.run(
                    [self._tool("pg_ctl"), "-D", str(self._base / "data"), "-m", "fast", "stop"],
                    check=False,
                    capture_output=True,
                )
                shutil.rmtree(self._base / "data", ignore_errors=True)


SHARED_POSTGRES = SharedPostgres()

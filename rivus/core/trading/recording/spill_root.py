"""Where a run's spilled recording lives on disk."""

import os
from pathlib import Path

from rivus.core.market_data.paths import get_rivus_runtime_dir, sandbox_storage_local_root
from rivus.core.trading.recording.constant import RECORDING_SUBDIR, RUN_DIR_PREFIX


def resolve_spill_root() -> Path:
    """Return the directory that per-run spill directories are created under.

    A stable location, not ``tempfile.mkdtemp``: an OOM SIGKILL runs no ``finally``,
    so a later run sweeps it (``sweep_dead_run_dirs`` in ``local_recording_io``).

    Sandboxed backtest child: ``<scratch>/recording``, a sibling of ``artifacts/``, so
    the private spill is removed with the scratch and never published as a result.
    Elsewhere: ``<rivus-runtime>/recording``, not ``get_storage_backend()``, which
    raises without ``S3_BUCKET`` and takes one bytes payload per key.
    """
    sandbox_root = sandbox_storage_local_root()
    if sandbox_root is not None:
        return Path(sandbox_root) / RECORDING_SUBDIR
    return get_rivus_runtime_dir() / RECORDING_SUBDIR


def owning_pid(dir_name: str) -> int | None:
    """Parse the owning pid out of a ``run_<pid>_<random>`` directory name."""
    if not dir_name.startswith(RUN_DIR_PREFIX):
        return None
    parts = dir_name[len(RUN_DIR_PREFIX) :].split("_", 1)
    if len(parts) != 2 or not parts[0].isdigit():
        return None
    return int(parts[0])


def process_is_alive(pid: int) -> bool:
    """Signal-0 liveness probe: True when a process with ``pid`` exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # The pid exists but belongs to another user: alive, and not ours.
        return True
    return True

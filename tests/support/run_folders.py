"""Each test run's own data folder and user-workspace folder."""

from __future__ import annotations

import atexit
import os
import shutil
from pathlib import Path

from tests.support.throwaway_postgres import make_cluster_root, reap_stale_clusters

RUN_PREFIX = "rivus_test_run_"
# Set by the process that chose the folders, so its xdist workers and child runs keep them.
RUN_CHOSEN = "RIVUS_TEST_RUN_FOLDER"
# (what the product reads, how to ask for a fixed folder, its name inside the run's folder)
FOLDERS = (
    ("RIVUS_DATA_ROOT", "RIVUS_TEST_DATA_ROOT", "data"),
    ("RIVUS_USER_WORKSPACE_ROOT", "RIVUS_TEST_USER_WORKSPACE_ROOT", "workspaces"),
)


def run_folder_env() -> dict[str, str]:
    """The variables that point the product at folders only this run uses.

    An exported product root may hold the developer's real data, so it is replaced, never read.
    A ``RIVUS_TEST_*`` folder is used as given; it must be empty and is never deleted.
    """
    if RUN_CHOSEN in os.environ:
        return {}
    fixed = {name: Path(os.environ[name]).resolve() for _, name, _ in FOLDERS if name in os.environ}
    for name, path in fixed.items():
        if path.exists() and any(path.iterdir()):
            raise RuntimeError(f"{name}={path} is not empty: tests need an empty or new folder")
    reap_stale_clusters(prefixes=(RUN_PREFIX,))
    run = make_cluster_root(RUN_PREFIX)
    owner = os.getpid()
    # The pid check keeps a forked child from removing the folder of the run that is still going.
    atexit.register(lambda: os.getpid() == owner and shutil.rmtree(run, ignore_errors=True))
    env = {RUN_CHOSEN: str(run)}
    for product_name, fixed_name, child in FOLDERS:
        folder = fixed.get(fixed_name, run / child)
        folder.mkdir(parents=True, exist_ok=True)
        env[product_name] = str(folder)
    # Empty means unset: bars then live under RIVUS_DATA_ROOT, this run's or a test's own.
    if "RIVUS_BAR_CACHE_ROOT" in os.environ:
        env["RIVUS_BAR_CACHE_ROOT"] = ""
    return env

"""The source files whose edit can change a simulation or signal result.

The engine hash and the evaluator hash digest the same files: every ``.py``, ``.so`` and ``.pyd``
under these packages, so a module that moves inside them stays covered without a list of files.
The request surfaces (``rivus.entry.api``, ``mcp``, ``cli``), the chat and agent packages and
the live-trading workers are left out: no module the executor or the evaluator imports is there.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

_PRODUCT_PACKAGES: tuple[str, ...] = (
    "rivus.application.accounts",
    "rivus.application.backtesting",
    "rivus.application.billing",
    "rivus.application.compute",
    "rivus.application.infra",
    "rivus.application.market_data",
    "rivus.application.notifications",
    "rivus.application.research",
    "rivus.application.strategies",
    "rivus.application.trading",
    "rivus.application.workspace",
    "rivus.entry.compose",
    "rivus.entry.jobs",
    "rivus.entry.wiring",
    "rivus.entry.workers.batch",
    "rivus.entry.workers.compute",
)
# A tree without ``rivus/application`` has no product code to hash.
SIMULATION_SOURCE_PACKAGES: tuple[str, ...] = (
    "rivus.core",
    "rivus.adapters",
    "rivus_sdk",
    *(_PRODUCT_PACKAGES if (Path(__file__).parents[2] / "application").is_dir() else ()),
)
SIMULATION_SOURCE_SUFFIXES: tuple[str, ...] = (".py", ".so", ".pyd")


def simulation_source_repo_root() -> Path:
    """The directory that holds the running ``rivus`` package tree."""
    return Path(__file__).parents[3]


def simulation_source_files(glob: Callable[[Path, str], Iterable[Path]]) -> list[Path]:
    """The source files of every simulation package and of their parent packages, found with
    ``glob`` and without importing them. Raises when a package has none: a layout that lacks one
    would otherwise give two different builds the same hash."""
    repo_root = simulation_source_repo_root()

    def sources(directory: Path, pattern: str) -> list[Path]:
        return [p for p in glob(directory, pattern) if p.suffix in SIMULATION_SOURCE_SUFFIXES]

    files: set[Path] = set()
    for package in SIMULATION_SOURCE_PACKAGES:
        parts = package.split(".")
        path = repo_root.joinpath(*parts)
        # A package's tree, or the one file of a module.
        found = sources(path, "**/*") + sources(path.parent, f"{path.name}.*")
        if not found:
            raise ValueError(f"simulation source {package!r} has no source file under {repo_root}")
        files.update(found)
        for depth in range(1, len(parts)):
            files.update(sources(repo_root.joinpath(*parts[:depth]), "__init__.*"))
    return sorted(files)

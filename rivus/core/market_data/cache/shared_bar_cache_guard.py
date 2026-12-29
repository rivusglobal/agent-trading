"""Keep synthetic-data runs out of the shared local bar hot cache.

With ``RIVUS_SYNTHETIC_DATA=1`` (opt-in; spawned processes inherit it),
:func:`guard_bar_cache_root` refuses a cache root that is, contains or is inside
``~/data/bar``: synthetic shards there are read as real data by other stacks.
Explicit caller roots are not checked.
"""

from __future__ import annotations

from pathlib import Path

from rivus.core.infra.process.env_hook import read_process_env
from rivus.core.market_data.constant import (
    SHARED_BAR_CACHE_HOME_RELATIVE,
    SYNTHETIC_DATA_ENV,
    SYNTHETIC_DATA_OFF_VALUES,
    SYNTHETIC_DATA_ON,
)


class SharedBarCacheRefusedError(RuntimeError):
    """A synthetic-data run resolved its bar cache to the shared hot cache."""


def synthetic_run_from_env() -> bool:
    """Whether ``RIVUS_SYNTHETIC_DATA`` flags this run synthetic; any other value is an error."""
    value = read_process_env(SYNTHETIC_DATA_ENV)
    if value is None:
        return False
    value = value.strip()
    if value == SYNTHETIC_DATA_ON:
        return True
    if value in SYNTHETIC_DATA_OFF_VALUES:
        return False
    raise ValueError(
        f"{SYNTHETIC_DATA_ENV}={value!r}: set {SYNTHETIC_DATA_ON!r} (synthetic run) or leave "
        f"it unset"
    )


def guard_bar_cache_root(root: Path) -> Path:
    """Return ``root`` unchanged, or raise if a synthetic run would share ``~/data/bar``.

    Paths are compared physically (``resolve`` follows symlinks and ``..``; a missing
    tail is resolved lexically) and nothing is created.
    """
    if not synthetic_run_from_env():
        return root
    shared = (Path.home() / SHARED_BAR_CACHE_HOME_RELATIVE).resolve()
    candidate = root.expanduser().resolve()
    if candidate == shared or shared in candidate.parents or candidate in shared.parents:
        raise SharedBarCacheRefusedError(
            f"{SYNTHETIC_DATA_ENV}={SYNTHETIC_DATA_ON} but the bar cache root {root} resolves to "
            f"{candidate}, which is, is inside, or contains the shared hot cache {shared}; "
            "point RIVUS_BAR_CACHE_ROOT at a private directory"
        )
    return root

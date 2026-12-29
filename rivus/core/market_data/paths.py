"""Central path resolver for Rivus file storage."""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING

from rivus.core.infra.process.env_hook import read_process_env
from rivus.core.infra.storage.backend_hook import require_storage_backend_factory
from rivus.core.market_data.constant import (
    ALPHA_SOURCE_ROOT_ENV,
    DATA_ROOT_ENV,
    MODEL_CACHE_ROOT_ENV,
    SIGNAL_CACHE_ROOT_ENV,
    STORAGE_LOCAL_ROOT_ENV,
)
from rivus.core.market_data.hooks.cloud_probe_hook import require_artifact_store_configured

if TYPE_CHECKING:
    from rivus.core.infra.storage.backtest_result_store import BacktestResultStore
    from rivus.core.infra.storage.base import StorageBackend


# Canonical filesystem-safe slug for a bar-cache instrument id (the "DataManager
# convention"). Any character outside ``[A-Za-z0-9_-]`` — including the ``.`` in
# A-share symbols like ``ashare_equity:600519.SH`` and the ``:`` prefix
# separator — is replaced with ``_``. This is the SINGLE source of truth shared
# by the bar-cache WRITER (``rivus.core.market_data.bars.provider``) and the
# READER (``rivus.application.market_data.historical_data_fetcher``): two copies diverge and
# a dot-bearing shard is then globbed under a name the reader never wrote. Never
# re-implement this normalization anywhere else; import this helper.
_UNSAFE_BAR_SLUG_CHARS = re.compile(r"[^A-Za-z0-9_\-]")


def _declared_root(env_name: str) -> str | None:
    """The root the process declares in ``env_name`` (stripped); None when unset or empty."""
    value = read_process_env(env_name)
    if value is None:
        return None
    return value.strip() or None


def bar_cache_slug(instrument_id: str) -> str:
    """Return the canonical filesystem-safe slug for a bar instrument id."""
    return _UNSAFE_BAR_SLUG_CHARS.sub("_", instrument_id)


def instrument_file_name(instrument_id: str) -> str:
    """File-name stem for a per-instrument artifact (':' -> '_'); refuses ids that could leave the
    directory.

    Dotted ids keep their name so stored artifacts are not orphaned; ``/``, ``\\`` or ``..`` is a
    path traversal and raises.
    """
    if (
        not instrument_id
        or instrument_id == "."
        or "/" in instrument_id
        or "\\" in instrument_id
        or ".." in instrument_id
    ):
        raise ValueError(f"instrument id cannot name a file: {instrument_id!r}")
    return instrument_id.replace(":", "_")


# Sandbox boundary adapter: when the untrusted strategy sandbox
# (``rivus.application.backtesting.bounded.strategy_backtest``) runs ``V3Runner(config).run()``
# inside a network-isolated child with zero AWS credentials, it CANNOT reach
# S3/Postgres. The trusted parent sets ``RIVUS_STORAGE_LOCAL_ROOT`` in ONLY that
# child's env; when it is set, ``get_storage_backend`` and
# ``get_backtest_result_store`` return filesystem-local, credential-free
# implementations that write artifacts + a result manifest under that root. The
# parent then uploads the artifacts and performs the real Postgres write itself.
# This is the sole way persistence works under net isolation — there is no
# silent fallback: a normal (non-sandbox) process never sets this var and keeps
# the S3/Postgres path unchanged.


def sandbox_storage_local_root() -> str | None:
    """The sandbox-local storage root, set only in the network-isolated child's env: storage
    is then credential-free local files and user strategy source is read from here.
    """
    return _declared_root(STORAGE_LOCAL_ROOT_ENV)


# Backwards-compatible private alias (still referenced internally in this module).
_sandbox_storage_local_root = sandbox_storage_local_root


# Sandbox model-cache root: distinct from
# ``RIVUS_STORAGE_LOCAL_ROOT`` on purpose. The trusted parent materializes an
# ML-backed job's required model artifact subtree into ``<scratch>/model_cache``
# BEFORE launching the network-isolated child, and sets this var in ONLY that
# child's env. When set, ``ModelStore`` (with no explicit ``backend=``) reads
# models from a filesystem-local backend rooted here instead of requiring
# ``S3_BUCKET`` (which the child's scrubbed env never has). It is kept separate
# from the ``RIVUS_STORAGE_LOCAL_ROOT`` artifacts subtree because
# ``persist_strategy_manifest`` re-uploads everything under ``<scratch>/artifacts``
# as result artifacts — model files must not live there or they would be
# spuriously re-uploaded.


def model_cache_local_root() -> str | None:
    """Return the sandbox-local model-cache root when set (child of the sandbox), else None.

    Set by the trusted parent in ONLY the network-isolated child's env.
    When present, ``ModelStore`` resolves a credential-free
    filesystem-local backend rooted here rather than reaching S3.
    """
    return _declared_root(MODEL_CACHE_ROOT_ENV)


# Sandbox signal-cache root: the exact sibling of ``RIVUS_MODEL_CACHE_ROOT``
# above, and separate from ``RIVUS_STORAGE_LOCAL_ROOT`` for the same reason —
# ``persist_strategy_manifest`` re-uploads everything under ``<scratch>/artifacts``
# as result artifacts, and a staged alpha signal parquet must not be written back
# over its own source key. The trusted parent copies the alpha signal parquets a
# strategy's ``CombinedAlphaFamily`` declares into ``<scratch>/signal_cache``
# BEFORE launching the network-isolated child, and sets this var in ONLY that
# child's env.


def signal_cache_local_root() -> str | None:
    """Return the sandbox-local signal-cache root when set, else None.

    Set by the trusted parent in ONLY the network-isolated child's env. When
    present, alpha signal artifacts are read from a credential-free
    filesystem-local backend rooted here rather than reaching S3.
    """
    return _declared_root(SIGNAL_CACHE_ROOT_ENV)


# Pool-alpha source root: the trusted parent writes each declared inline alpha's frozen
# source file plus a ``pins.json`` (alpha id -> file, class, code hash, lookback) under
# it BEFORE the engine child starts, and sets this var in the child's env. The hash-verified
# ``AlphaSourceLoader`` is the only reader.

# The trusted parent reads the pins of the strategy it built (warm-up) without writing
# ``os.environ``: a ContextVar, because the worker builds closures for several jobs
# concurrently and a process-global env var would hand one job another's pins.
_ALPHA_SOURCE_ROOT_OVERRIDE: ContextVar[str | None] = ContextVar(
    "alpha_source_root_override", default=None
)


@contextmanager
def alpha_source_root_override(root: Path) -> Iterator[None]:
    """Make :func:`alpha_source_local_root` answer ``root`` inside this block (parent only)."""
    token = _ALPHA_SOURCE_ROOT_OVERRIDE.set(str(root))
    try:
        yield
    finally:
        _ALPHA_SOURCE_ROOT_OVERRIDE.reset(token)


def alpha_source_local_root() -> str | None:
    """Return the staged pool-alpha source root (override, else the child's env), or None."""
    override = _ALPHA_SOURCE_ROOT_OVERRIDE.get()
    if override is not None:
        return override
    return _declared_root(ALPHA_SOURCE_ROOT_ENV)


def get_rivus_data_root() -> Path:
    """Shared filesystem root."""
    explicit = _declared_root(DATA_ROOT_ENV)
    if explicit:
        return Path(explicit).expanduser().resolve()
    return Path("/data").resolve()


def get_rivus_database_dir() -> Path:
    """Return the shared Rivus data root."""
    return get_rivus_data_root()


def get_rivus_runtime_dir() -> Path:
    """Return the local/EFS scratch namespace under the shared filesystem root."""
    return (get_rivus_data_root() / "rivus-runtime").resolve()


def engine_state_dir(engine_id: str) -> Path:
    """Durable WAL/snapshot directory for one engine process."""
    cleaned = engine_id.strip()
    if not cleaned:
        raise ValueError("engine_state_dir requires a non-empty engine_id")
    if cleaned in {".", ".."} or "/" in cleaned or "\\" in cleaned:
        raise ValueError(f"engine_id is not a filesystem-safe key: {engine_id!r}")
    return (get_rivus_database_dir() / "engines" / cleaned / "state").resolve()


def get_trading_bot_root() -> Path:
    """Deprecated alias — use :func:`get_rivus_database_dir`."""
    return get_rivus_database_dir()


def s3_bucket_configured() -> bool:
    """True iff :func:`get_storage_backend` would find an artifact store, without raising.

    Use this rather than checking ``S3_BUCKET``: it also covers ``RIVUS_S3_BUCKET`` and
    Azure Blob deployments with no bucket variable.
    """
    return require_artifact_store_configured()


def get_storage_backend() -> "StorageBackend":
    """This process's artifact store, from the factory the entry point installed."""
    return require_storage_backend_factory().artifact_backend()


def get_backtest_result_store(user_id: str) -> "BacktestResultStore":
    """The result-stats store of one owning user, from the installed factory."""
    return require_storage_backend_factory().backtest_result_store(user_id)


def get_alpha_pools_path() -> Path:
    """Legacy machine-wide alpha pool path (from before per-owner pools)."""
    return get_rivus_database_dir() / "alpha_pools.json"


def get_user_worldview_alpha_pools_path(user_id: str, worldview_id: str) -> Path:
    """Per-owner / per-worldview ``alpha_pools.json`` (G3).

    A tenant-supplied ``alpha_pool_path`` is never accepted.
    """
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty str")
    if not isinstance(worldview_id, str) or not worldview_id.strip():
        raise ValueError("worldview_id must be a non-empty str")
    for label, value in (("user_id", user_id), ("worldview_id", worldview_id)):
        if "/" in value or "\\" in value or value in {".", ".."} or ".." in value:
            raise ValueError(f"{label} must not contain path separators or '..'")
    return (
        get_rivus_database_dir()
        / "users"
        / user_id
        / f"worldview-{worldview_id}"
        / "alpha_pools.json"
    )


ALPHA_RESEARCH_SESSION_SEGMENT = "alpha-research"
LEGACY_ALPHA_MINING_SESSION_SEGMENT = "alpha-mining"
ALPHA_SESSION_SEGMENTS: tuple[str, ...] = (
    ALPHA_RESEARCH_SESSION_SEGMENT,
    LEGACY_ALPHA_MINING_SESSION_SEGMENT,
)


def alpha_session_job_id(parts: tuple[str, ...]) -> str | None:
    """Return the campaign id after ``alpha-research/`` or legacy ``alpha-mining/``."""
    for seg in ALPHA_SESSION_SEGMENTS:
        if seg in parts:
            idx = parts.index(seg)
            rest = parts[idx:]
            if len(rest) >= 2:
                return rest[1]
    return None


def resolve_alpha_session_dir(job_id: str, *, root: Path | None = None) -> Path:
    """Prefer ``alpha-research/<id>`` unless only the legacy directory exists."""
    base = get_rivus_database_dir() if root is None else root
    canonical = base / ALPHA_RESEARCH_SESSION_SEGMENT / job_id
    legacy = base / LEGACY_ALPHA_MINING_SESSION_SEGMENT / job_id
    if canonical.exists() or not legacy.exists():
        return canonical
    return legacy


def alpha_mining_session_dir(job_id: str) -> Path:
    """Canonical session directory for an alpha-research campaign."""
    return resolve_alpha_session_dir(job_id)

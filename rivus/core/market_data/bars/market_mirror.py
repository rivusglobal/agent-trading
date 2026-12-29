"""The read-only mirror of cold-store bar shards a sandbox task reads instead of copying.

A mirrored file is ``<mount>/<cold-store key>@<last modified>``: written once, never changed,
so a job's link keeps naming the bytes it was fingerprinted over while newer versions land
beside it. The platform mirror job is the only writer; the mount is absent everywhere else.
"""

from __future__ import annotations

from pathlib import Path

MARKET_MIRROR_MOUNT = Path("/market")
# The mirror's directory on the data share; the only part of the share a sandbox task mounts.
MARKET_MIRROR_SHARE_SUBDIR = "market"

# Internal-research cold-store bar prefixes that must never enter the public /market mirror.
INTERNAL_BARS_PREFIX = "internal_bars/"
INTERNAL_TUSHARE_BARS_PREFIX = "internal_bars/tushare/"
INTERNAL_TUSHARE_CLIENT_PREFIX = "tushare_"
_MIRROR_EXCLUDED_INSTRUMENT_PREFIXES = ("tushare_ashare:", "tushare_index:")


def is_mirror_excluded_bar_key(key: str) -> bool:
    """Return True when ``key`` belongs to internal-research bars or Tushare namespaces."""
    normalized = key.lstrip("/")
    if normalized.startswith((INTERNAL_BARS_PREFIX, INTERNAL_TUSHARE_CLIENT_PREFIX)):
        return True
    blocked_prefixes = (INTERNAL_TUSHARE_CLIENT_PREFIX, *_MIRROR_EXCLUDED_INSTRUMENT_PREFIXES)
    return any(segment.startswith(blocked_prefixes) for segment in normalized.split("/") if segment)


def mirrored_name(key: str, modified: float) -> str:
    return f"{key}@{modified!r}"


def mirrored_shard(key: str, modified: float) -> Path | None:
    """The mirror's copy of exactly this version of ``key``, if it holds one."""
    path = MARKET_MIRROR_MOUNT / mirrored_name(key, modified)
    return path if path.is_file() else None


def is_mirror_link(path: Path) -> bool:
    """Whether ``path`` is a symlink whose target lies in the mirror."""
    return path.is_symlink() and path.resolve().is_relative_to(MARKET_MIRROR_MOUNT.resolve())

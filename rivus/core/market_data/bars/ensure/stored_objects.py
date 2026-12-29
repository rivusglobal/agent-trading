"""Datasets whose stored form is one or more whole objects per request (a finished game's files)."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Sequence

from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.bar_stamp import content_version_id
from rivus.core.market_data.bars.ensure.bar_stamp_store import (
    read_bar_stamp,
    request_stamp,
    write_bar_stamp,
)
from rivus.core.market_data.bars.ensure.outcome import Outcome, OutcomeStatus

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend


def stored_objects_outcome(
    backend: "StorageBackend", request: BarEnsureRequest, keys: Sequence[str]
) -> Outcome:
    """PRESENT over ``request``'s objects at ``keys`` (key-sorted).

    The version id is the hash of their concatenated bytes (for one object, the id its stamp
    holds). ``fetched_at`` is the newest stamp's, and ``None`` unless every object has one.
    """
    version_id = content_version_id(b"".join(backend.read_bytes(key) for key in keys))
    stamps = [read_bar_stamp(backend, key) for key in keys]
    present = [s for s in stamps if s is not None]
    fetched_at = max(s.fetched_at for s in present) if len(present) == len(stamps) else None
    return Outcome(request, OutcomeStatus.PRESENT, version_id, fetched_at, "stored object")


def stamp_stored_objects(
    backend: "StorageBackend",
    request: BarEnsureRequest,
    keys: Sequence[str],
    source: str,
    as_of: datetime,
) -> Outcome:
    """Stamp the objects a fetch of ``request`` just wrote; the FETCHED outcome over them."""
    for key in keys:
        version_id = content_version_id(backend.read_bytes(key))
        write_bar_stamp(backend, key, request_stamp(request, as_of, source, version_id))
    stored = stored_objects_outcome(backend, request, keys)
    return Outcome(request, OutcomeStatus.FETCHED, stored.version_id, as_of, "fetched")

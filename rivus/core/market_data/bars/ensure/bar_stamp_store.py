"""Reads and writes of bar stamps and empty sentinels (part of the pinned writer set)."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import TYPE_CHECKING

from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.bar_stamp import BarStamp
from rivus.core.market_data.bars.ensure.constant import (
    BAR_STAMP_SUFFIX,
    EMPTY_SENTINEL_PREFIX,
    EMPTY_SENTINEL_TTL,
    ENSURED_STAMP_PREFIX,
    RETIRED_NBA_FREQUENCY_REFUSAL,
)
from rivus.core.market_data.bars.freshness import BAR_COMPLETENESS_LAG

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend


import json
from dataclasses import dataclass
from datetime import timezone


@dataclass(frozen=True)
class EmptySentinel:
    """``expires_at`` bounds how long the negative result is trusted (``EMPTY_SENTINEL_TTL``)."""

    stamp: BarStamp
    expires_at: datetime
    detail: str
    version: int

    def to_json(self) -> bytes:
        return json.dumps(
            {
                "stamp": json.loads(self.stamp.to_json()),
                "expires_at": self.expires_at.astimezone(timezone.utc).isoformat(),
                "detail": self.detail,
                "version": self.version,
            },
            sort_keys=True,
        ).encode("utf-8")

    @classmethod
    def from_json(cls, raw: bytes) -> "EmptySentinel":
        data = json.loads(raw.decode("utf-8"))
        return cls(
            stamp=BarStamp.from_json(json.dumps(data["stamp"]).encode("utf-8")),
            expires_at=datetime.fromisoformat(data["expires_at"]).astimezone(timezone.utc),
            detail=data["detail"],
            version=data["version"] if "version" in data else 0,  # no version: version 0
        )


def stamp_key(data_key: str) -> str:
    return f"{data_key}{BAR_STAMP_SUFFIX}"


def write_bar_stamp(backend: "StorageBackend", data_key: str, stamp: BarStamp) -> None:
    backend.write_bytes(stamp_key(data_key), stamp.to_json())


def read_bar_stamp(backend: "StorageBackend", data_key: str) -> BarStamp | None:
    key = stamp_key(data_key)
    if not backend.exists(key):
        return None
    return BarStamp.from_json(backend.read_bytes(key))


def sentinel_key(request: BarEnsureRequest) -> str:
    digest = hashlib.sha256(request.describe().encode("utf-8")).hexdigest()[:24]
    return f"{EMPTY_SENTINEL_PREFIX}{request.client}/{digest}.json"


def request_stamp(
    request: BarEnsureRequest, fetched_at: datetime, source: str, version_id: str
) -> BarStamp:
    """The stamp of what one fetch of ``request`` produced."""
    return BarStamp(
        fetched_at=fetched_at,
        source=source,
        window_start=request.window_start,
        window_end=request.window_end,
        frequency=request.frequency,
        complete=request.window_end <= fetched_at - BAR_COMPLETENESS_LAG,
        version_id=version_id,
    )


def write_empty_sentinel(
    backend: "StorageBackend",
    request: BarEnsureRequest,
    fetched_at: datetime,
    detail: str,
    version: int,
) -> None:
    stamp = request_stamp(request, fetched_at, request.client, "empty")
    sentinel = EmptySentinel(stamp, fetched_at + EMPTY_SENTINEL_TTL, detail, version)
    backend.write_bytes(sentinel_key(request), sentinel.to_json())


def read_honoured_sentinel(
    backend: "StorageBackend", request: BarEnsureRequest, as_of: datetime, version: int
) -> EmptySentinel | None:
    """The stored negative result when it may still be trusted, else ``None`` (ask the source
    again).

    Honoured only when the window had already ended before ``fetched_at - BAR_COMPLETENESS_LAG``
    (the source had no reason to still be filling it), the sentinel has not expired, and it does
    not record the retired NBA frequency refusal, and was written at ``version`` or later (a
    sentinel stored before versioning counts as version 0).
    """
    key = sentinel_key(request)
    if not backend.exists(key):
        return None
    sentinel = EmptySentinel.from_json(backend.read_bytes(key))
    if not sentinel.stamp.complete or as_of >= sentinel.expires_at:
        return None
    if sentinel.version < version:
        return None
    if sentinel.detail.startswith(RETIRED_NBA_FREQUENCY_REFUSAL):
        return None
    return sentinel


def ensured_data_key(request: BarEnsureRequest) -> str:
    """Data key standing for a request whose bars are many shards; its stamp sits beside it."""
    digest = hashlib.sha256(request.describe().encode("utf-8")).hexdigest()[:24]
    return f"{ENSURED_STAMP_PREFIX}{request.client}/{digest}"

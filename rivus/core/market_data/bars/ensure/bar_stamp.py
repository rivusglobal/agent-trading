"""The point-in-time stamp stored beside every object the ensure
step writes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone


def content_version_id(content: bytes) -> str:
    """Immutable version id of a stored object: the hex SHA-256 of its bytes."""
    return hashlib.sha256(content).hexdigest()


def _parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(timezone.utc)


@dataclass(frozen=True)
class BarStamp:
    """``fetched_at`` is the trusted parent's UTC clock at fetch; ``complete`` means the window
    ended
    at least ``BAR_COMPLETENESS_LAG`` before ``fetched_at`` (data that can no longer change)."""

    fetched_at: datetime
    source: str
    window_start: datetime
    window_end: datetime
    frequency: str
    complete: bool
    version_id: str

    def to_json(self) -> bytes:
        return json.dumps(
            {
                "fetched_at": self.fetched_at.astimezone(timezone.utc).isoformat(),
                "source": self.source,
                "window_start": self.window_start.astimezone(timezone.utc).isoformat(),
                "window_end": self.window_end.astimezone(timezone.utc).isoformat(),
                "frequency": self.frequency,
                "complete": self.complete,
                "version_id": self.version_id,
            },
            sort_keys=True,
        ).encode("utf-8")

    @classmethod
    def from_json(cls, raw: bytes) -> "BarStamp":
        data = json.loads(raw.decode("utf-8"))
        return cls(
            fetched_at=_parse_utc(data["fetched_at"]),
            source=data["source"],
            window_start=_parse_utc(data["window_start"]),
            window_end=_parse_utc(data["window_end"]),
            frequency=data["frequency"],
            complete=data["complete"],
            version_id=data["version_id"],
        )

"""The two bar fields the ingestion ledger reads from a returned vendor bar."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, SupportsFloat


class ClosedBar(Protocol):
    @property
    def timestamp(self) -> datetime: ...

    @property
    def close(self) -> SupportsFloat: ...

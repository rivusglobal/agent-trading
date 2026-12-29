"""The venue read an engine-signed adapter offers so a live order can be checked against the
account's own equity."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rivus.core.trading.engine.account.types import AccountSnapshot


@runtime_checkable
class AccountSnapshotReader(Protocol):
    def read_account_snapshot(self) -> AccountSnapshot:
        """One fresh read of the venue account. Raises when the venue cannot be read or answers
        something unusable; it never returns a stale, cached or estimated value."""
        ...

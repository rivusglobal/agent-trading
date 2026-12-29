"""Where the conditional-tokens logs of a Polygon receipt are kept once read."""

from __future__ import annotations

from typing import Protocol

from rivus.core.prediction_markets.data.ctf_log import CtfLog


class CtfReceiptStore(Protocol):
    """A receipt never changes, so its conditional-tokens logs are stored once per transaction.
    A transaction with no conditional-tokens log is stored as an empty tuple."""

    def get(self, transaction_hash: str) -> tuple[CtfLog, ...] | None:
        """The stored logs, or ``None`` when the transaction was never read."""
        ...

    def put(self, transaction_hash: str, block_hash: str, logs: tuple[CtfLog, ...]) -> None:
        """Store the logs of a transaction; a transaction already stored is left as is."""
        ...

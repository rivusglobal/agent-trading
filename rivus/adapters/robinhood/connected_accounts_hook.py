"""The Robinhood connected-account reader the entry point installs for venue eligibility."""

from __future__ import annotations

from typing import Callable

_reader: Callable[[str], tuple[str, ...]] | None = None


def set_robinhood_connected_accounts_reader(reader: Callable[[str], tuple[str, ...]]) -> None:
    """Install the process's reader of the account ids a user has connected at Robinhood."""
    global _reader
    _reader = reader


def require_robinhood_connected_account_ids(user_id: str) -> tuple[str, ...]:
    """Account ids Robinhood reports for ``user_id``; raises when no reader is installed."""
    if _reader is None:
        raise RuntimeError(
            "robinhood connected-accounts reader is not installed; "
            "the program's start-up code must install it"
        )
    return _reader(user_id)

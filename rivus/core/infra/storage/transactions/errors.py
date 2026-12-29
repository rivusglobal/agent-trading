"""Errors of ``rivus.core.infra.storage.transactions``."""

from __future__ import annotations


class BackendWithoutTransactionError(AttributeError):
    pass


class StoreTransactionConflictError(Exception):
    """The backend aborted the transaction as the loser of a deadlock or serialization
    conflict; nothing was written, so a pure body may rerun. Deliberately not a
    ``RuntimeError``, so no broad fallback swallows it.
    """


class StoreIdleTransactionTimeoutError(Exception):
    """The server killed the session for ``idle_in_transaction_session_timeout`` (SQLSTATE
    25P03 is ``__cause__``); nothing landed. Fail closed. Not a ``RuntimeError`` or driver
    error, as :class:`StoreLockTimeoutError`.
    """

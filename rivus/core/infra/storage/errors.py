"""Errors of ``rivus.core.infra.storage``."""

from __future__ import annotations


class StoreAppendTargetError(ValueError):
    """An append targeted a stored value that is not a list."""


class StoreLockTimeoutError(Exception):
    """The backend cancelled a lock wait that exceeded the transaction's ``lock_timeout``.

    The write did NOT land (SQLSTATE 55P03 is ``__cause__``). Auth, billing, lease and
    write paths must surface it, never treat it as success or absence; a pure body may
    rerun the transaction. Deliberately neither ``RuntimeError`` nor a driver error, so no
    broad handler swallows it.
    """


class PostgresConnectionBudgetExhaustedError(RuntimeError):
    """No connection slot freed up within ``POSTGRES_CONNECT_WAIT_SECONDS``.

    Deliberately NOT a ``psycopg2.Error``, so an allowlisted DAO
    ``except psycopg2.Error`` handler can never swallow it and an exhausted budget
    never reads as "row absent".
    """


class PostgresInfrastructureError(RuntimeError):
    """The database (or its pooler) could not answer; the data was never consulted.

    Deliberately NOT a ``psycopg2.Error``, for the same reason as
    :class:`PostgresConnectionBudgetExhaustedError`.
    """


class StoreSessionTerminatedError(Exception):
    """The server terminated the session (SQLSTATE 57P01 ``admin_shutdown``).

    If the kill landed after COMMIT was sent the outcome is unknown: re-read before treating the
    write as absent.
    """

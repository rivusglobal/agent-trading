"""Errors a best-effort store or notify call may raise on I/O (not bugs).

Best-effort sites catch exactly ``store_io_errors()`` and log; anything else
propagates. Vendor SDK classes are registered by the entry point through
:func:`set_store_io_error_types`.
"""

from __future__ import annotations

from rivus.core.infra.storage.constant import STORE_FAIL_CLOSED_ERRORS
from rivus.core.infra.storage.errors import (
    PostgresConnectionBudgetExhaustedError,
    PostgresInfrastructureError,
)

STORE_IO_ERRORS_BASE: tuple[type[Exception], ...] = (
    OSError,  # includes TimeoutError and ConnectionError
    PostgresConnectionBudgetExhaustedError,  # pool saturated: the realistic Postgres-down signal
    PostgresInfrastructureError,
    *STORE_FAIL_CLOSED_ERRORS,
)

_vendor_types: tuple[type[Exception], ...] | None = None


def set_store_io_error_types(vendor_types: tuple[type[Exception], ...]) -> None:
    """Install the vendor SDK exception classes this process's stores can raise."""
    global _vendor_types
    _vendor_types = vendor_types


def store_io_errors(*also: type[Exception]) -> tuple[type[Exception], ...]:
    """The full store-I/O tuple plus a caller's ``also`` classes, in one typed tuple for an
    ``except`` clause; raises when this process never installed the vendor types."""
    if _vendor_types is None:
        raise RuntimeError(
            "store I/O error types are not installed; the program's start-up code must install them"
        )
    return (*STORE_IO_ERRORS_BASE, *_vendor_types, *also)

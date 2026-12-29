"""Constants of ``rivus.core.infra.storage``."""

from __future__ import annotations

from rivus.core.infra.storage.errors import StoreLockTimeoutError, StoreSessionTerminatedError
from rivus.core.infra.storage.transactions.errors import StoreIdleTransactionTimeoutError

# A lock-wait timeout, an idle-transaction kill and a terminated session each lost the write.
STORE_FAIL_CLOSED_ERRORS = (
    StoreLockTimeoutError,
    StoreIdleTransactionTimeoutError,
    StoreSessionTerminatedError,
)

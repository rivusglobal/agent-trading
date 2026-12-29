"""The one ``DefaultAzureCredential`` of this process.

A fresh instance repeats the whole credential chain: multi-second latency per use
and rate-limited IMDS traffic.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from rivus.core.infra.process.state import register_process_cache

if TYPE_CHECKING:
    from azure.identity import DefaultAzureCredential

_CREDENTIAL_CACHE: DefaultAzureCredential | None = None
_CREDENTIAL_LOCK = threading.Lock()


def get_azure_credential() -> DefaultAzureCredential:
    """Return the process's shared ``DefaultAzureCredential``, building it once."""
    global _CREDENTIAL_CACHE
    with _CREDENTIAL_LOCK:
        if _CREDENTIAL_CACHE is None:
            # Lazy: azure-identity is an optional dependency, absent off Azure.
            from azure.identity import DefaultAzureCredential

            _CREDENTIAL_CACHE = DefaultAzureCredential()
        return _CREDENTIAL_CACHE


def reset_azure_credential() -> None:
    global _CREDENTIAL_CACHE
    with _CREDENTIAL_LOCK:
        _CREDENTIAL_CACHE = None


register_process_cache(
    "rivus.adapters.azure.storage.credential._CREDENTIAL_CACHE", reset_azure_credential
)

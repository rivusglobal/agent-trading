"""The Azure credential provider the entry point installs for library callers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from azure.core.credentials import TokenCredential

_provider: Callable[[], TokenCredential] | None = None


def set_azure_credential_provider(provider: Callable[[], TokenCredential]) -> None:
    """Install the process's shared Azure credential constructor."""
    global _provider
    _provider = provider


def require_azure_credential() -> TokenCredential:
    """The shared Azure credential; raises when this process never installed a provider."""
    if _provider is None:
        raise RuntimeError(
            "azure credential provider is not installed; "
            "the program's start-up code must install it"
        )
    return _provider()

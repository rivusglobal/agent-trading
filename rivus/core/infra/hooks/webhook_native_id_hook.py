"""The venue-native ticker resolvers the entry point installs for outbound broker webhooks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rivus.core.market_data.catalog.store import CatalogStore

CatalogStoreSource = Callable[[], "CatalogStore"]


@dataclass(frozen=True)
class WebhookNativeIds:
    """``native_id``: the native ticker of any routed instrument; ``signal_bot_native_id``: the
    same restricted to the signal-bot venue. Both take ``(instrument_id, catalog_store)``."""

    native_id: Callable[[str, CatalogStoreSource], str]
    signal_bot_native_id: Callable[[str, CatalogStoreSource], str]


_resolvers: WebhookNativeIds | None = None


def set_webhook_native_ids(resolvers: WebhookNativeIds) -> None:
    """Install the process's webhook native-id resolvers."""
    global _resolvers
    _resolvers = resolvers


def require_webhook_native_ids() -> WebhookNativeIds:
    """The installed resolvers; raises when this process never installed them."""
    if _resolvers is None:
        raise RuntimeError(
            "webhook native-id resolvers are not installed; "
            "the program's start-up code must install them "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _resolvers

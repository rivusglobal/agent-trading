"""OKX InstId mapping for TV outbound webhooks."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from rivus.adapters.okx.venue_instrument_map import VENUE_OKX, venue_native_id_from_instrument_id
from rivus.core.infra.hooks.webhook_native_id_hook import WebhookNativeIds

if TYPE_CHECKING:
    from rivus.core.market_data.catalog.store import CatalogStore


def okx_inst_id_from_instrument_id(
    instrument_id: str,
    *,
    catalog_store: Callable[[], "CatalogStore"],
) -> str:
    """Return the OKX InstId for a Rivus instrument reference."""
    return venue_native_id_from_instrument_id(
        instrument_id, catalog_store=catalog_store, venue=VENUE_OKX
    )


def _native_id(instrument_id: str, catalog_store: Callable[[], "CatalogStore"]) -> str:
    return venue_native_id_from_instrument_id(instrument_id, catalog_store=catalog_store)


def _signal_bot_native_id(instrument_id: str, catalog_store: Callable[[], "CatalogStore"]) -> str:
    return okx_inst_id_from_instrument_id(instrument_id, catalog_store=catalog_store)


WEBHOOK_NATIVE_IDS = WebhookNativeIds(
    native_id=_native_id, signal_bot_native_id=_signal_bot_native_id
)

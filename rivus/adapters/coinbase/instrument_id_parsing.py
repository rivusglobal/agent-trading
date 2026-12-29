"""Coinbase instrument-id parsing, shared by the client and the webhook ticker mapping."""

from __future__ import annotations

from rivus.adapters.coinbase.descriptor import COINBASE_INSTRUMENT_PREFIXES


def parse_coinbase_instrument_id(instrument_id: str) -> tuple[str, str]:
    """Parse ``coinbase_spot:PRODUCT-ID`` into ``(prefix, product_id)``."""
    if ":" not in instrument_id:
        raise ValueError(
            f"Invalid instrument format: {instrument_id}. Must be 'coinbase_spot:PRODUCT-ID'"
        )
    prefix, product_id = instrument_id.split(":", 1)
    if prefix not in COINBASE_INSTRUMENT_PREFIXES or not product_id:
        raise ValueError(
            f"Invalid instrument format: {instrument_id}. Must be 'coinbase_spot:PRODUCT-ID'"
        )
    return prefix, product_id

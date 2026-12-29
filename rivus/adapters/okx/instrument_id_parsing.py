"""OKX instrument-id parsing: the Rivus ``<prefix>:<native id>`` convention into native parts."""

from __future__ import annotations

from rivus.core.contracts.venue.descriptor import require_venue_descriptors


def parse_okx_instrument_id(inst_id: str) -> tuple:
    """Parse instrument ID into provider, type, and OKX instrument."""
    if ":" not in inst_id:
        raise ValueError(
            f"Invalid instrument format: {inst_id}. "
            "Must contain ':' separator (e.g., 'okx_spot:BTC-USDT')"
        )

    provider_part, okx_inst_id = inst_id.split(":", 1)

    instrument_types = require_venue_descriptors().native_instrument_types()
    if provider_part not in instrument_types:
        valid_prefixes = ", ".join(instrument_types)
        raise ValueError(
            f"Unknown instrument prefix: {provider_part}. Valid prefixes: {valid_prefixes}"
        )

    inst_type = instrument_types[provider_part]
    return ("okx", inst_type, okx_inst_id)

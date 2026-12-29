"""Identity of the Polymarket wallet-positions snapshot field, as pure functions.

Same contract as ``wallet_flow_identity``: a followed wallet is data, not
code. ``polymarket_wallet_positions_<address>`` is the field of any lowercase ``0x`` + 40-hex
address; the address is never normalized, so one wallet has exactly one field name.
"""

from __future__ import annotations

from rivus.core.market_data.fields.ingestion.wallet.flow_identity import is_wallet_address

# The wallet's CURRENT positions snapshot, one field per wallet (identity in
# ``wallet_positions_identity``), refreshed on the engine clock tick.
VENUE_WALLET_POSITIONS_FIELD_PREFIX = "polymarket_wallet_positions_"


def wallet_positions_field_name(address: str) -> str:
    """The snapshot field name of ``address``; raises on a non-canonical address."""
    if not is_wallet_address(address):
        raise ValueError(
            f"wallet address must be lowercase 0x + 40 hex characters, got {address!r}"
        )
    return f"{VENUE_WALLET_POSITIONS_FIELD_PREFIX}{address}"

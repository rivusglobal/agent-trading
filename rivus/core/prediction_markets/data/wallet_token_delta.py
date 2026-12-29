"""One token's signed balance change of a wallet within one transaction."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class WalletTokenDelta:
    """``token_id`` is the decimal ERC-1155 id (the venue's ``asset`` / ``token_id``);
    ``shares`` is the wallet's net change in shares (positive minted or received)."""

    token_id: str
    shares: Decimal

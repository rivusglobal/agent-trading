"""The only key to live Kalshi orders and cancels."""

from __future__ import annotations

from dataclasses import dataclass

# Module-private proof of minting: a permit built without this exact object cannot be constructed,
# and one built by ``object.__new__`` has no ``mint`` for ``verify`` to read. Only the future
# user-only live path imports it
# (``tests/architecture/test_kalshi_live_order_permit_stays_unminted.py`` flags every reference to
# it outside this module and the adapter).
_MINT = object()


@dataclass(frozen=True)
class KalshiLiveOrderPermit:
    """Proof that the user authorized live Kalshi orders.

    There is deliberately no minting helper, no environment-variable path and no default. In
    this phase only tests construct it; the future user-only live path will mint it.
    """

    authorization_id: str
    issued_to: str
    mint: object

    def __post_init__(self) -> None:
        for name in ("authorization_id", "issued_to"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        self.verify()

    def verify(self) -> None:
        """Raise unless this permit was minted with the module-private sentinel."""
        if self.mint is not _MINT:
            raise ValueError("KalshiLiveOrderPermit was not minted by the user-only live path")

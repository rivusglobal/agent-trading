"""``TokenPrice`` — a binary prediction-market price tagged with the token it is quoted in.

The single owner of the YES/NO price complement. A binary
prediction engine instrument is priced on the YES token; the venue has no native short,
so a short is held as the NO token, whose venue price is ``1 - YES price``.
Every price an adapter hands the engine (``Fill.price``,
``OrderStatusUpdate.average_fill_price``, ``Trade.price``, ``VenuePosition``
prices) must be the YES-terms price, matching the signed YES-instrument
quantity it rides with and the YES-terms settlement close
(``direction_settlement.settlement_close_price``). Venue-side prices stay
wrapped in this type so a NO-token price cannot reach a ``Decimal`` engine
field without an explicit ``yes_terms()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from rivus.core.prediction_markets.contracts.prediction_contract import ContractSide


@dataclass(frozen=True)
class TokenPrice:
    """A price in ``side``'s token terms."""

    side: ContractSide
    price: Decimal

    @classmethod
    def from_yes(cls, side: ContractSide, yes_price: Decimal) -> TokenPrice:
        """The ``side`` token's price for a YES-terms price."""
        return cls(side, yes_price if side is ContractSide.YES else Decimal("1") - yes_price)

    def yes_terms(self) -> Decimal:
        """This price on the YES instrument."""
        return self.price if self.side is ContractSide.YES else Decimal("1") - self.price

    def yes_quantity(self, token_quantity: Decimal) -> Decimal:
        """A signed quantity of ``side``'s token, as a signed YES-instrument quantity.

        Buying NO is being short YES (no native short): a NO-token quantity flips sign, a YES-token
        quantity is unchanged.
        """
        return token_quantity if self.side is ContractSide.YES else -token_quantity

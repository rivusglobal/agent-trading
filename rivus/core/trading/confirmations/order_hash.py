"""The hash that binds a user's approval to one exact order."""

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal

from rivus.core.contracts.types import ProposalTimeInForce
from rivus.core.trading.confirmations.constant import ORDER_HASH_VERSION
from rivus.core.trading.confirmations.types import ProposalSide


def _canonical(value: Decimal) -> str:
    """``Decimal("1.50")``, ``Decimal("1.5")`` and a NUMERIC read back as 1.5 hash alike."""
    return format(value.normalize(), "f")


@dataclass(frozen=True)
class OrderTerms:
    """The order one approval binds, apart from the proposal's revision."""

    user_id: str
    engine_id: str
    instrument: str
    side: ProposalSide
    quantity: Decimal
    limit_price: Decimal
    time_in_force: ProposalTimeInForce
    proposal_id: str


def order_hash(terms: OrderTerms, revision: int) -> str:
    """``v2:<sha256 hex>`` over the JSON array of the eight terms then ``revision``, in this
    order.
    ``revision`` counts re-pricings, so an old approval does not become valid again when a price
    returns.
    """
    payload = json.dumps(
        [
            terms.user_id,
            terms.engine_id,
            terms.instrument,
            terms.side.value,
            _canonical(terms.quantity),
            _canonical(terms.limit_price),
            terms.time_in_force.value,
            terms.proposal_id,
            revision,
        ],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return f"{ORDER_HASH_VERSION}:{hashlib.sha256(payload.encode('ascii')).hexdigest()}"

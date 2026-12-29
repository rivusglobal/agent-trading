"""One limit order the bot proposes and the user may approve (``confirm_proposals``)."""

import re
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal

from rivus.core.contracts.types import ProposalTimeInForce
from rivus.core.trading.confirmations.constant import (
    ID_PATTERN,
    MAX_DECIMAL_PLACES,
    MAX_LIMIT_PRICE,
    MAX_QUANTITY,
)
from rivus.core.trading.confirmations.order_hash import OrderTerms, order_hash
from rivus.core.trading.confirmations.types import ProposalSide, ProposalStatus


def _require_bounded(name: str, value: Decimal, maximum: Decimal) -> None:
    if not value.is_finite() or not 0 < value < maximum:
        raise ValueError(f"proposal {name} must be a finite number in (0, {maximum}), got {value}")
    if -int(value.as_tuple().exponent) > MAX_DECIMAL_PLACES:
        raise ValueError(f"proposal {name} has more than {MAX_DECIMAL_PLACES} decimal places")


@dataclass(frozen=True)
class TradeProposal:
    proposal_id: str
    user_id: str
    engine_id: str
    engine_order_id: str
    instrument: str
    side: ProposalSide
    quantity: Decimal
    limit_price: Decimal
    time_in_force: ProposalTimeInForce
    status: ProposalStatus
    order_hash: str
    revision: int
    reason_code: str
    created_at: datetime
    updated_at: datetime
    # The bot's current quote: the reference of the user-edit bound. Set at birth and re-quoted
    # only by an ENGINE re-pricing, never by a user edit (migration 087).
    proposed_limit_price: Decimal

    def __post_init__(self) -> None:
        _require_bounded("quantity", self.quantity, MAX_QUANTITY)
        _require_bounded("limit_price", self.limit_price, MAX_LIMIT_PRICE)
        _require_bounded("proposed_limit_price", self.proposed_limit_price, MAX_LIMIT_PRICE)
        if self.revision < 0:
            raise ValueError("proposal revision must not be negative")
        for name in ("created_at", "updated_at"):
            if getattr(self, name).tzinfo is None:
                raise ValueError(f"proposal {name} must be timezone-aware")
        for name in ("user_id", "engine_id", "proposal_id"):
            if not re.fullmatch(ID_PATTERN, getattr(self, name)):
                raise ValueError(f"proposal {name} must be 1-255 printable ASCII characters")
        if self.order_hash != self.compute_hash():
            raise ValueError(f"order_hash {self.order_hash!r} does not match the order")

    def terms(self) -> OrderTerms:
        return OrderTerms(
            user_id=self.user_id,
            engine_id=self.engine_id,
            instrument=self.instrument,
            side=self.side,
            quantity=self.quantity,
            limit_price=self.limit_price,
            time_in_force=self.time_in_force,
            proposal_id=self.proposal_id,
        )

    def compute_hash(self) -> str:
        return order_hash(self.terms(), self.revision)

    def repriced(self, limit_price: Decimal, *, bot_requote: bool) -> "TradeProposal":
        """The same order back in PENDING at ``limit_price``, one revision later, with the
        matching new hash (``updated_at`` is the store's to set). ``bot_requote`` (an ENGINE
        re-price) moves the bound's reference to the new price; a user edit leaves it."""
        revision = self.revision + 1
        new_hash = order_hash(replace(self.terms(), limit_price=limit_price), revision)
        return replace(
            self,
            limit_price=limit_price,
            status=ProposalStatus.PENDING,
            order_hash=new_hash,
            revision=revision,
            proposed_limit_price=limit_price if bot_requote else self.proposed_limit_price,
        )

    @classmethod
    def pending(
        cls,
        terms: OrderTerms,
        engine_order_id: str,
        reason_code: str,
        created_at: datetime,
    ) -> "TradeProposal":
        """A new PENDING proposal (revision 0) of ``terms`` with its order_hash computed."""
        return cls(
            proposal_id=terms.proposal_id,
            user_id=terms.user_id,
            engine_id=terms.engine_id,
            engine_order_id=engine_order_id,
            instrument=terms.instrument,
            side=terms.side,
            quantity=terms.quantity,
            limit_price=terms.limit_price,
            time_in_force=terms.time_in_force,
            status=ProposalStatus.PENDING,
            order_hash=order_hash(terms, 0),
            revision=0,
            reason_code=reason_code,
            created_at=created_at,
            updated_at=created_at,
            proposed_limit_price=terms.limit_price,
        )

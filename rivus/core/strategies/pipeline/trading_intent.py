"""TradingIntent — the engine-facing target for one instrument.

``target_weight`` is a signed ``Decimal`` — positive for ``LONG``, negative for
``SHORT``, exactly zero for ``FLAT`` — so its sign always agrees with ``side``.
Decimal (not float) because weights map to money downstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal
from typing import Optional

from rivus.core.contracts.errors import CandidateContractTypeError, CandidateContractViolationError
from rivus.core.contracts.informational_value import refuse_informational
from rivus.core.strategies.pipeline.order_type import OrderType
from rivus.core.strategies.pipeline.side import Side


@dataclass(frozen=True)
class TradingIntent:
    """A target position for one instrument.

    ``target_weight`` is a fraction of total equity (not of gross exposure). ``|target_weight| <=
    1`` is enforced only when the engine translates the intent
    (``TradingEngine._intents_to_signals``), not at construction. ``limit_price``: required for
    LIMIT, optional stop-limit cap for STOP, None for MARKET; ``stop_price`` is required for STOP.
    ``target_quantity`` (signed SHARES, same sign as ``side``, never on FLAT) is sized as is and
    never re-priced from the weight. ``valid_for`` releases an unfilled entry order after decision
    step end + ``valid_for`` (event time); None keeps the bar-count TTL. With ``target_quantity``,
    ``target_weight`` is still required and bounded.

    A weight commits ``|target_weight| * equity`` of money. A LONG buys at ``price`` per share;
    a SHORT on a 0/1 binary contract (Polymarket, Polymarket US, Kalshi) commits ``1 - price``
    per share, what buying the other outcome costs, so it sizes ``|weight| * equity / (1 - price)``
    shares. A SHORT on any other instrument (perpetual, spot, stock) sizes ``|weight| * equity /
    price`` shares as before.
    """

    instrument_id: str
    side: Side
    target_weight: Decimal
    reason: str
    order_type: OrderType = OrderType.MARKET
    limit_price: Optional[Decimal] = None
    stop_price: Optional[Decimal] = None
    valid_for: Optional[timedelta] = None
    # Keyword-only: the positional signature (and every stored call) is unchanged.
    target_quantity: Optional[Decimal] = field(default=None, kw_only=True)
    post_only: bool = field(default=False, kw_only=True)
    cancel_side: Optional[Side] = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        # An order is never sized or priced from informational positions.
        refuse_informational(
            "TradingIntent",
            target_weight=self.target_weight,
            limit_price=self.limit_price,
            stop_price=self.stop_price,
            target_quantity=self.target_quantity,
        )
        if not isinstance(self.target_weight, Decimal):
            raise CandidateContractTypeError(
                "TradingIntent.target_weight must be Decimal, got "
                f"{type(self.target_weight).__name__}"
            )
        if self.valid_for is not None and self.valid_for <= timedelta(0):
            raise CandidateContractViolationError(f"valid_for must be > 0, got {self.valid_for}")
        if self.post_only and self.order_type is not OrderType.LIMIT:
            raise CandidateContractViolationError(
                f"post_only is only valid on LIMIT intents, got {self.order_type}"
            )
        if self.cancel_side is not None:
            if self.order_type is not OrderType.CANCEL:
                raise CandidateContractViolationError(
                    f"cancel_side is only valid on CANCEL intents, got {self.order_type}"
                )
            if self.cancel_side is Side.FLAT:
                raise CandidateContractViolationError(
                    "cancel_side must be Side.LONG or Side.SHORT (use None to cancel both sides)"
                )
        self._check_side_weight()
        self._check_target_quantity()
        self._check_order_type_prices()

    def _check_side_weight(self) -> None:
        if self.side is Side.LONG and self.target_weight <= 0:
            raise CandidateContractViolationError(
                f"LONG intent must have positive weight, got {self.target_weight}"
            )
        if self.side is Side.SHORT and self.target_weight >= 0:
            raise CandidateContractViolationError(
                f"SHORT intent must have negative weight, got {self.target_weight}"
            )
        if self.side is Side.FLAT and self.target_weight != 0:
            raise CandidateContractViolationError(
                f"FLAT intent must have zero weight, got {self.target_weight}"
            )

    def _check_target_quantity(self) -> None:
        if self.target_quantity is not None:
            if not isinstance(self.target_quantity, Decimal):
                raise CandidateContractTypeError(
                    "TradingIntent.target_quantity must be Decimal, got "
                    f"{type(self.target_quantity).__name__}"
                )
            if self.side is Side.FLAT:
                raise CandidateContractViolationError(
                    "FLAT intent must not set target_quantity (its weight is exact)"
                )
            if (self.side is Side.LONG) != (self.target_quantity > 0) or self.target_quantity == 0:
                raise CandidateContractViolationError(
                    f"{self.side.name} intent must have a same-signed target_quantity, "
                    f"got {self.target_quantity}"
                )

    def _check_order_type_prices(self) -> None:
        if self.order_type is OrderType.LIMIT:
            if self.limit_price is None:
                raise CandidateContractViolationError("LIMIT intent must have limit_price set")
            if self.stop_price is not None:
                raise CandidateContractViolationError(
                    f"LIMIT intent must not set stop_price, got {self.stop_price}"
                )
        elif self.order_type is OrderType.STOP:
            if self.stop_price is None:
                raise CandidateContractViolationError("STOP intent must have stop_price set")
            # limit_price optional here — a stop-limit cap.
        elif self.order_type is OrderType.MARKET:
            if self.limit_price is not None:
                raise CandidateContractViolationError(
                    f"MARKET intent must not set limit_price, got {self.limit_price}"
                )
            if self.stop_price is not None:
                raise CandidateContractViolationError(
                    f"MARKET intent must not set stop_price, got {self.stop_price}"
                )
        elif self.order_type is OrderType.CANCEL:
            # A retraction expresses no direction and no price.
            # Side FLAT / zero weight is already enforced above.
            if self.side is not Side.FLAT:
                raise CandidateContractViolationError(
                    f"CANCEL intent must be FLAT, got {self.side}"
                )
            if self.limit_price is not None:
                raise CandidateContractViolationError(
                    f"CANCEL intent must not set limit_price, got {self.limit_price}"
                )
            if self.stop_price is not None:
                raise CandidateContractViolationError(
                    f"CANCEL intent must not set stop_price, got {self.stop_price}"
                )

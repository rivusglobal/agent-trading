"""Payout bounds for binary prediction-market fill prices."""

from __future__ import annotations

import logging
from decimal import Decimal

from rivus.core.trading.engine.error.errors import SlippedToPayoutBoundError
from rivus.core.trading.engine.risk.pre_trade_admission import (
    BinaryPriceOutOfRangeError,
    is_binary_prediction_instrument,
)

logger = logging.getLogger(__name__)

_ZERO = Decimal("0")
_ONE = Decimal("1")


class PayoutBoundClamper:
    """Refuses a synthetic fill of a binary share that has no price strictly inside (0, 1).

    A binary share pays 0 or 1. A buy whose slipped price (``reference * (1 + slippage)``)
    reaches 1 has zero upside, and the venue's tick caps well below 1, so it is not
    executable and is declined, never filled at the bound (a 0.9997 buy at 8 bps would
    otherwise fill at 1.0003 and then at an entry price of exactly 1). A sell whose
    slipped price reaches 0 is declined symmetrically. Fills strictly inside (0, 1) are
    unchanged. Both declines are counted, and the first per instrument logs a WARNING.
    An unslipped reference outside [0, 1] or non-finite is bad data: ``BinaryPriceOutOfRangeError``.
    """

    def __init__(self) -> None:
        self.declined_count = 0
        self.slip_declined_count = 0
        self._declined_logged_instruments: set[str] = set()
        self._slip_declined_logged_instruments: set[str] = set()

    def record_decline(
        self, instrument_id: str, reference_price: Decimal, error: BinaryPriceOutOfRangeError
    ) -> None:
        """Count a fill declined for an unusable binary reference price. The first decline per
        instrument logs a WARNING with the running count (corrupt market data stays loud);
        later ones only count, so a persistent bad bar cannot spam."""
        self.declined_count += 1
        if instrument_id not in self._declined_logged_instruments:
            self._declined_logged_instruments.add(instrument_id)
            logger.warning(
                "binary_reference_price_out_of_range_declined",
                extra={
                    "instrument_id": instrument_id,
                    "reference_price": str(reference_price),
                    "detail": str(error),
                    "declined_count": self.declined_count,
                },
            )

    def record_slip_decline(
        self, instrument_id: str, reference_price: Decimal, error: SlippedToPayoutBoundError
    ) -> None:
        """Count a fill declined because slippage reached the payout bound (first per
        instrument logs a WARNING with the running count)."""
        self.slip_declined_count += 1
        if instrument_id not in self._slip_declined_logged_instruments:
            self._slip_declined_logged_instruments.add(instrument_id)
            logger.warning(
                "slipped_fill_price_at_payout_bound_declined",
                extra={
                    "instrument_id": instrument_id,
                    "reference_price": str(reference_price),
                    "detail": str(error),
                    "slip_declined_count": self.slip_declined_count,
                },
            )

    def executable_price(
        self, instrument_id: str, reference_price: Decimal, slipped_price: Decimal
    ) -> Decimal:
        """``slipped_price`` if it can be filled; raises ``BinaryPriceOutOfRangeError`` for a bad
        reference and ``SlippedToPayoutBoundError`` when slippage reached the bound."""
        if not is_binary_prediction_instrument(instrument_id):
            return slipped_price
        if not (reference_price.is_finite() and _ZERO <= reference_price <= _ONE):
            raise BinaryPriceOutOfRangeError(
                f"{instrument_id}: binary reference price {reference_price} is outside [0, 1]"
            )
        if not _ZERO < slipped_price < _ONE:
            raise SlippedToPayoutBoundError(
                f"{instrument_id}: slipped price {slipped_price} (reference {reference_price}) "
                "is not strictly inside (0, 1)"
            )
        return slipped_price

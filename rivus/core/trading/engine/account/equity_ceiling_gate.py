"""Per-order refusal of a live order against the venue account's OWN equity.

The engine's order-time admission (``pre_trade_admission.admit_order``) clips an order against
the engine's own decision-time estimate of equity. This gate runs the same rule against a fresh
read of the venue account, immediately before the send, and REFUSES (never clips) an order that
would take the account's gross exposure above the strategy's ``max_gross_leverage`` times that
equity. One account read per order that opens risk; an order that only shrinks the venue
position (reduce-only or not) adds no exposure and passes without a read, so an exit is never
blocked by an unreadable account.

A failed read refuses the order: there is no fallback to the engine's estimate and no default.
The gate runs in the engine process, beside user alpha code (``CeilingEnforcement.IN_PROCESS``):
it stops mistakes, it is not a guarantee against hostile code.
"""

from __future__ import annotations

import logging
from decimal import Decimal
from functools import partial
from typing import Optional

from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.infra.failures.capture import capture_failure
from rivus.core.infra.failures.types import FailureRecord
from rivus.core.market_data.exception_label import exception_type_and_origin
from rivus.core.trading.engine.account.snapshot_reader import AccountSnapshotReader
from rivus.core.trading.engine.account.types import AccountSnapshot
from rivus.core.trading.engine.collateral_mode import CollateralMode
from rivus.core.trading.engine.orders.admission import OrderAdmissionRequest, opens_risk
from rivus.core.trading.engine.risk.pre_trade_admission import (
    ONE,
    ZERO,
    AdmissionBook,
    AdmissionOrder,
    admit_order,
    exposure_unit,
    is_binary_prediction_instrument,
)
from rivus.core.trading.engine.risk.pre_trade_limits import (
    PreTradeLimits,
    live_limits_ceiling_refusal,
)

logger = logging.getLogger(__name__)


def _exposure_price(request: OrderAdmissionRequest) -> Optional[Decimal]:
    """The price an order's exposure is measured at: the highest it can fill at for a gross
    check. A buy fills at or below its limit, so the limit bounds it. A sell fills at or ABOVE
    its limit, so a limit below the mark (a marketable sell) fills near the mark: measure at
    max(limit, mark), never the limit alone; a sell with no mark has no usable price. On a 0/1
    binary a sell's exposure is ``1 - fill``, which the limit bounds from above, so the limit is
    used as is. A non-finite limit or mark yields None (price unavailable)."""
    limit, mark = request.limit_price, request.mark_price
    if limit is not None and not limit.is_finite():
        return None
    if mark is not None and not mark.is_finite():
        return None
    if limit is None:
        return mark
    if request.signed_quantity > 0 or is_binary_prediction_instrument(request.instrument_id):
        return limit
    return None if mark is None else max(limit, mark)


class AccountEquityCeilingGate:
    """An ``OrderAdmissionGate`` over one venue account's own equity."""

    def __init__(
        self, venue: VenueId, limits: PreTradeLimits, reader: AccountSnapshotReader
    ) -> None:
        refusal = live_limits_ceiling_refusal(limits)
        if refusal is not None:
            raise ValueError(refusal.message)
        self._venue = venue
        # Only the gross-leverage room is this gate's concern: cash, per-instrument caps and the
        # loss bound stay with the engine's own admission, so they are switched off here.
        self._limits = PreTradeLimits(
            max_gross_leverage=limits.max_gross_leverage,
            instrument_cost_cap_pct=None,
            cash_floor=ZERO,
            collateral=CollateralMode.MARGIN,
        )
        self._reader = reader

    def admit(self, request: OrderAdmissionRequest) -> Optional[OrderDeclineReason]:
        if request.reduce_only:
            return None
        held = request.venue_position
        if held is None:
            return OrderDeclineReason.HOLDINGS_UNRECONCILED
        if not request.signed_quantity.is_finite():
            logger.error(
                "live_order_refused_non_finite_quantity",
                extra={
                    "venue": self._venue,
                    "instrument_id": request.instrument_id,
                    "signed_quantity": str(request.signed_quantity),
                },
            )
            return OrderDeclineReason.LOCAL_VALIDATION_FAILED
        if not opens_risk(held, request.signed_quantity):
            return None
        price = _exposure_price(request)
        if price is None or not price.is_finite() or price <= 0:
            return OrderDeclineReason.PRICE_UNAVAILABLE
        if is_binary_prediction_instrument(request.instrument_id) and price > ONE:
            return OrderDeclineReason.PRICE_OUT_OF_DOMAIN
        snapshot: Optional[AccountSnapshot] = capture_failure(
            "account_equity_ceiling_gate.read_account_snapshot",
            self._reader.read_account_snapshot,
            project=exception_type_and_origin,
            otherwise=partial(self._note_read_failed, request.instrument_id),
        )
        if snapshot is None:
            return OrderDeclineReason.ACCOUNT_EQUITY_UNAVAILABLE
        return self._check(request, held, price, snapshot)

    def _check(
        self,
        request: OrderAdmissionRequest,
        held: Decimal,
        price: Decimal,
        snapshot: AccountSnapshot,
    ) -> Optional[OrderDeclineReason]:
        binary = is_binary_prediction_instrument(request.instrument_id)
        own_exposure = abs(held) * exposure_unit(held, price, binary)
        verdict = admit_order(
            self._limits,
            AdmissionOrder(request.instrument_id, request.signed_quantity, price),
            AdmissionBook(
                equity=snapshot.equity,
                cash=ZERO,
                settled_quantity=held,
                entry_price=None,
                in_flight_quantity=ZERO,
                other_gross=max(snapshot.gross_exposure - own_exposure, ZERO),
                other_in_flight_buy_notional=ZERO,
                cost_rate=ZERO,
            ),
        )
        adjustment = verdict.adjustment
        if adjustment is None:
            return None
        logger.error(
            "live_order_refused_account_gross_leverage",
            extra={
                "venue": self._venue,
                "instrument_id": request.instrument_id,
                "account_equity": str(snapshot.equity),
                "account_gross_exposure": str(snapshot.gross_exposure),
                "max_gross_leverage": str(self._limits.max_gross_leverage),
                "requested_increase_notional": adjustment.requested,
                "admitted_increase_notional": adjustment.applied,
                "refusal": (
                    f"{self._venue}: {adjustment.reason}; account equity "
                    f"{snapshot.equity}, account gross {snapshot.gross_exposure}, "
                    f"limit {self._limits.max_gross_leverage}x"
                ),
            },
        )
        return OrderDeclineReason.ACCOUNT_GROSS_LEVERAGE_EXCEEDED

    def _note_read_failed(
        self, instrument_id: str, failure: FailureRecord[tuple[str, str]]
    ) -> None:
        error_type, error_origin = failure.detail
        logger.error(
            "live_order_refused_account_equity_unavailable",
            extra={
                "venue": self._venue,
                "instrument_id": instrument_id,
                "error_type": error_type,
                "error_origin": error_origin,
                "refusal": (
                    f"{self._venue}: account equity could not be read "
                    f"({error_type}); the order is refused, never checked against the "
                    "engine's own estimate"
                ),
            },
        )
        return None

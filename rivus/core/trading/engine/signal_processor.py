"""Signal Processor"""

from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from rivus.core.contracts.portfolio import money_per_share
from rivus.core.contracts.signal import Signal, SignalType
from rivus.core.contracts.types import PositionBasis
from rivus.core.trading.engine.config import DEFAULT_MIN_TRADE_NOTIONAL, DEFAULT_REBALANCE_BAND_PCT
from rivus.core.trading.engine.constant import (
    ALREADY_AT_TARGET_REASON,
    QUANTITY_TOO_SMALL_REASON,
)


@dataclass(frozen=True)
class SignalQuantityResult:
    """Sized order delta, or ``None`` with the reason no order is needed/sized."""

    quantity: Optional[Decimal]
    reject_reason: Optional[str]


class SignalProcessor:
    """Signal → order quantity. ONE implementation for all modes.

    Returns a signed quantity delta (positive buy), or ``None`` for an invalid or no-op signal.
    """

    def __init__(
        self,
        max_position_pct: Optional[Decimal] = None,
        min_trade_notional: Decimal = DEFAULT_MIN_TRADE_NOTIONAL,
        rebalance_band_pct: Decimal = DEFAULT_REBALANCE_BAND_PCT,
    ):
        self.max_position_pct = max_position_pct
        self.min_trade_notional = min_trade_notional
        self.rebalance_band_pct = rebalance_band_pct

    def target_quantity(
        self,
        signal: Signal,
        equity: Decimal,
        current_price: Optional[Decimal],
    ) -> Optional[Decimal]:
        """Convert a signal into a target quantity (the position the signal
        wants), independent of any current/committed position.
        ``None`` when invalid: missing or zero price, a short on a 0/1 binary priced at or above
        1, or an unrecognised signal type.
        """
        if current_price is None or current_price == 0:
            return None
        if signal.signal_type == SignalType.TARGET_QUANTITY:
            return signal.value
        target_money = self._target_money(signal, equity)
        if target_money is None:
            return None
        unit = money_per_share(signal.instrument_id, target_money, current_price)
        if unit <= 0:
            return None
        return target_money / unit

    def _target_money(self, signal: Signal, equity: Decimal) -> Optional[Decimal]:
        """The signed money a money-denominated signal commits (positive long)."""
        if signal.signal_type == SignalType.TARGET_WEIGHT:
            return equity * signal.value
        if signal.signal_type == SignalType.TARGET_NOTIONAL:
            return signal.value
        if signal.signal_type == SignalType.ALPHA_SCORE:
            alpha = float(signal.value)
            alpha_cap = float(self.max_position_pct) if self.max_position_pct is not None else 1.0
            target_notional = equity * Decimal(str(min(abs(alpha), 1.0) * alpha_cap))
            if alpha > 0:
                return target_notional
            return -target_notional if alpha < 0 else Decimal("0")
        if signal.signal_type == SignalType.PROBABILITY:
            # P > 0.5 → long, P < 0.5 → short
            max_pct = self.max_position_pct if self.max_position_pct is not None else Decimal("1")
            return equity * (signal.value - Decimal("0.5")) * 2 * max_pct
        return None

    def size_order(
        self,
        signal: Signal,
        basis: PositionBasis,
        current_price: Decimal,
        exact_shares: bool = False,
        bypass_rebalance_band: bool = False,
    ) -> SignalQuantityResult:
        """Convert signal to signed order quantity delta, distinguishing an already-at-target
        no-op (``already_at_target``) from an order clipped by the economic no-trade band
        (``quantity_too_small``).

        Sized against the instrument's committed PositionBasis (settled + in-flight), not raw
        settled Portfolio -- a signal restating an already-fully-committed target sizes to (near)
        zero instead of a fee/price-drift residual.

        An economic no-trade band (``min_trade_notional`` / ``rebalance_band_pct``) applies ONLY
        to same-side rebalances (target and committed quantity share a sign, both non-zero).
        Opens, closes, and sign-flips always size at the full delta -- the band never suppresses a
        real transition.

        ``exact_shares``: the signal is a share-exact target from a pipeline intent's
        ``target_quantity``. A REDUCTION toward it (same side, smaller) is exempt from the band
        and the min-notional: it keeps exactly the shares the strategy does not own, so a small
        copied exit next to a large unrelated holding is never dropped. The venue minimum still
        applies downstream.
        """
        target_qty = self.target_quantity(signal, basis.equity, current_price)
        if target_qty is None:
            return SignalQuantityResult(None, QUANTITY_TOO_SMALL_REASON)

        order_qty = target_qty - basis.committed_quantity
        if order_qty == 0:
            return SignalQuantityResult(None, ALREADY_AT_TARGET_REASON)

        same_side_rebalance = (
            target_qty != 0
            and basis.committed_quantity != 0
            and (target_qty > 0) == (basis.committed_quantity > 0)
        )
        exact_reduction = (
            exact_shares and same_side_rebalance and abs(target_qty) < abs(basis.committed_quantity)
        )
        contribution_buy = bypass_rebalance_band and same_side_rebalance and order_qty > 0
        if same_side_rebalance and not exact_reduction:
            unit = money_per_share(signal.instrument_id, target_qty, current_price)
            if abs(order_qty * unit) < self.min_trade_notional:
                return SignalQuantityResult(None, QUANTITY_TOO_SMALL_REASON)
            if not contribution_buy and abs(order_qty) < self.rebalance_band_pct * abs(target_qty):
                return SignalQuantityResult(None, QUANTITY_TOO_SMALL_REASON)

        return SignalQuantityResult(order_qty, None)

    def compute_order_quantity(
        self,
        signal: Signal,
        basis: PositionBasis,
        current_price: Decimal,
        exact_shares: bool = False,
        bypass_rebalance_band: bool = False,
    ) -> Optional[Decimal]:
        """Return the signed order quantity delta from :meth:`size_order`, or ``None``."""
        return self.size_order(
            signal,
            basis,
            current_price,
            exact_shares=exact_shares,
            bypass_rebalance_band=bypass_rebalance_band,
        ).quantity

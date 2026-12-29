"""Adapter: crypto Signal -> prediction-market trade recommendation."""

from decimal import Decimal
from typing import Dict, Mapping

from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.strategies.signal_adapters.types import TradeRecommendation


class CryptoSignalAdapter:
    """Translate a v3 crypto ``Signal`` into a ``TradeRecommendation`` dict."""

    def signal_to_prediction_trade(
        self, signal: Signal, market_context: Mapping[str, object]
    ) -> Dict[str, object]:
        """Convert a crypto ``signal`` into a trade recommendation dict.

        ``market_context`` must hold Decimal ``price`` and ``portfolio_value``.
        """
        price = self._coerce_decimal(market_context["price"])
        portfolio_value = self._coerce_decimal(market_context["portfolio_value"])

        # CANCEL short-circuits sizing — we only emit a cancel verb.
        if signal.order_type == SignalOrderType.CANCEL:
            rec = TradeRecommendation(
                action="EXIT",
                side="FLAT",
                order_type="CANCEL",
                instrument_id=signal.instrument_id,
                size=Decimal("0"),
                notional=Decimal("0"),
                price=None,
                confidence=signal.confidence,
            )
            return rec.as_dict()

        notional = self._compute_notional(signal, portfolio_value)
        side = self._compute_side(signal)
        action = "HOLD" if side == "FLAT" else "ENTER"

        # Effective price for sizing: prefer limit_price for LIMIT orders so
        # size matches the price the order will fill at; otherwise use mid.
        effective_price = (
            signal.limit_price if signal.order_type == SignalOrderType.LIMIT else price
        )
        size = (
            (notional / effective_price)
            if effective_price and effective_price > 0
            else Decimal("0")
        )

        order_type = self._map_order_type(signal.order_type)
        order_price = self._compute_order_price(signal)

        rec = TradeRecommendation(
            action=action,
            side=side,
            order_type=order_type,
            instrument_id=signal.instrument_id,
            size=size,
            notional=notional,
            price=order_price,
            confidence=signal.confidence,
        )
        return rec.as_dict()

    @staticmethod
    def _coerce_decimal(value: object) -> Decimal:
        if isinstance(value, Decimal):
            return value
        return Decimal(str(value))

    @staticmethod
    def _compute_notional(signal: Signal, portfolio_value: Decimal) -> Decimal:
        """Map signal_type to a notional dollar size."""
        sig_type = signal.signal_type
        value = signal.value

        if sig_type == SignalType.TARGET_WEIGHT:
            return abs(value) * portfolio_value
        if sig_type == SignalType.TARGET_NOTIONAL:
            return abs(value)
        if sig_type == SignalType.ALPHA_SCORE:
            # Use |score| clipped to [0, 1] as a fractional weight.
            magnitude = abs(value)
            if magnitude > Decimal("1"):
                magnitude = Decimal("1")
            return magnitude * portfolio_value
        if sig_type == SignalType.PROBABILITY:
            # Edge-from-coin-flip: |p - 0.5| * 2 in [0, 1].
            edge = abs(value - Decimal("0.5")) * Decimal("2")
            return edge * portfolio_value
        # TARGET_QUANTITY and any future types: treat value as units, return
        # quantity * price-equivalent notional. We don't have a unit price
        # here for quantity signals from a crypto strategy, so fall back to 0.
        return Decimal("0")

    @staticmethod
    def _compute_side(signal: Signal) -> str:
        sig_type = signal.signal_type
        if sig_type == SignalType.PROBABILITY:
            v = signal.value
            if v > Decimal("0.5"):
                return "BUY"
            if v < Decimal("0.5"):
                return "SELL"
            return "FLAT"
        # All other types: positive long, negative short, zero flat.
        if signal.is_long:
            return "BUY"
        if signal.is_short:
            return "SELL"
        return "FLAT"

    @staticmethod
    def _map_order_type(order_type: SignalOrderType) -> str:
        return {
            SignalOrderType.MARKET: "MARKET",
            SignalOrderType.LIMIT: "LIMIT",
            SignalOrderType.STOP: "STOP",
            SignalOrderType.TRAIL: "TRAIL",
            SignalOrderType.CANCEL: "CANCEL",
        }[order_type]

    @staticmethod
    def _compute_order_price(signal: Signal):
        if signal.order_type == SignalOrderType.LIMIT:
            return signal.limit_price
        if signal.order_type == SignalOrderType.STOP:
            return signal.stop_price
        return None

"""Prediction Market Risk Manager"""

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

from rivus.core.prediction_markets.contracts.game_context import PredictionMarketContext
from rivus.core.prediction_markets.signals.base import PredictionSignal, SignalDirection

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PredictionRiskLimits:
    """Risk limits for prediction market trading."""

    max_contracts_per_market: int = 100
    max_total_exposure: Decimal = Decimal("500")
    max_exposure_per_game: Decimal = Decimal("200")
    max_loss_per_game: Decimal = Decimal("50")
    min_spread_cents: int = 2
    min_confidence: float = 0.6
    cooldown_after_loss_seconds: int = 60


_DEFAULT_LIMITS = PredictionRiskLimits()


class PredictionRiskManager:
    """Prediction market risk management.

    Limits: total exposure, per-game exposure, per-game loss (stop trading when breached),
    spread/liquidity and a post-loss cooldown.
    """

    def __init__(self, limits: PredictionRiskLimits = _DEFAULT_LIMITS):
        self._limits = limits
        self._game_pnl: Decimal = Decimal("0")
        self._last_loss_time: Optional[datetime] = None

    @property
    def limits(self) -> PredictionRiskLimits:
        return self._limits

    def evaluate_signal(
        self,
        signal: PredictionSignal,
        context: PredictionMarketContext,
    ) -> bool:
        """Risk-check a signal. Returns True if approved."""
        # 1. Confidence threshold
        if signal.confidence < self._limits.min_confidence:
            logger.debug(
                "Rejected: confidence %.2f < %.2f",
                signal.confidence,
                self._limits.min_confidence,
            )
            return False

        # 2. Cooldown after loss
        if self._last_loss_time:
            elapsed = (context.timestamp - self._last_loss_time).total_seconds()
            if elapsed < self._limits.cooldown_after_loss_seconds:
                logger.debug(
                    "Rejected: cooldown (%ds remaining)",
                    self._limits.cooldown_after_loss_seconds - elapsed,
                )
                return False

        # 3. Max contracts per market
        current_position = abs(context.positions.get(signal.contract_id, 0))
        if current_position + signal.quantity > self._limits.max_contracts_per_market:
            logger.debug(
                "Rejected: would exceed max contracts per market (%d + %d > %d)",
                current_position,
                signal.quantity,
                self._limits.max_contracts_per_market,
            )
            return False

        # 4. Total exposure check
        total_exposure = self._calculate_total_exposure(context)
        new_cost = self._estimate_cost(signal, context)
        if total_exposure + new_cost > self._limits.max_total_exposure:
            logger.debug(
                "Rejected: would exceed total exposure ($%.2f + $%.2f > $%.2f)",
                total_exposure,
                new_cost,
                self._limits.max_total_exposure,
            )
            return False

        # 5. Per-game exposure check
        game_exposure = self._calculate_game_exposure(context)
        if game_exposure + new_cost > self._limits.max_exposure_per_game:
            logger.debug(
                "Rejected: would exceed per-game exposure ($%.2f + $%.2f > $%.2f)",
                game_exposure,
                new_cost,
                self._limits.max_exposure_per_game,
            )
            return False

        # 6. Per-game loss limit
        if self._game_pnl < -self._limits.max_loss_per_game:
            logger.debug(
                "Rejected: game loss limit reached ($%.2f)",
                self._game_pnl,
            )
            return False

        # 7. Spread/liquidity check
        contract = context.get_contract(signal.contract_id)
        if contract:
            spread_cents = int(contract.spread * 100)
            if spread_cents < self._limits.min_spread_cents:
                logger.debug(
                    "Rejected: spread too tight (%d¢ < %d¢)",
                    spread_cents,
                    self._limits.min_spread_cents,
                )
                return False

        return True

    def record_pnl(self, pnl: Decimal) -> None:
        """Record realized P&L for the current game."""
        self._game_pnl += pnl
        if pnl < 0:
            self._last_loss_time = datetime.now(timezone.utc)

    def reset(self) -> None:
        """Reset between games."""
        self._game_pnl = Decimal("0")
        self._last_loss_time = None

    def _calculate_total_exposure(self, context: PredictionMarketContext) -> Decimal:
        """Calculate total dollar exposure across all positions."""
        total = Decimal("0")
        for contract_id, qty in context.positions.items():
            contract = context.get_contract(contract_id)
            if contract and qty != 0:
                # Exposure = quantity * max possible loss per contract
                # For YES: lose up to the price paid
                # For NO: lose up to (1 - price paid)
                price = contract.yes_price if qty > 0 else contract.no_price
                total += price * abs(qty)
        return total

    def _calculate_game_exposure(self, context: PredictionMarketContext) -> Decimal:
        """Calculate exposure for the current game only.

        Currently identical to total exposure (single-game focus only).
        """
        return self._calculate_total_exposure(context)

    def _estimate_cost(
        self,
        signal: PredictionSignal,
        context: PredictionMarketContext,
    ) -> Decimal:
        """Estimate dollar cost of executing a signal."""
        contract = context.get_contract(signal.contract_id)
        if contract is None:
            return Decimal(str(signal.quantity)) * Decimal("0.50")

        # Cost = quantity * price (in dollars)

        if signal.direction in (
            SignalDirection.BUY_YES,
            SignalDirection.SELL_NO,
        ):
            price = contract.yes_ask
        else:
            price = contract.no_price

        return price * signal.quantity

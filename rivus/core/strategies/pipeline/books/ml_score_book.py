"""The ML-score book: a trained model scores the universe, the book is sized by score.

An ASSEMBLY POINT like ``ConstructedBookStrategy``, not a model implementation. Inference
lives in ``MLModelAlphaFamily``, pass-through forecasts in ``IdentityForecaster``, and
score-proportional sizing in ``ScoreProportionalConstructor``; this class chains them behind
one pinned ``model_version`` and rebalances once per UTC-aligned period of ``rebalance_bars``.
A submitted strategy wires it with literals (see ``rivus.agents.research.strategy.templates``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING, Mapping, Optional

from rivus.core.contracts.portfolio import Portfolio
from rivus.core.infra.wire_adapter import JsonMapping, JsonObject, is_int
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.research.ml.constant import MEDMAD_ROLL_CAP
from rivus.core.research.ml.model_alpha_family import ML_SCORE_FEATURE_NAME, MLModelAlphaFamily
from rivus.core.research.ml.model_store import ModelStore
from rivus.core.strategies.pipeline.cross_sectional_strategy import CrossSectionalStrategy
from rivus.core.strategies.pipeline.forecaster import IdentityForecaster
from rivus.core.strategies.pipeline.portfolio_constructor import ScoreProportionalConstructor
from rivus.core.strategies.pipeline.trading_intent import TradingIntent

if TYPE_CHECKING:
    from rivus.core.market_data.fields.data_context import DataContext

# ``MLModelAlphaFamily._feature_row`` reads the value at the current bar plus, for a model
# trained on MedMAD-clipped features, the ``MEDMAD_ROLL_CAP`` prior bars the clip is measured
# against. Declared for the deeper case because the model loads lazily, after warmup is sized.
_WARMUP_BARS = MEDMAD_ROLL_CAP + 1

# Origin of the UTC rebalance-period grid.
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class RebalanceCadence:
    """Rebalance every ``rebalance_bars`` bars of the engine's ``primary_frequency`` grid."""

    rebalance_bars: int
    primary_frequency: str


class MLScoreBookStrategy:
    """Score the universe with one pinned trained model and size proportionally to score.

    ``model_store`` is the user/worldview-scoped store the runner injects; ``rebalance_bars``
    should equal the model's label horizon, since re-sizing every bar pays costs on noise the
    forecast never claimed to predict. Between rebalances the strategy emits no intents and the
    engine holds the book. Rebalances fall on UTC-aligned periods counted from the epoch, so a
    restart or a prod-sim replay lands on the same phase. ``primary_frequency`` is the engine's
    bar grid (converts ``rebalance_bars`` to a time step and keys the warmup declaration).
    """

    def __init__(
        self,
        instruments: list[str],
        model_store: ModelStore,
        *,
        model_version: str,
        cadence: RebalanceCadence,
        max_gross: Decimal,
    ) -> None:
        rebalance_bars = cadence.rebalance_bars
        if rebalance_bars < 1:
            raise ValueError(f"rebalance_bars must be >= 1, got {rebalance_bars}")
        self._bar_frequency = Frequency(cadence.primary_frequency)
        self._rebalance_period = FREQUENCY_DELTAS[self._bar_frequency] * rebalance_bars
        self._last_rebalance_period: Optional[int] = None
        self._strategy = CrossSectionalStrategy(
            family=MLModelAlphaFamily(
                model_version=model_version,
                instruments=instruments,
                model_store=model_store,
                rebalance_bars=rebalance_bars,
            ),
            feature_name=ML_SCORE_FEATURE_NAME,
            forecaster=IdentityForecaster(),
            constructor=ScoreProportionalConstructor(max_gross=max_gross),
        )

    def required_warmup_bars(self) -> Mapping[str, int]:
        """Declare the per-frequency bar history this strategy needs."""
        return {self._bar_frequency.value: _WARMUP_BARS}

    def export_runtime_state(self) -> JsonObject:
        """Return the last rebalanced period index for restart persistence."""
        return {"last_rebalance_period": self._last_rebalance_period}

    def restore_runtime_state(self, state: JsonMapping) -> None:
        """Restore the last rebalanced period index after a restart."""
        if "last_rebalance_period" not in state:
            raise KeyError("MLScoreBookStrategy state missing required 'last_rebalance_period'")
        period = state["last_rebalance_period"]
        if period is not None and not is_int(period):
            raise TypeError(
                f"MLScoreBookStrategy last_rebalance_period must be int or None, got {period!r}"
            )
        self._last_rebalance_period = period

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        """Rebuild the book once per rebalance period; hold it (no intents) between.

        The first bar seen in a new period rebalances, so a skipped bar delays by a bar, not a
        period.
        """
        period = (ctx.timestamp - _EPOCH) // self._rebalance_period
        if period == self._last_rebalance_period:
            return []
        self._last_rebalance_period = period
        return self._strategy.target_intents(ctx, portfolio)

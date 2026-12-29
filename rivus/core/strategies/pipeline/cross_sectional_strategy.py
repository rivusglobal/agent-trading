"""CrossSectionalStrategy: ``family.compute`` -> ``forecaster.predict`` ->
``constructor.build``.

The family returns the nested-dict panel ``{instrument_id: {feature_name: score}}``
(:class:`AlphaFamilyLike`); :meth:`_scores_for` is the one place that adapts one named
feature into a typed :class:`AlphaScores`, so everything downstream is typed.
"""

from __future__ import annotations

import logging
import math

from rivus.core.contracts.portfolio import Portfolio
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.research.analysis.instrument_key import InstrumentSkip
from rivus.core.strategies.pipeline.alpha.coverage_checking import CoverageChecking
from rivus.core.strategies.pipeline.alpha.inline_alpha_timing_reporting import (
    collect_inline_alpha_timings,
)
from rivus.core.strategies.pipeline.alpha.scores import AlphaScores
from rivus.core.strategies.pipeline.coverage_verdict import CoverageVerdict
from rivus.core.strategies.pipeline.declaring.minimum_declaring import InstrumentMinimumDeclaring
from rivus.core.strategies.pipeline.family_protocol import AlphaFamilyLike
from rivus.core.strategies.pipeline.forecaster import Forecaster
from rivus.core.strategies.pipeline.inline.types import InlineAlphaTiming
from rivus.core.strategies.pipeline.portfolio_constructor import PortfolioConstructor
from rivus.core.strategies.pipeline.score_sign import ScoreSign
from rivus.core.strategies.pipeline.signal_frame_skip_reporting import collect_signal_frame_skips
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.strategies.pipeline.warmup.hold_ledger import WarmupHoldLedger
from rivus.core.strategies.pipeline.warmup.ledger_declaring import collect_warmup_ledgers

logger = logging.getLogger(__name__)


class CrossSectionalStrategy:
    """Compose an alpha family, a forecaster, and a portfolio constructor."""

    def __init__(
        self,
        family: AlphaFamilyLike,
        feature_name: str,
        forecaster: Forecaster,
        constructor: PortfolioConstructor,
        *,
        sign: ScoreSign = ScoreSign.IDENTITY,
    ) -> None:
        if not feature_name:
            raise ValueError("feature_name must be non-empty")
        self._family = family
        self._feature_name = feature_name
        self._forecaster = forecaster
        self._constructor = constructor
        self._sign = sign

    def recorded_signal_frame_skips(self) -> tuple[InstrumentSkip, ...]:
        """The family's instrument skips for the run."""
        return collect_signal_frame_skips(self._family)

    def recorded_inline_alpha_timings(self) -> tuple[InlineAlphaTiming, ...]:
        """The family's inline alpha compute timings for the run."""
        return collect_inline_alpha_timings(self._family)

    def warmup_ledgers(self) -> tuple[WarmupHoldLedger, ...]:
        """The family's warmup-hold ledgers (it is where holds are decided)."""
        return collect_warmup_ledgers(self._family)

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        """Run family -> forecaster -> constructor and return the target book."""
        scores = self._scores_for(ctx)
        # Both sides must declare: the family why instruments are missing, the
        # constructor how many it needs (the declaration pattern).
        if isinstance(self._family, CoverageChecking) and isinstance(
            self._constructor, InstrumentMinimumDeclaring
        ):
            verdict = self._family.require_scored(ctx, self._constructor.required_instruments)
            if verdict is CoverageVerdict.AWAITING_WARMUP:
                # Blended alphas have not begun scoring (leading warmup): hold flat.
                return []
        forecast = self._forecaster.predict(scores, ctx)
        intents = self._constructor.build(forecast, portfolio)
        logger.info(
            "cross_sectional_strategy.target_intents",
            extra={
                "feature_name": self._feature_name,
                "sign": self._sign.value,
                "timestamp": ctx.timestamp.isoformat(),
                "n_scored": len(scores.scores),
                "n_intents": len(intents),
            },
        )
        return intents

    def _scores_for(self, ctx: DataContext) -> AlphaScores:
        """Select ``self._feature_name`` out of the family's panel into typed AlphaScores.

        A missing feature raises :class:`KeyError` with the available names, never an empty or
        default score set. ``self._sign`` is applied here, so every later stage sees one
        already-oriented score set. A non-finite score is no score: ranked, a NaN lands anywhere.
        """
        panel = self._family.compute(ctx)
        multiplier = self._sign.multiplier
        scores: dict[str, float] = {
            instrument_id: features[self._feature_name] * multiplier
            for instrument_id, features in panel.items()
            if self._feature_name in features
        }
        if panel and not scores:
            available = sorted({name for features in panel.values() for name in features})
            raise KeyError(
                f"Family did not produce feature {self._feature_name!r} for any "
                f"instrument; available features: {available!r}"
            )
        finite = {i: score for i, score in scores.items() if math.isfinite(score)}
        return AlphaScores(feature_name=self._feature_name, scores=finite)

"""InlineScores — each pool alpha scored by its own ``compute`` on the engine's DataContext.

Same code in backtest, paper and live: at decision instant ``T`` every blended alpha's
family computes on ``ctx`` (bars sealed at ``T``), so no stored score and no clock shift is
involved. Missing bars are whatever the engine's own field store makes of them (this source
never bridges a gap differently). A failing alpha fails the run with
:class:`AlphaInlineComputeError`; nothing is skipped or substituted.

An instrument an alpha has never scored is leading warm-up (the blend holds flat); one it
scored before and then dropped is an interior hole, a defect the blend refuses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd

from rivus.core.contracts.errors import CandidateContractViolationError
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.strategies.pipeline.alpha.errors import AlphaInlineComputeError
from rivus.core.strategies.pipeline.alpha.types import AlphaSourcePins
from rivus.core.strategies.pipeline.alpha_source_loader import AlphaSourceLoader
from rivus.core.strategies.pipeline.constant import MAX_INLINE_ALPHAS_PER_BLEND
from rivus.core.strategies.pipeline.family_protocol import AlphaFamilyLike
from rivus.core.strategies.pipeline.inline.types import InlineAlphaTiming
from rivus.core.strategies.pipeline.types import BarAlphaScores


@dataclass(frozen=True)
class InlineScores:
    """Runs ``alpha_ids``' pinned families lazily, on the first scored bar."""

    alpha_ids: tuple[str, ...]
    # alpha_id -> its loaded family; filled on first use (construction runs in the trusted
    # parent, where no pool source may be imported).
    _families: dict[str, AlphaFamilyLike] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _hashes: dict[str, str] = field(default_factory=dict, init=False, repr=False, compare=False)
    # (alpha_id, instrument_id) pairs that have had a finite score.
    _scored: set[tuple[str, str]] = field(
        default_factory=set, init=False, repr=False, compare=False
    )
    _timings: dict[str, InlineAlphaTiming] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if len(self.alpha_ids) > MAX_INLINE_ALPHAS_PER_BLEND:
            raise CandidateContractViolationError(
                f"an inline blend runs at most {MAX_INLINE_ALPHAS_PER_BLEND} alphas, "
                f"got {len(self.alpha_ids)}"
            )

    def scores_at(self, ctx: DataContext) -> BarAlphaScores:
        families = self._loaded_families(ctx.timestamp)
        active = tuple(ctx.universe.active())
        values = {instrument_id: np.full(len(self.alpha_ids), np.nan) for instrument_id in active}
        for position, alpha_id in enumerate(self.alpha_ids):
            started = perf_counter()
            # Boundary: the pool alpha's own code runs here, so any failure of it is
            # re-raised with the alpha's identity and the decision instant.
            try:
                panel = families[alpha_id].compute(ctx)
            except Exception as exc:
                raise AlphaInlineComputeError(
                    alpha_id=alpha_id,
                    code_hash=self._hashes[alpha_id],
                    timestamp=ctx.timestamp,
                    cause=exc,
                ) from exc
            self._record_timing(alpha_id, perf_counter() - started)
            for instrument_id, features in panel.items():
                if instrument_id not in values:
                    raise ValueError(
                        f"alpha {alpha_id} scored {instrument_id}, which is not in the "
                        "active universe"
                    )
                if len(features) != 1:
                    raise ValueError(
                        f"alpha {alpha_id} emitted {len(features)} features for "
                        f"{instrument_id}; an inline alpha emits exactly one"
                    )
                score = float(next(iter(features.values())))
                values[instrument_id][position] = score
                if np.isfinite(score):
                    self._scored.add((alpha_id, instrument_id))
        return BarAlphaScores(values=values, skipped={})

    def first_score_ahead(
        self, alpha_id: str, instrument_id: str, ctx: DataContext
    ) -> pd.Timestamp | None:
        """The next bar (the earliest a first score could come) until the alpha has scored it."""
        if (alpha_id, instrument_id) in self._scored:
            return None
        return pd.Timestamp(ctx.timestamp + FREQUENCY_DELTAS[ctx.bar_grid.bar_frequency])

    def frame_keys(self) -> tuple[str, ...]:
        return ()

    def recorded_timings(self) -> tuple[InlineAlphaTiming, ...]:
        """Per-alpha compute time so far, in blend order."""
        return tuple(
            self._timings[alpha_id] for alpha_id in self.alpha_ids if alpha_id in self._timings
        )

    def required_lookback_bars(self) -> int:
        """The deepest lookback any alpha's pin declares (read from ``pins.json``, no import)."""
        return AlphaSourcePins.from_environment().max_lookback_bars(self.alpha_ids)

    def _loaded_families(self, at: datetime) -> dict[str, AlphaFamilyLike]:
        if self._families:
            return self._families
        loader = AlphaSourceLoader(AlphaSourcePins.from_environment())
        # Built locally and assigned only when every alpha loaded, so a failed load is
        # retried (and re-raises) on the next call instead of returning a partial blend.
        families = {alpha_id: loader.load(alpha_id, at) for alpha_id in self.alpha_ids}
        self._families.update(families)
        self._hashes.update({alpha_id: loader.code_hash(alpha_id) for alpha_id in self.alpha_ids})
        return self._families

    def _record_timing(self, alpha_id: str, seconds: float) -> None:
        previous = self._timings.get(alpha_id, InlineAlphaTiming(alpha_id, 0, 0.0, 0.0))
        self._timings[alpha_id] = previous.with_bar(seconds)

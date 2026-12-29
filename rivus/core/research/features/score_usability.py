"""Score-side diagnosis of an evaluation with no IC at the gate horizon: separates an
alpha abstention (a persisted rejection) from a window/grid/data fault that must keep
failing. Counts ride with ``ic_evidence_status``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields

import numpy as np
import pandas as pd

from rivus.core.infra.numeric_coerce import to_int
from rivus.core.research.features.alpha.lookback import SINGLE_INSTRUMENT_UNIVERSE


@dataclass(frozen=True)
class ScoreUsability:
    """Per-timestamp usability of a score panel: usable with at least
    ``min_scores_per_row`` finite, non-identical scores (``inf``/NaN missing).
    Single-instrument: finite and the series not constant over time.
    """

    n_score_instruments: int
    n_instruments_with_scores: int
    n_score_rows: int
    n_usable_rows: int
    n_constant_rows: int
    n_sparse_rows: int
    min_scores_per_row: int
    gate_horizon_bars: int
    n_gate_horizon_rows: int
    #: Scored timestamps whose gate-horizon forward returns, across the whole
    #: score universe, are themselves usable (>= min finite, not all identical).
    n_forward_return_rows: int

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> "ScoreUsability":
        """Rebuild from a persisted ``to_dict()`` (the persistence boundary: JSON or
        stored numbers, hence ``int()``). Keys this version does not know (a
        newer writer) are ignored, so reading the counts can never mask the error
        they explain. Every field this version declares is required."""
        return cls(**{f.name: to_int(mapping[f.name]) for f in fields(cls)})

    @property
    def has_usable_scores(self) -> bool:
        return self.n_usable_rows > 0

    @property
    def is_alpha_side(self) -> bool:
        """No usable score row on a panel whose forward returns WERE usable.

        Only then is "no IC" the alpha's outcome: a degenerate return panel is a data fault.
        It cannot catch a harness returning NaN everywhere; campaign-level counts do.
        """
        return not self.has_usable_scores and self.n_forward_return_rows > 0

    def message(self) -> str:
        return (
            f"alpha produced scores for {self.n_instruments_with_scores}/"
            f"{self.n_score_instruments} instruments, {self.n_gate_horizon_rows} timestamps "
            f"usable at the gate horizon ({self.gate_horizon_bars} bars): "
            f"{self.n_usable_rows}/{self.n_score_rows} scored timestamps had >= "
            f"{self.min_scores_per_row} finite non-constant scores "
            f"({self.n_constant_rows} constant, {self.n_sparse_rows} with fewer than "
            f"{self.min_scores_per_row} finite); {self.n_forward_return_rows} had usable "
            "forward returns"
        )

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def _usable_rows(values: np.ndarray, min_scores_per_row: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (usable, constant) boolean row masks for a 2-D score array (NaN = missing)."""
    present = ~np.isnan(values)
    n_present = present.sum(axis=1)
    enough = n_present >= min_scores_per_row
    if min_scores_per_row == SINGLE_INSTRUMENT_UNIVERSE:
        # One instrument: the IC is time-series, so the series must vary ACROSS
        # TIME; a constant series makes every row constant and none usable.
        if np.unique(values[present]).size < 2:
            return np.zeros_like(enough), enough
        return enough, np.zeros_like(enough)
    hi = np.max(np.where(present, values, -np.inf), axis=1)
    lo = np.min(np.where(present, values, np.inf), axis=1)
    constant = enough & (hi == lo)
    return enough & ~constant, constant


def measure_score_usability(
    signal_df: pd.DataFrame,
    fwd_gate: pd.DataFrame,
    *,
    n_score_instruments: int,
    min_scores_per_row: int,
    gate_horizon_bars: int,
) -> ScoreUsability:
    """Count usable score rows, and those that also pair with gate-horizon returns."""
    raw = signal_df.to_numpy(dtype=np.float64)
    scores = np.where(np.isfinite(raw), raw, np.nan)
    usable, constant = _usable_rows(scores, min_scores_per_row)
    fwd = fwd_gate.reindex(index=signal_df.index, columns=signal_df.columns).to_numpy(
        dtype=np.float64
    )
    paired = np.where(~np.isnan(fwd), scores, np.nan)
    gate_usable, _ = _usable_rows(paired, min_scores_per_row)
    # The return side over the WHOLE score universe (fwd_gate's own columns), so
    # an alpha that scored only some instruments cannot hide a live panel.
    universe_fwd = fwd_gate.reindex(index=signal_df.index).to_numpy(dtype=np.float64)
    fwd_usable, _ = _usable_rows(
        np.where(np.isfinite(universe_fwd), universe_fwd, np.nan), min_scores_per_row
    )
    n_present = (~np.isnan(scores)).sum(axis=1)
    return ScoreUsability(
        n_score_instruments=n_score_instruments,
        n_instruments_with_scores=int((~np.isnan(scores)).any(axis=0).sum()),
        n_score_rows=int(scores.shape[0]),
        n_usable_rows=int(usable.sum()),
        n_constant_rows=int(constant.sum()),
        n_sparse_rows=int((n_present < min_scores_per_row).sum()),
        min_scores_per_row=min_scores_per_row,
        gate_horizon_bars=gate_horizon_bars,
        n_gate_horizon_rows=int(gate_usable.sum()),
        n_forward_return_rows=int(fwd_usable.sum()),
    )

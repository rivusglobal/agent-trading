"""FormulaAlphaFamily — evaluate a formula expression as a first-class alpha."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np

from rivus.core.research.features.alpha.family import AlphaDefinition
from rivus.core.research.features.alpha.replay_panel import AlphaReplayPanel
from rivus.core.research.features.bar.utils import bars_to_arrays
from rivus.core.research.features.batch_alpha_family import BatchPanelScores
from rivus.core.research.features.formula.engine import (
    FormulaEngine,
    canonicalize_formula,
    formula_hash,
)
from rivus.core.research.features.formula.panel_hook import PanelEvaluationInput
from rivus.core.research.features.stale_bars import (
    stale_mask,
    stale_name_suffix,
    validate_stale_bars,
)

if TYPE_CHECKING:
    from rivus.core.research.features.alpha.context import AlphaContext

# Panel fields exposed to formulas as `$close`, `$high`, ... . These are the
# fields ``bars_to_arrays`` produces from a Bar history. Public because it is the
# single definition of the formula field namespace: the authoring-time field gate
# and the MCP ``allowed_fields`` payload both derive from it rather than
# re-listing the names.
PANEL_FIELDS: Tuple[str, ...] = (
    "close",
    "high",
    "low",
    "open",
    "volume",
    "quote_volume",
    "base_volume",
    "vwap",
)

_FAMILY_NAME_PREFIX = "formula"
_FEATURE_NAME_PREFIX = "formula_alpha"


class FormulaAlphaFamily:
    """AlphaFamily that scores the full universe from a single formula string.

    Parameters
    ----------
    formula:
        A FormulaEngine expression string.
        Must reference only ``$close``, ``$high``, ``$low``, ``$open``, ``$volume``,
        ``$quote_volume``, ``$base_volume``, ``$vwap`` and registered operators, and must evaluate
        to a 1D ``(n_instruments,)``
        cross-sectional vector. Validated (AST safety + call allowlist) at
        construction time, so an unsafe or malformed formula fails loud on
        ``__init__`` rather than at first ``compute``.
    lookback_bars:
        Number of trailing bars per instrument to assemble into the panel, at
        ``frequency``. Instruments with fewer than this many bars are excluded
        from the panel (they cannot form a stable rolling window). Must cover the
        longest rolling window the formula uses.
    frequency:
        Bar frequency to read, e.g. ``"1h"`` or ``"1d"``. REQUIRED and with no
        default on purpose: this must be the frequency the evaluation run was
        configured for (the worldview's ``bar_frequency``). It was previously
        hardcoded to ``"1h"``, which made every formula alpha on a daily
        worldview score nothing at every timestamp — silently, because the
        context returned an empty bar list rather than raising.
        A default here would reintroduce exactly that failure for any caller that
        forgot to pass it, so there is none.
    description:
        Optional human-readable description carried on the AlphaDefinition.
    stale_bars:
        Opt-in stale-bar guard, off by default (``None``). When set (between 2 and
        ``lookback_bars``), an instrument whose last ``stale_bars`` closes are exactly equal is left
        out of the panel for that evaluation, so a halted feed cannot contribute ranked rounding
        noise (see ``stale_bars.py``). It does not change any operator.
    """

    def __init__(
        self,
        formula: str,
        lookback_bars: int,
        frequency: str,
        description: str = "",
        *,
        stale_bars: int | None = None,
    ) -> None:
        if lookback_bars <= 0:
            raise ValueError(f"lookback_bars must be positive, got {lookback_bars}")
        validate_stale_bars(stale_bars, lookback_bars)
        self._stale_bars = stale_bars
        if not frequency or not frequency.strip():
            raise ValueError(
                "frequency is required and must be the evaluation run's bar_frequency; "
                "it has no default because a wrong-frequency read scores nothing"
            )
        # canonicalize_formula runs the same AST validation as evaluation, so an
        # unsafe/malformed formula raises here at construction time.
        self._canonical = canonicalize_formula(formula)
        self._hash = formula_hash(formula)
        self._formula = formula
        self._lookback_bars = lookback_bars
        self._frequency = frequency
        self._engine = FormulaEngine()
        suffix = stale_name_suffix(stale_bars)
        self._feature_name = f"{_FEATURE_NAME_PREFIX}_{self._hash}{suffix}"
        self._family_name = f"{_FAMILY_NAME_PREFIX}_{self._hash}{suffix}"
        self._description = description or f"formula alpha: {self._canonical}"

    @property
    def formula(self) -> str:
        """The original formula string as provided."""
        return self._formula

    @property
    def canonical_formula(self) -> str:
        """Canonical (whitespace/format-normalized) form of the formula."""
        return self._canonical

    @property
    def formula_hash(self) -> str:
        """Stable hex hash of the canonical formula — dedup key."""
        return self._hash

    @property
    def stale_bars(self) -> int | None:
        """The stale-bar guard window, or ``None`` when the guard is off."""
        return self._stale_bars

    @property
    def frequency(self) -> str:
        """The bar frequency this family was constructed for; provenance only, not an input to
        the read.
        """
        return self._frequency

    @property
    def family_name(self) -> str:
        return self._family_name

    @property
    def feature_definitions(self) -> Tuple[AlphaDefinition, ...]:
        return (
            AlphaDefinition(
                name=self._feature_name,
                family=self._family_name,
                description=self._description,
                lookback_bars=self._lookback_bars,
            ),
        )

    def compute(self, context: "AlphaContext") -> Dict[str, Dict[str, float]]:
        """Score every eligible instrument in the universe for the current bar."""
        panel_instruments = []
        field_rows: Dict[str, list] = {field: [] for field in PANEL_FIELDS}
        for inst in context.instruments:
            # get_bars reads whatever frequency the context was
            # actually provisioned with -- self._frequency is retained as
            # declared metadata (the .frequency property) but no longer
            # participates in the read, so it cannot disagree with it either.
            bars = context.get_bars(inst, lookback=self._lookback_bars)
            if len(bars) < self._lookback_bars:
                continue
            arr = bars_to_arrays(bars)
            panel_instruments.append(inst)
            field_rows["close"].append(arr.closes)
            field_rows["high"].append(arr.highs)
            field_rows["low"].append(arr.lows)
            field_rows["open"].append(arr.opens)
            field_rows["volume"].append(arr.volumes)
            field_rows["quote_volume"].append(arr.quote_volumes)
            field_rows["base_volume"].append(arr.base_volumes)
            field_rows["vwap"].append(arr.vwaps)

        if not panel_instruments:
            return {}

        return self._score(panel_instruments, {f: np.vstack(r) for f, r in field_rows.items()})

    def _stale_eval_mask(
        self, close_full: np.ndarray, eval_positions: np.ndarray, stale_bars: int
    ) -> np.ndarray:
        """Vectorized ``stale_mask`` at ``eval_positions``; bit-identical per timestamp."""
        n_scored, n_max = close_full.shape
        if n_scored == 0 or n_max < stale_bars:
            return np.zeros(eval_positions.shape, dtype=bool)
        stale_full = np.zeros((n_scored, n_max), dtype=bool)
        windows = np.lib.stride_tricks.sliding_window_view(close_full, stale_bars, axis=1)
        n_win = windows.shape[1]
        block = max(1, (32 * 1024 * 1024) // (n_scored * stale_bars))
        for s in range(0, n_win, block):
            e = min(s + block, n_win)
            chunk = windows[:, s:e]
            stale_full[:, stale_bars - 1 + s : stale_bars - 1 + e] = np.all(
                chunk == chunk[:, :, :1], axis=-1
            )
        inst_idx = np.arange(n_scored, dtype=np.intp)[:, None]
        return stale_full[inst_idx, eval_positions]

    def _compute_batch_panel(
        self, panel: AlphaReplayPanel, timestamp_indices: Sequence[int]
    ) -> Optional[BatchPanelScores]:
        """Batch panel evaluation over ``panel``; returns ``None`` to fall back."""
        if type(self).compute is not FormulaAlphaFamily.compute:
            raise TypeError(
                f"{type(self).__name__} overrides compute() but inherits compute_batch(), "
                "which would bypass the override; override compute_batch() as well"
            )
        if panel.lookback != self._lookback_bars:
            raise ValueError(
                f"panel lookback {panel.lookback} != family lookback_bars {self._lookback_bars}"
            )
        scored_rows = np.flatnonzero(panel.scored)
        scored_instruments = tuple(panel.instruments[int(r)] for r in scored_rows)
        n_req = len(timestamp_indices)
        if scored_rows.size == 0 or n_req == 0:
            return BatchPanelScores(
                feature_name=self._feature_name,
                instruments=scored_instruments,
                scores=np.full((scored_rows.size, n_req), np.nan, dtype=np.float64),
                live_mask=np.zeros((scored_rows.size, n_req), dtype=bool),
            )

        ts_idx = np.asarray(timestamp_indices, dtype=np.intp)
        all_scored = bool(scored_rows.size == len(panel.instruments))
        eligible = (
            panel.trail_len[:, ts_idx] >= self._lookback_bars
            if all_scored
            else panel.trail_len[np.ix_(scored_rows, ts_idx)] >= self._lookback_bars
        )
        eval_positions = (
            panel.positions[:, ts_idx]
            if all_scored
            else panel.positions[np.ix_(scored_rows, ts_idx)]
        )
        field_index = {f: panel.field_names.index(f) for f in PANEL_FIELDS}
        if self._stale_bars is not None:
            close_idx = field_index["close"]
            close_full = panel.data[close_idx] if all_scored else panel.data[close_idx, scored_rows]
            live = eligible & ~self._stale_eval_mask(close_full, eval_positions, self._stale_bars)
        else:
            live = eligible

        active_cols = np.flatnonzero(live.any(axis=0))
        if active_cols.size == 0:
            return BatchPanelScores(
                feature_name=self._feature_name,
                instruments=scored_instruments,
                scores=np.full((scored_rows.size, n_req), np.nan, dtype=np.float64),
                live_mask=live,
            )

        field_arrays = {
            f: (panel.data[k] if all_scored else panel.data[k, scored_rows])
            for f, k in field_index.items()
        }
        panel_input = PanelEvaluationInput(
            field_arrays=field_arrays,
            eval_positions=eval_positions[:, active_cols],
            live_eligible=live[:, active_cols],
            lookback=self._lookback_bars,
        )
        active_scores = self._engine.evaluate_panel(self._formula, panel_input)
        if active_scores is None:
            return None
        full_scores = np.full((scored_rows.size, n_req), np.nan, dtype=np.float64)
        full_scores[:, active_cols] = active_scores
        return BatchPanelScores(
            feature_name=self._feature_name,
            instruments=scored_instruments,
            scores=full_scores,
            live_mask=live,
        )

    def compute_batch_scores(
        self, panel: AlphaReplayPanel, timestamp_indices: Sequence[int]
    ) -> Optional[BatchPanelScores]:
        """Array-native form of :meth:`compute_batch` (``PanelBatchAlphaFamily``)."""
        if type(self).compute_batch is not FormulaAlphaFamily.compute_batch:
            return None
        return self._compute_batch_panel(panel, timestamp_indices)

    def compute_batch(
        self, panel: AlphaReplayPanel, timestamp_indices: Sequence[int]
    ) -> Dict[datetime, Dict[str, Dict[str, float]]]:
        """Batch form of :meth:`compute` (``BatchAlphaFamily``): same windows, same engine call."""
        batch = self._compute_batch_panel(panel, timestamp_indices)
        if batch is not None:
            out: Dict[datetime, Dict[str, Dict[str, float]]] = {}
            feat = batch.feature_name
            instruments = batch.instruments
            scores = batch.scores
            live_mask = batch.live_mask
            for col_idx, ts_j in enumerate(timestamp_indices):
                live_rows = np.flatnonzero(live_mask[:, col_idx])
                if live_rows.size == 0:
                    out[panel.timestamps[ts_j]] = {}
                else:
                    col_vals = scores[live_rows, col_idx]
                    out[panel.timestamps[ts_j]] = {
                        instruments[int(r)]: {feat: float(v)}
                        for r, v in zip(live_rows, col_vals.tolist(), strict=True)
                    }
            return out

        field_index = [panel.field_names.index(f) for f in PANEL_FIELDS]
        eligible = (panel.trail_len >= self._lookback_bars) & panel.scored[:, None]
        out = {}
        for j in timestamp_indices:
            rows = np.flatnonzero(eligible[:, j])
            if rows.size == 0:
                out[panel.timestamps[j]] = {}
                continue
            windows = panel.windows(j, rows)
            out[panel.timestamps[j]] = self._score(
                [panel.instruments[r] for r in rows],
                {f: windows[k] for f, k in zip(PANEL_FIELDS, field_index, strict=False)},
            )
        return out

    def _score(
        self, panel_instruments: List[str], data_dict: Dict[str, np.ndarray]
    ) -> Dict[str, Dict[str, float]]:
        if self._stale_bars is not None:
            live = ~stale_mask(data_dict["close"], self._stale_bars)
            panel_instruments = [
                inst for inst, keep in zip(panel_instruments, live, strict=False) if keep
            ]
            if not panel_instruments:
                return {}
            data_dict = {field: values[live] for field, values in data_dict.items()}
        scores = self._engine.evaluate(self._formula, data_dict)
        if scores.shape != (len(panel_instruments),):
            raise ValueError(
                f"Formula {self._formula!r} produced shape {scores.shape!r}; "
                f"expected ({len(panel_instruments)},) — one score per panel instrument"
            )

        # +-inf is a MISSING score (see FieldFormulaAlphaFamily.compute).
        scores = np.where(np.isfinite(scores), scores, np.nan)
        return {
            inst: {self._feature_name: float(scores[i])} for i, inst in enumerate(panel_instruments)
        }

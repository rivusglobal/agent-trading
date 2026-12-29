"""FieldFormulaAlphaFamily: FormulaEngine alpha over DataContext (the legacy
``formula.alpha_family`` can only read bar fields).

Only instruments with a full NaN-free window for EVERY referenced field enter the
panel; alignment and grid come from the store and ``DataContext.bar_grid``. The
formula must yield a 1D cross-section.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from rivus.core.market_data.fields.data_context import (
    DataContext,
    active_covered,
    read_field_or_none,
)
from rivus.core.research.features.family.context_kind import FamilyContextKind
from rivus.core.research.features.formula.engine import (
    FormulaEngine,
    canonicalize_formula,
    formula_field_names,
    formula_hash,
)
from rivus.core.research.features.stale_bars import (
    stale_mask,
    stale_name_suffix,
    validate_stale_bars,
)

_FAMILY_NAME_PREFIX = "field_formula"
_FEATURE_NAME_PREFIX = "field_formula_alpha"
_CLOSE_FIELD = "close"


def referenced_fields(formula: str) -> Tuple[str, ...]:
    """Return the distinct ``field("name")`` names in ``formula``, in first-seen order."""
    return formula_field_names(formula)


class FieldFormulaAlphaFamily:
    """AlphaFamily that scores the active universe from a formula over fields.

    Parameters
    ----------
    formula:
        A FormulaEngine expression referencing ``field("<field_name>")`` calls (built-in
        or external) and registered operators, evaluating to a 1D
        ``(n_instruments,)`` cross-sectional vector. Validated (AST safety + call
        allowlist) at construction time, so an unsafe or malformed formula fails
        loud on ``__init__``.
    lookback:
        Number of trailing grid slots per referenced field to assemble into the
        panel. Must cover the longest rolling window the formula uses.
    description:
        Optional human-readable description carried on the family.
    stale_bars:
        Opt-in stale-bar guard, off by default (``None``). When set (between 2 and ``lookback``),
        an instrument whose last ``stale_bars`` ``$close`` values are exactly equal is left out of
        the panel, exactly as an uncovered instrument is, so a halted feed cannot contribute ranked
        rounding noise (see ``stale_bars.py``). It reads ``$close`` whether or not the formula does.
    """

    context_kind = FamilyContextKind.DATA_CONTEXT

    def __init__(
        self,
        formula: str,
        lookback: int,
        description: str = "",
        *,
        stale_bars: int | None = None,
    ) -> None:
        if lookback <= 0:
            raise ValueError(f"lookback must be positive, got {lookback}")
        validate_stale_bars(stale_bars, lookback)
        self._stale_bars = stale_bars
        # canonicalize_formula runs the same AST validation as evaluation, so an
        # unsafe/malformed formula raises here at construction time.
        self._canonical = canonicalize_formula(formula)
        self._hash = formula_hash(formula)
        self._formula = formula
        self._lookback = lookback
        self._fields: Tuple[str, ...] = referenced_fields(formula)
        if not self._fields:
            raise ValueError(f"Formula {formula!r} references no $fields")
        self._engine = FormulaEngine()
        suffix = stale_name_suffix(stale_bars)
        self._feature_name = f"{_FEATURE_NAME_PREFIX}_{self._hash}{suffix}"
        self._family_name = f"{_FAMILY_NAME_PREFIX}_{self._hash}{suffix}"
        self._description = description or f"field formula alpha: {self._canonical}"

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
    def referenced_field_names(self) -> Tuple[str, ...]:
        """The distinct ``$field`` names the formula resolves, in first-seen order."""
        return self._fields

    @property
    def stale_bars(self) -> int | None:
        """The stale-bar guard window, or ``None`` when the guard is off."""
        return self._stale_bars

    def required_lookback_bars(self) -> int:
        """Grid slots of history per field before the first valid score."""
        return self._lookback

    @property
    def family_name(self) -> str:
        return self._family_name

    @property
    def feature_name(self) -> str:
        """The single feature name this family emits."""
        return self._feature_name

    def compute(self, ctx: DataContext) -> Dict[str, Dict[str, float]]:
        """Score every eligible instrument at the context clock; empty dict when none has full
        windows.
        """
        panel_instruments: List[str] = []
        field_rows: Dict[str, List[List[float]]] = {name: [] for name in self._fields}
        for instrument_id in active_covered(ctx, self._fields[0], self._lookback):
            windows = self._instrument_windows(ctx, instrument_id)
            if windows is None:
                continue
            panel_instruments.append(instrument_id)
            for name, window in windows.items():
                field_rows[name].append(window)

        if not panel_instruments:
            return {}

        data_dict = {name: np.asarray(rows, dtype=np.float64) for name, rows in field_rows.items()}
        scores = self._engine.evaluate(self._formula, data_dict)
        if scores.shape != (len(panel_instruments),):
            raise ValueError(
                f"Formula {self._formula!r} produced shape {scores.shape!r}; "
                f"expected ({len(panel_instruments)},) — one score per panel instrument"
            )

        # +-inf (an unguarded division over a zero-volume bar) is a MISSING score,
        # never a value: as a value it ranks first in any top-N / rank IC.
        scores = np.where(np.isfinite(scores), scores, np.nan)
        result: Dict[str, Dict[str, float]] = {}
        for i, instrument_id in enumerate(panel_instruments):
            result[instrument_id] = {self._feature_name: float(scores[i])}
        return result

    def _instrument_windows(
        self, ctx: DataContext, instrument_id: str
    ) -> Dict[str, List[float]] | None:
        """Per-field ``lookback`` windows, or ``None`` when uncovered or not warmed up. An
        unregistered field raises ``UnknownFieldError``.
        """
        windows: Dict[str, List[float]] = {}
        for name in self._fields:
            window = read_field_or_none(ctx, instrument_id, name, self._lookback)
            if window is None:
                return None
            if any(math.isnan(v) for v in window):
                ctx.record_partial_field_coverage_skip(
                    field_name=name,
                    instrument_id=instrument_id,
                    lookback=self._lookback,
                    grid=ctx.bar_grid.bar_frequency.value,
                )
                return None
            windows[name] = window
        if self._stale_bars is not None and self._is_stale(ctx, instrument_id, self._stale_bars):
            return None
        return windows

    def _is_stale(self, ctx: DataContext, instrument_id: str, stale_bars: int) -> bool:
        """Whether the instrument's last ``stale_bars`` closes are exactly equal.

        An instrument whose close cannot be read cannot be shown live, so it counts as stale (it
        is left out of the panel like any uncovered instrument).
        """
        closes = read_field_or_none(ctx, instrument_id, _CLOSE_FIELD, stale_bars)
        if closes is None:
            return True
        return bool(stale_mask(np.asarray([closes], dtype=np.float64), stale_bars)[0])

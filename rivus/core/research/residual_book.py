"""Mechanical-book residual trading metrics.

These names are the gate-facing aliases of the BRAIN sim at the
declared horizon. They are opt-in: not in default measure, not in
``DEFAULT_ALPHA_CRITERIA``. A worldview adds them to ``measure`` / rules.
"""

from __future__ import annotations

from typing import Mapping

# Gate-horizon flatten of ``sim_by_horizon[h]`` (mechanical book, not IC residual).
RESIDUAL_PNL_FIELD: str = "residual_pnl"
RESIDUAL_SHARPE_FIELD: str = "residual_sharpe"
TURNOVER_FIELD: str = "turnover"
MAX_DRAWDOWN_FIELD: str = "max_drawdown"

RESIDUAL_BOOK_IS_FIELDS: tuple[str, ...] = (
    RESIDUAL_PNL_FIELD,
    RESIDUAL_SHARPE_FIELD,
    TURNOVER_FIELD,
    MAX_DRAWDOWN_FIELD,
)
RESIDUAL_BOOK_OOS_FIELDS: tuple[str, ...] = (
    "oos_residual_pnl",
    "oos_residual_sharpe",
    "oos_turnover",
    "oos_max_drawdown",
)
RESIDUAL_BOOK_FIELDS: frozenset[str] = frozenset(
    (*RESIDUAL_BOOK_IS_FIELDS, *RESIDUAL_BOOK_OOS_FIELDS)
)

# sim_* key -> residual-book gate field (same numeric value, gate-facing name).
SIM_TO_RESIDUAL_BOOK: dict[str, str] = {
    "sim_mean_period_return": RESIDUAL_PNL_FIELD,
    "sim_sharpe": RESIDUAL_SHARPE_FIELD,
    "sim_turnover": TURNOVER_FIELD,
    "sim_max_drawdown": MAX_DRAWDOWN_FIELD,
}

RESIDUAL_BOOK_OOS_SWAP: dict[str, str] = {
    RESIDUAL_PNL_FIELD: "oos_residual_pnl",
    RESIDUAL_SHARPE_FIELD: "oos_residual_sharpe",
    TURNOVER_FIELD: "oos_turnover",
    MAX_DRAWDOWN_FIELD: "oos_max_drawdown",
}


def flatten_sim_block_to_residual_book(block: Mapping[str, object] | None) -> dict[str, object]:
    """Map one horizon's sim dict onto residual-book gate fields.

    Missing sim keys stay absent (``None``), never 0.0 — absence is not a pass.
    """
    source = block if isinstance(block, Mapping) else {}
    return {gate_name: source.get(sim_name) for sim_name, gate_name in SIM_TO_RESIDUAL_BOOK.items()}


def sim_block_for_horizon(sim_by_horizon: object, horizon_bars: int) -> Mapping[str, object]:
    """Pick the declared-horizon sim block; keys may be int or str after JSON."""
    if not isinstance(sim_by_horizon, Mapping):
        return {}
    block = sim_by_horizon.get(horizon_bars)
    if isinstance(block, Mapping):
        return block
    block = sim_by_horizon.get(str(horizon_bars))
    if isinstance(block, Mapping):
        return block
    return {}

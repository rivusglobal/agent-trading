"""Corrected calculation faults, and whether the stored scores of one formula may carry them.

No fault found never means that the scores are right: equal prices, volumes of zero, equal values
that the cut of a z-score makes, and groups with one member are not looked for.
"""

from __future__ import annotations

import ast
import functools
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np

from rivus.core.market_data.fields.constant import BUILTIN_BAR_FIELD_NAMES
from rivus.core.research.analysis.errors import FormulaNotCheckableError
from rivus.core.research.features.formula.engine import (
    FormulaEngine,
    canonicalize_formula,
    formula_field_names,
    substitute_fields,
)
from rivus.core.research.features.ops import GLOBAL_OPS, rank_s, zscore_s

_FEWEST_INSTRUMENTS: Final = 8
# A value cut at the 1% quantile repeats only from here on.
_FEWEST_THAT_SHOW_TIES: Final = 102
_MOST_INSTRUMENTS: Final = 128
_MOST_LABELS: Final = 64
# Lookback and formula come from stored code: they must not decide how long the check takes.
_MAX_LOOKBACK_BARS: Final = 5_000
_MAX_CELLS_TIMES_CALLS: Final = 160_000
_MAX_CELLS_TIMES_NODES: Final = 4_000_000
# These differ between instruments. The first ones move with the price; a report or a share count
# keeps its value for many bars, so its change from one bar to the next is mostly zero.
_PRICED_FIELDS: Final = frozenset(
    {
        "ashare_float_market_cap",
        "ashare_pb",
        "ashare_pe_ttm",
        "ashare_turnover_rate_f",
        "index_price",
        "iv_25c_30d",
        "iv_25p_30d",
        "iv_atm_30d",
        "iv_atm_60d",
        "iv_butterfly_30d",
        "open_interest_usd",
    }
)
_VOLUME_FIELDS: Final = frozenset({"base_volume", "quote_volume", "trade_count", "volume"})
_REPORTED_FIELDS: Final = frozenset(
    {
        "ashare_cash",
        "ashare_current_assets",
        "ashare_current_liabilities",
        "ashare_float_shares",
        "ashare_margin_balance",
        "ashare_net_income",
        "ashare_net_income_parent",
        "ashare_northbound_hold_shares",
        "ashare_operating_cash_flow",
        "ashare_operating_profit",
        "ashare_parent_equity",
        "ashare_revenue",
        "ashare_total_assets",
        "ashare_total_liabilities",
        "book_value_ps",
        "cfo_ps",
        "roe",
        "sales_ps",
        "shares_outstanding",
        "short_interest_shares",
        "tiingo_assets_current",
        "tiingo_cash_and_equivalents",
        "tiingo_ebit",
        "tiingo_ebitda",
        "tiingo_equity",
        "tiingo_gross_profit",
        "tiingo_liabilities_current",
        "tiingo_net_income",
        "tiingo_operating_income",
        "tiingo_revenue",
        "tiingo_total_assets",
        "tiingo_total_liabilities",
        "xbrl_book_value_ps",
        "xbrl_cfo_ps",
        "xbrl_roe",
        "xbrl_sales_ps",
        "xbrl_shares_outstanding",
    }
)
_BARS_BETWEEN_REPORTS: Final = 60
_GROUPED_OPERATORS: Final = ("cross_sectional_rank", "cross_sectional_zscore")
_PLAIN_INDEX: Final = re.compile(r"[-\d:, ]*")
_EVALUATION_ERRORS: Final = (
    ArithmeticError,
    AttributeError,
    LookupError,
    MemoryError,
    NameError,
    RecursionError,
    SyntaxError,
    TypeError,
    ValueError,
)


@dataclass(frozen=True)
class CalculationFault:
    """``explanation`` is read by the owner of the signal, who may be no engineer."""

    name: str
    corrected_in: int
    affects: Callable[[str, int], bool]
    explanation: str


def _affordable_instruments(nodes: list[ast.AST], lookback_bars: int) -> int:
    """As many as the bounded work allows, and none for an index that may add an axis:
    ``x[:, :, None] * x[0]`` squares the size of a panel; a slice or a number cannot."""
    if lookback_bars > _MAX_LOOKBACK_BARS:
        raise ValueError("the lookback is too long to check")
    calls = sum(type(node) is ast.Call for node in nodes)
    instruments = min(
        _MOST_INSTRUMENTS,
        _MAX_CELLS_TIMES_CALLS // (lookback_bars * max(1, calls)),
        _MAX_CELLS_TIMES_NODES // (lookback_bars * len(nodes)),
    )
    if instruments < _FEWEST_INSTRUMENTS:
        raise ValueError("the formula is too large to check")
    for node in nodes:
        if type(node) is ast.Subscript and not _PLAIN_INDEX.fullmatch(
            ast.unparse(node.slice).strip("()")
        ):
            raise ValueError("an index may add an axis")
    return instruments


def _random_field(rng: np.random.Generator, name: str, shape: tuple[int, int]) -> np.ndarray:
    """Any field not known to differ, such as a label or a funding rate, may repeat a value.

    Prices and volumes are spread as widely as real ones, so that a limit in a formula, such as a
    price below 5, cuts some of them.
    """
    if name in _VOLUME_FIELDS:
        return 10 ** rng.uniform(3.0, 9.0, shape)
    if name in BUILTIN_BAR_FIELD_NAMES or name in _PRICED_FIELDS:
        return 10 ** rng.uniform(0.0, 3.0, shape)
    if name in _REPORTED_FIELDS:
        reports = rng.uniform(1.0, 2.0, (shape[0], shape[1] // _BARS_BETWEEN_REPORTS + 1))
        return np.repeat(reports, _BARS_BETWEEN_REPORTS, axis=1)[:, -shape[1] :]
    return rng.integers(1, 5, shape).astype(np.float64)


def _with_few_labels(operator: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
    """The operator works label by label, so the number of labels decides how long it takes."""

    @functools.wraps(operator)
    def checked(
        x: np.ndarray, group: np.ndarray | None = None, *args: float, **options: float
    ) -> np.ndarray:
        if group is not None and np.unique(group).size > _MOST_LABELS:
            raise ValueError("too many labels to check")
        return operator(x, group, *args, **options)

    return checked


def _evaluate_with(
    formula: str, lookback_bars: int, operator: str, probe: Callable[..., np.ndarray]
) -> int:
    """Runs ``formula`` once on random numbers with ``probe`` in the place of ``operator``: only
    that shows what reaches the operator. Returns the number of instruments, 0 without a run.
    """
    try:
        canonical = canonicalize_formula(formula)
        nodes = list(ast.walk(ast.parse(substitute_fields(canonical, r"field_\1"), mode="eval")))
        if not any(type(node) is ast.Name and node.id == operator for node in nodes):
            return 0
        rng = np.random.default_rng(0)
        shape = (_affordable_instruments(nodes, lookback_bars), lookback_bars)
        panel = {name: _random_field(rng, name, shape) for name in formula_field_names(canonical)}
        operators = {**GLOBAL_OPS, operator: probe}
        grouped = {name: _with_few_labels(operators[name]) for name in _GROUPED_OPERATORS}
        FormulaEngine({**operators, **grouped}).evaluate(canonical, panel)
        return shape[0]
    except _EVALUATION_ERRORS:
        # The cause may quote the formula, which must not reach a log.
        raise FormulaNotCheckableError("the formula could not be checked") from None


def _mixes_bars_in_groups(formula: str, lookback_bars: int) -> bool:
    """Whether a grouped z-score gets values and labels of several bars at once."""
    found = False

    def zscore(x: np.ndarray, group: np.ndarray | None = None, clip: float = 3.0) -> np.ndarray:
        nonlocal found
        found = found or (
            group is not None and np.ndim(group) == 2 and np.ndim(x) == 2 and x.shape[1] > 1
        )
        return zscore_s(x, clip=clip)

    _evaluate_with(formula, lookback_bars, "cross_sectional_zscore", zscore)
    return found


def _ranks_equal_values(formula: str, lookback_bars: int) -> bool:
    """Whether a rank gets two equal values of one bar and group."""
    found = False

    def rank(x: np.ndarray, group: np.ndarray | None = None) -> np.ndarray:
        nonlocal found
        out = rank_s(x, group)
        ranks = out.reshape(len(out), -1)
        labels = np.zeros_like(ranks)
        if group is not None and np.ndim(group):
            labels += group.reshape(len(group), -1)
        order = np.lexsort((ranks, labels), axis=0)
        same = [np.diff(np.take_along_axis(a, order, axis=0), axis=0) == 0 for a in (ranks, labels)]
        found = found or bool((same[0] & same[1]).any())
        return out

    instruments = _evaluate_with(formula, lookback_bars, "cross_sectional_rank", rank)
    if not found and 0 < instruments < _FEWEST_THAT_SHOW_TIES:
        raise FormulaNotCheckableError("too few instruments to show equal values")
    return found


CALCULATION_FAULTS: Final[tuple[CalculationFault, ...]] = (
    CalculationFault(
        name="grouped_zscore_mixed_bars",
        corrected_in=1,
        affects=_mixes_bars_in_groups,
        explanation=(
            "The formula compares each instrument with its group, for example its sector. "
            "We mixed values from different times in that comparison, although only values "
            "from the same time belong together."
        ),
    ),
    CalculationFault(
        name="equal_values_ranked_by_position",
        corrected_in=2,
        affects=_ranks_equal_values,
        explanation=(
            "The formula ranks the instruments, and several of them can have the same value. We "
            "ordered equal values by their place in the list, although they belong on the same "
            "rank."
        ),
    ),
)


def calculation_faults(
    formula: str, lookback_bars: int, calculation_rules: int
) -> tuple[CalculationFault, ...]:
    """The faults that scores made with ``calculation_rules`` may carry for ``formula``. A fault
    that was found is named even if another one could not be checked."""
    found: list[CalculationFault] = []
    refusal: FormulaNotCheckableError | None = None
    for fault in CALCULATION_FAULTS:
        if calculation_rules >= fault.corrected_in:
            continue
        try:
            if fault.affects(formula, lookback_bars):
                found.append(fault)
        except FormulaNotCheckableError as error:
            refusal = error
    if refusal is not None and not found:
        raise refusal
    return tuple(found)

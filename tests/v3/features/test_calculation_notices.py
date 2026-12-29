"""Which stored signals may carry a corrected calculation fault."""

from __future__ import annotations

import json
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.infra.storage.alpha_identity import OwnerSegment
from rivus.core.research.analysis import signal_store
from rivus.core.research.analysis.calculation_notices import (
    CALCULATION_FAULTS,
    calculation_faults,
)
from rivus.core.research.analysis.constant import CALCULATION_RULES
from rivus.core.research.analysis.errors import FormulaNotCheckableError
from rivus.core.research.analysis.signal_row_key import SignalRowKey
from rivus.core.research.features.field.chunked_panel import ChunkedPanel
from rivus.core.research.features.formula.engine import FormulaEngine
from rivus.core.research.features.signal_definition import SignalDefinition

_WRONG = "time_series_mean(cross_sectional_zscore(field('close'), field('sic_sector')), 5)"
_OWNER = OwnerSegment.from_user_id("u1")


@pytest.mark.parametrize(
    ("formula", "lookback", "affected"),
    [
        (_WRONG, 5, True),
        ("lag(zscore_s($close, group=$sic_sector), 0)", 5, True),
        ("cross_sectional_zscore(field('close'), field('sic_sector'), 3.0)[:, -1]", 5, True),
        (f"{_WRONG} + time_series_mean(cross_sectional_zscore(field('close')), 5)", 5, True),
        ("cross_sectional_zscore(lag(field('close'), 0), lag(field('sic_sector'), 0))", 5, False),
        ("cross_sectional_zscore(field('close'), lag(field('sic_sector'), 0))[:, -1]", 5, False),
        ("cross_sectional_zscore(field('close'), None, 3.0)[:, -1]", 5, False),
        (_WRONG.replace(", 5)", ", 1)"), 1, False),
        ("time_series_mean(cross_sectional_zscore(field('close')), 5)", 5, False),
        ("time_series_mean(indneutralize(field('close'), field('sic_sector')), 5)", 5, False),
        ("time_series_mean(field('close'), 5)", 5, False),
    ],
)
def test_only_a_formula_that_uses_the_wrong_calculation_is_named(
    formula: str, lookback: int, affected: bool
) -> None:
    names = [fault.name for fault in calculation_faults(formula, lookback, 0)]
    assert names == (["grouped_zscore_mixed_bars"] if affected else [])


_MOMENTUM = "field('close')[:, -1] - field('close')[:, 0]"


@pytest.mark.parametrize(
    ("formula", "affected"),
    [
        (f"cross_sectional_rank(np.sign({_MOMENTUM}))", True),
        (
            f"cross_sectional_rank(np.sign({_MOMENTUM})) + cross_sectional_rank({_MOMENTUM})",
            True,
        ),
        ("cross_sectional_rank(time_series_argmax(field('close'), 5))", True),
        ("cross_sectional_rank(cross_sectional_winsorize(lag(field('close'), 0)))", True),
        ("time_series_mean(rank_s(field('funding_rate')), 5)", True),
        ("cross_sectional_rank(np.sign(lag(field('close'), 1) - 1.5), field('sic')[:, -1])", True),
        ("cross_sectional_rank(np.sign(field('tiingo_net_income')[:, -1] - 1.5))", True),
        (
            "cross_sectional_rank(np.where(field('close')[:, -1] < 5, np.nan, "
            f"np.sign({_MOMENTUM})))",
            True,
        ),
        (f"cross_sectional_rank(np.where(field('volume')[:, -1] > 5e5, 0, {_MOMENTUM}))", True),
        ("cross_sectional_rank(np.minimum(field('close')[:, -1], 50))", True),
        ("cross_sectional_rank(field('open_interest_usd')[:, -1])", False),
        ("cross_sectional_rank(field('iv_atm_30d')[:, -1])", False),
        ("cross_sectional_rank(field('short_interest_shares')[:, -1])", False),
        ("cross_sectional_rank(field('ashare_float_market_cap')[:, -1])", False),
        ("cross_sectional_rank(-lag(field('ashare_pe_ttm'), 0))", False),
        ("cross_sectional_rank(lag(field('xbrl_shares_outstanding'), 0))", False),
        (f"cross_sectional_rank({_MOMENTUM})", False),
        (f"cross_sectional_rank({_MOMENTUM}, field('sic')[:, -1])", False),
        ("cross_sectional_rank(lag(field('funding_rate'), 0) * lag(field('close'), 0))", False),
        (f"cross_sectional_rank_panel(np.sign({_MOMENTUM}))", False),
        (f"np.sign({_MOMENTUM})", False),
    ],
)
def test_a_rank_is_named_only_when_equal_values_can_reach_it(formula: str, affected: bool) -> None:
    names = [fault.name for fault in calculation_faults(formula, 5, 1)]
    assert names == (["equal_values_ranked_by_position"] if affected else [])


@pytest.mark.parametrize(("lookback", "affected"), [(5, True), (252, False)])
def test_a_share_count_stays_for_days_and_changes_in_a_year(lookback: int, affected: bool) -> None:
    shares = "field('shares_outstanding')"
    formula = f"cross_sectional_rank({shares}[:, -1] / {shares}[:, 0] - 1)"
    assert bool(calculation_faults(formula, lookback, 1)) is affected


def test_no_equal_values_among_few_instruments_is_no_answer() -> None:
    """A cut at the 1% quantile makes equal values only among 102 instruments or more."""
    cut = "cross_sectional_rank(cross_sectional_winsorize(lag(field('close'), 0)))"
    assert len(calculation_faults(cut, 500, 1)) == 1
    with pytest.raises(FormulaNotCheckableError):
        calculation_faults(cut, 1000, 1)
    # What was found is named, even if the rank beside it could not be checked.
    names = [fault.name for fault in calculation_faults(f"{_WRONG} + {cut}", 1000, 0)]
    assert names == ["grouped_zscore_mixed_bars"]


def test_the_longest_lookback_that_is_checked() -> None:
    formula = "cross_sectional_zscore(field('close'), field('sic_sector'))[:, -1]"
    assert len(calculation_faults(formula, 5000, 0)) == 1
    with pytest.raises(FormulaNotCheckableError):
        calculation_faults(formula, 5001, 0)


@pytest.mark.parametrize("operator", ["cross_sectional_rank", "cross_sectional_zscore"])
def test_a_group_with_a_label_for_each_value_is_refused(operator: str) -> None:
    formula = f"{operator}(field('close'), field('open'))[:, -1] + cross_sectional_rank({{}})"
    with pytest.raises(FormulaNotCheckableError):
        calculation_faults(formula.format("np.sign(field('close')[:, -1])"), 5, 1)


def test_a_grouped_zscore_of_two_bars_is_that_of_each_bar() -> None:
    formula = "cross_sectional_zscore(field('close'), field('sic_sector'))"
    panel = {
        "close": np.array([[1.0, 50.0], [2.0, 10.0], [4.0, 30.0], [9.0, 20.0]]),
        "sic_sector": np.array([[1.0, 1.0], [1.0, 2.0], [2.0, 1.0], [2.0, 2.0]]),
    }
    for bar in (0, 1):
        both = FormulaEngine().evaluate(f"{formula}[:, {bar}]", panel)
        alone = {name: values[:, [bar]] for name, values in panel.items()}
        np.testing.assert_allclose(both, FormulaEngine().evaluate(f"{formula}[:, 0]", alone))
    np.testing.assert_allclose(both, [1.0, -1.0, -1.0, 1.0], rtol=1e-6)


def test_scores_of_the_current_rules_carry_no_known_fault() -> None:
    assert calculation_faults(_WRONG, 5, CALCULATION_RULES) == ()
    assert calculation_faults(_WRONG, 5, 1) == ()
    assert calculation_faults(f"cross_sectional_rank(np.sign({_MOMENTUM}))", 5, 2) == ()
    assert max(fault.corrected_in for fault in CALCULATION_FAULTS) == CALCULATION_RULES


def test_a_formula_that_does_not_run_is_an_error_without_its_text() -> None:
    with pytest.raises(FormulaNotCheckableError) as caught:
        calculation_faults("cross_sectional_zscore(field('my_secret')[:, 5000])", 5, 0)
    assert "my_secret" not in str(caught.value)
    assert caught.value.__suppress_context__ and caught.value.__cause__ is None


@pytest.mark.parametrize(
    ("formula", "lookback"),
    [
        (_WRONG, 10**9),
        ("field('cross_sectional_zscore')[:, -1] + cross_sectional_zscore", 10**6),
        (_WRONG.replace("field('close')", "(field('close')[:, :, None] * field('open')[0])"), 2000),
        (_WRONG.replace("field('close')", "field('close')[:, :, 1 < 2]"), 2000),
        (
            _WRONG.replace("field('close')", "(field('close')[:, :, not 0] * field('open')[0])"),
            2000,
        ),
        (
            _WRONG.replace("field('close')", "field('close')[np.where(field('open') > 0, 1, 2)]"),
            2000,
        ),
        (_WRONG.replace("field('close')", "tsslope(field('close'), 1000 * 1000 * 10)"), 5),
        (_WRONG.replace("field('close')", "tsslope(field('close'), np.abs(-10000000))"), 5),
    ],
)
def test_stored_code_cannot_make_the_check_take_much_memory(formula: str, lookback: int) -> None:
    tracemalloc.start()
    try:
        with pytest.raises(FormulaNotCheckableError):
            calculation_faults(formula, lookback, 0)
        assert tracemalloc.get_traced_memory()[1] < 20e6
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize(
    ("values", "lookback"),
    [
        (" + ".join(["winsorize_s(field('close'))"] * 100), 1000),
        ("winsorize_s(" * 25 + "field('close')" + ")" * 25, 1000),
        (" + ".join(f"field('f{number}')" for number in range(300)), 5000),
        (" + ".join("-" * 200 + f"field('f{number}')" for number in range(36)), 100),
        ("field('close')[[0, 0, 0]]", 5),
        ("-" * 8000 + "field('close')", 1),
        ("(" * 5000 + "field('close')" + ")" * 5000, 1),
    ],
)
def test_a_long_or_deep_formula_is_refused(values: str, lookback: int) -> None:
    with pytest.raises(FormulaNotCheckableError):
        calculation_faults(_WRONG.replace("field('close')", values), lookback, 0)


def test_a_formula_with_ordinary_indexes_and_numbers_is_still_checked() -> None:
    scaled = "safediv(field('volume'), 1e6)[:, -5:]"
    formula = f"cross_sectional_zscore({scaled}, field('sic_sector')[:, 0:5])[:, -1]"
    assert len(calculation_faults(formula, 5, 0)) == 1


def _save(
    backend: LocalStorageBackend,
    days: range,
    *,
    panel: bool,
    instruments: str = "XY",
    y_from: int = 1,
) -> str:
    index = pd.DatetimeIndex([datetime(2026, 1, day, tzinfo=UTC) for day in days])
    scores = pd.DataFrame({name: [float(day) for day in days] for name in instruments}, index)
    if "Y" in scores:
        scores["Y"] = scores["Y"].where(scores["Y"] >= y_from)
    definition = SignalDefinition(
        name="a", formula_string="ref", description="", family="f", params=()
    )
    write = signal_store.SignalWrite(
        backend=backend,
        owner=_OWNER,
        worldview_id="wv",
        alpha_id="a",
        bar_frequency="1d",
        evaluated_span=None,
        requested_instruments=None,
        provenance=None,
        row_key=SignalRowKey.AS_OF,
        code_version=None,
    )
    if panel:
        return signal_store.save_signal_panel(ChunkedPanel((scores,)), definition, write)
    return signal_store.save_signal_scores(
        signal_store.score_pairs_from_frame(scores), definition, write
    )


def _forget_rules(backend: LocalStorageBackend, stem: str) -> None:
    """The meta as every write before the number existed left it."""
    key = f"signals/{stem}.meta.json"
    meta = json.loads(backend.read_bytes(key))
    del meta["calculation_rules"], meta["write_lineage"]
    backend.write_bytes(key, json.dumps(meta).encode())


@pytest.mark.parametrize("panel", [False, True])
def test_a_signal_keeps_the_number_of_its_oldest_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, panel: bool
) -> None:
    backend = LocalStorageBackend(tmp_path)

    def rules(days: range, instruments: str = "XY", y_from: int = 1) -> int | None:
        stem = _save(backend, days, panel=panel, instruments=instruments, y_from=y_from)
        return signal_store.load_calculation_rules(stem, backend=backend)

    assert signal_store.load_calculation_rules("u1/wv/a", backend=backend) is None
    assert rules(range(1, 6)) == CALCULATION_RULES
    assert rules(range(6, 9)) == CALCULATION_RULES, "new bars added to a new signal"

    stem = _save(backend, range(1, 9), panel=panel)
    _forget_rules(backend, stem)
    assert signal_store.load_calculation_rules(stem, backend=backend) == 0
    assert rules(range(8, 12)) == 0, "old bars are left"
    assert rules(range(1, 12), "X") == 0, "an old instrument is left"
    assert rules(range(1, 12), y_from=8) == 0, "old values are left between the new ones"
    assert rules(range(1, 12)) == CALCULATION_RULES, "every score is calculated again"

    backend.delete(f"signals/{stem}.meta.json")
    assert signal_store.load_calculation_rules(stem, backend=backend) == 0, "scores without a meta"
    assert rules(range(8, 13)) == 0, "new bars added to scores without a meta"

    assert rules(range(1, 13)) == CALCULATION_RULES
    monkeypatch.setattr(signal_store, "CALCULATION_RULES", CALCULATION_RULES - 1)
    assert rules(range(12, 14)) == CALCULATION_RULES - 1, "an older image after a rollback"

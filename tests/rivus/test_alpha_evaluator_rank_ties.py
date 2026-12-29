"""The backtest's cross-sectional IC reads equal scores as equal, never as list order."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import spearmanr

from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.research.analysis.alpha.evaluator import AlphaEvalResult, AlphaEvaluator
from rivus.core.trading.recording.recorded_stream import RecordedStream
from rivus.core.trading.recording.types import RecordedStreamKind, ScoreRow

_T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
_HOUR = timedelta(hours=1)
_IDS = [f"okx_perp:{i:02d}" for i in range(8)]
_CLOSES = 100.0 * np.exp(
    np.cumsum(np.random.default_rng(5).normal(0.0, 0.01, (len(_IDS), 60)), axis=1)
)


def _evaluate(scores: np.ndarray, ids: list[str]) -> AlphaEvalResult:
    """``scores`` is (instrument, bar); ``ids`` names its rows."""
    bars = {
        inst: {
            "1h": [
                Bar(inst, _T0 + (t - 1) * _HOUR, Frequency.H_1, c, c, c, c, 100.0)
                for t, c in enumerate(_CLOSES[k])
            ]
        }
        for k, inst in enumerate(ids)
    }
    rows = [
        ScoreRow.from_mapping(_T0 + t * _HOUR, dict(zip(ids, scores[:, t], strict=True)))
        for t in range(scores.shape[1])
    ]
    stream = RecordedStream.from_rows(RecordedStreamKind.SIGNAL_SCORES, rows)
    return AlphaEvaluator(bars, "1h").evaluate(signal_scores=stream, rebalance_bars=1)


def test_a_constant_score_has_no_ic_at_any_horizon() -> None:
    result = _evaluate(np.ones(_CLOSES.shape), _IDS)

    assert result.n_rebalances_with_ic == 0
    assert not any(result.ic_series_by_horizon.values())
    assert not result.naive_factor_residual_ic_by_horizon


def test_tied_scores_get_the_tie_averaged_spearman_ic() -> None:
    scores = np.random.default_rng(1).choice([-1.0, 0.0, 1.0], size=_CLOSES.shape)
    forward = _CLOSES[:, 1:] / _CLOSES[:, :-1] - 1.0
    expected = [spearmanr(scores[:, t], forward[:, t]).statistic for t in range(forward.shape[1])]

    result = _evaluate(scores, _IDS)

    assert_allclose(result.ic_series_by_horizon["1h"], expected, atol=1e-12)
    assert_allclose(result.mean_ic, np.mean(expected), atol=1e-12)


def test_renaming_the_instruments_changes_no_ic() -> None:
    scores = np.random.default_rng(2).choice([-1.0, 0.0, 1.0], size=_CLOSES.shape)

    result, renamed = _evaluate(scores, _IDS), _evaluate(scores, _IDS[::-1])

    assert result.naive_factor_residual_ic_by_horizon
    for name in ("ic_by_horizon", "naive_factor_residual_ic_by_horizon"):
        before, after = getattr(result, name), getattr(renamed, name)
        assert before.keys() == after.keys()
        assert_allclose(list(before.values()), list(after.values()), atol=1e-9)


def test_an_instrument_without_a_score_is_left_out_of_the_ic() -> None:
    scores = np.random.default_rng(1).choice([-1.0, 0.0, 1.0], size=_CLOSES.shape)
    scores[3] = np.nan
    forward = np.delete(_CLOSES[:, 1:] / _CLOSES[:, :-1] - 1.0, 3, axis=0)
    scored = np.delete(scores, 3, axis=0)
    expected = [spearmanr(scored[:, t], forward[:, t]).statistic for t in range(forward.shape[1])]

    result = _evaluate(scores, _IDS)

    assert_allclose(result.ic_series_by_horizon["1h"], expected, atol=1e-12)

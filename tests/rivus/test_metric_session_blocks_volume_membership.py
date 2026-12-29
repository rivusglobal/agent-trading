"""Row-blocked IC and residual IC with a volume panel and an index membership."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.catalog.index_membership import MembershipSchedule
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.alpha import metric_session
from rivus.core.research.features.bar.grid import BarGrid

_HORIZONS = (1, 5)
_ROWS = 600
_BLOCK = 97
_START = date(2024, 1, 1)
_MEMBERS = tuple(f"S{k}" for k in range(12))
_OUTSIDERS = ("OUT0", "OUT1")


def _day(n: int) -> date:
    return _START + timedelta(days=n)


def _schedule() -> MembershipSchedule:
    spans: dict[str, tuple[tuple[date, date | None], ...]] = {
        name: ((_day(0), None),) for name in _MEMBERS
    }
    spans["S10"] = ((_day(250), _day(430)),)
    spans["S11"] = ((_day(130), None),)
    return MembershipSchedule(spans)


_GRID = BarGrid(Frequency("1d"), MarketCalendar.CONTINUOUS, _schedule())


def _panel(names: tuple[str, ...], seed: int) -> pd.DataFrame:
    index = pd.date_range(_START.isoformat(), periods=_ROWS, freq="1D", tz="UTC")
    values = np.random.default_rng(seed).normal(size=(_ROWS, len(names)))
    return pd.DataFrame(values, index=index, columns=list(names))


def _inputs(
    names: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Each column is seeded by its name, so adding columns never changes the others.
    def column(name: str, seed: int) -> pd.DataFrame:
        return _panel((name,), seed + sum(map(ord, name)) * 7)

    signal = pd.concat([column(n, 1) for n in names], axis=1)
    close = np.exp(pd.concat([column(n, 2) for n in names], axis=1).cumsum() * 0.02)
    volume = np.exp(pd.concat([column(n, 3) for n in names], axis=1))
    return signal, close, volume


def _residual(
    names: tuple[str, ...],
) -> tuple[dict[int, float | None], tuple[str, ...]]:
    signal, close, volume = _inputs(names)
    return metric_session._residual_ic_by_horizon(signal, close, volume, _HORIZONS, _GRID)


def test_blocked_residual_ic_with_volume_and_membership_equals_whole_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(metric_session, "_BLOCK_ROWS", 10**9)
    whole, whole_names = _residual(_MEMBERS)
    monkeypatch.setattr(metric_session, "_BLOCK_ROWS", _BLOCK)
    blocked, blocked_names = _residual(_MEMBERS)

    assert blocked_names == whole_names == ("beta", "momentum", "size")
    for horizon in _HORIZONS:
        assert blocked[horizon] == pytest.approx(whole[horizon], rel=1e-8)


def test_names_never_in_the_index_change_nothing_across_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(metric_session, "_BLOCK_ROWS", _BLOCK)
    members, _ = _residual(_MEMBERS)
    with_outsiders, _ = _residual(_MEMBERS + _OUTSIDERS)

    for horizon in _HORIZONS:
        assert with_outsiders[horizon] == pytest.approx(members[horizon], rel=1e-8)


def test_too_few_names_for_a_regression_is_none_not_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(metric_session, "_BLOCK_ROWS", _BLOCK)

    residual, _ = _residual(_MEMBERS[:3])

    assert residual == dict.fromkeys(_HORIZONS)


def test_one_scored_name_among_several_stays_without_a_cross_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signal, close, _ = _inputs(_MEMBERS[:2])
    signal["S1"] = np.nan
    monkeypatch.setattr(metric_session, "_BLOCK_ROWS", _BLOCK)

    ic = metric_session._ic_summary(signal, close, _HORIZONS, _GRID)

    assert ic[0] == dict.fromkeys(_HORIZONS)

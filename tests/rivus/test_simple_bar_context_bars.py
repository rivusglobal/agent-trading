"""``context.bars(...)``, called by stored candidate source, reads what ``get_bars`` reads."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.research.features.alpha.context import SimpleBarContext
from rivus.core.research.features.errors import LegacyFrequencyLiteralMismatchError
from rivus.core.research.features.frequency_kwarg_context import (
    LegacyFrequencyKwargContext,
)

_T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _history() -> dict[str, dict[str, list[Bar]]]:
    bars = [
        Bar(
            instrument_id="BTC",
            timestamp=_T0 + timedelta(hours=i),
            frequency=Frequency.H_1,
            open=float(i),
            high=float(i),
            low=float(i),
            close=float(i),
            volume=1.0,
        )
        for i in range(5)
    ]
    return {"BTC": {"1h": bars}}


def test_bars_returns_the_trailing_lookback_closes() -> None:
    context = SimpleBarContext(_T0 + timedelta(hours=5), _history())

    assert [b.close for b in context.bars("BTC", lookback=2)] == [3.0, 4.0]


def test_bars_refuses_a_frequency_literal_on_a_plain_context() -> None:
    context = SimpleBarContext(_T0 + timedelta(hours=5), _history())

    with pytest.raises(TypeError, match="'1h'"):
        context.bars("BTC", lookback=2, frequency="1h")


def test_replay_context_bars_checks_the_literal_against_the_provisioned_frequency() -> None:
    context = LegacyFrequencyKwargContext(_T0 + timedelta(hours=5), _history())

    assert [b.close for b in context.bars("BTC", lookback=3, frequency="1h")] == [2.0, 3.0, 4.0]
    with pytest.raises(LegacyFrequencyLiteralMismatchError):
        context.bars("BTC", lookback=3, frequency="1d")

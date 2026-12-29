"""``df_to_bars`` keeps every stored value: same rows, plain floats, missing stays ``None``."""

from __future__ import annotations

from dataclasses import astuple
from datetime import datetime, timezone

import pandas as pd
import pytest

from rivus.core.market_data.bars.frame_conversion import df_to_bars
from rivus.core.market_data.bars.instrument_integrity import BarInstrumentMismatchError

_INSTRUMENT = "okx_spot:BTC-USDT"
_DAYS = [datetime(2023, 1, day, tzinfo=timezone.utc) for day in (1, 2)]


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": _DAYS,
            "open": [1.0, 2.0],
            "high": [3.0, 4.0],
            "low": [0.5, 0.25],
            "close": [2.0, 3.5],
            "volume": [10, 20],
            "quote_volume": [100.0, None],
            "base_volume": [4, 5],
            "buy_volume": ["7.5", "bad"],
            "split_factor": [2.0, None],
            "vwap": [2.25, None],
            "price_scale_factor": [0.5, None],
        }
    )


def test_columns_become_bars_row_for_row() -> None:
    bars = df_to_bars(_frame(), _INSTRUMENT)

    assert [astuple(bar) for bar in bars] == [
        (_INSTRUMENT, _DAYS[0], 1.0, 3.0, 0.5, 2.0, 10.0, 100.0, 4.0, 7.5, None, 2.0, 2.25, 0.5),
        (_INSTRUMENT, _DAYS[1], 2.0, 4.0, 0.25, 3.5, 20.0, None, 5.0, None, None, None, None, None),
    ]
    assert {
        type(bars[0].volume),
        type(bars[0].base_volume),
        type(bars[0].vwap),
        type(bars[1].open),
    } == {float}


def test_stored_none_in_a_required_column_raises() -> None:
    frame = _frame().assign(close=pd.Series([2.0, None], dtype=object))

    with pytest.raises(TypeError):
        df_to_bars(frame, _INSTRUMENT)


def test_rows_of_another_instrument_raise() -> None:
    frame = _frame().assign(instrument_id="okx_spot:ETH-USDT")

    with pytest.raises(BarInstrumentMismatchError):
        df_to_bars(frame, _INSTRUMENT)

"""A bar answer that reached its vendor's row cap is refused, never stored as the whole window."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest

from rivus.adapters.databento import adapter as databento
from rivus.adapters.massive import bars as massive
from rivus.adapters.twelve_data import bars as twelve_data
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.clients.row_cap import VendorRowCapError, require_below_row_cap

_START = dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc)
_END = dt.datetime(2024, 1, 31, tzinfo=dt.timezone.utc)


def test_an_answer_below_the_cap_passes_and_one_at_the_cap_is_refused() -> None:
    require_below_row_cap("v", "x", 99, 100)
    with pytest.raises(VendorRowCapError, match="truncated"):
        require_below_row_cap("v", "x", 100, 100)


def _massive_payload(rows: int) -> dict[str, object]:
    day = 86_400_000
    return {
        "status": "OK",
        "results": [
            {"t": 1_704_067_200_000 + n * day, "o": 1, "h": 1, "l": 1, "c": 1, "v": 1}
            for n in range(rows)
        ],
    }


def _twelve_payload(rows: int) -> dict[str, object]:
    base = dt.date(2000, 1, 1)
    return {
        "values": [
            {
                "datetime": (base + dt.timedelta(days=n)).isoformat(),
                "open": "1",
                "high": "1",
                "low": "1",
                "close": "1",
                "volume": "1",
            }
            for n in range(rows)
        ]
    }


@dataclass(frozen=True)
class _Case:
    module: ModuleType
    source: Callable[[], BarFetchSource]
    instrument_id: str
    payload: Callable[[int], dict[str, object]]
    cap: int


_CASES = [
    _Case(
        massive,
        lambda: massive.MassiveEquityBarFetchSource("k"),
        "massive_equity:AAPL",
        _massive_payload,
        massive.MASSIVE_ROW_LIMIT,
    ),
    _Case(
        twelve_data,
        lambda: twelve_data.TwelveDataEquityBarFetchSource("k"),
        "twelve_data_equity:AAPL",
        _twelve_payload,
        twelve_data.TWELVE_DATA_ROW_LIMIT,
    ),
]


@pytest.mark.parametrize("case", _CASES, ids=lambda c: c.instrument_id)
def test_a_json_vendor_answer_at_its_cap_is_refused_and_a_short_one_is_served(
    monkeypatch: pytest.MonkeyPatch, case: _Case
) -> None:
    rows = {"n": case.cap}
    monkeypatch.setattr(
        case.module,
        "get_bar_response",
        lambda *a, **k: SimpleNamespace(json=lambda: case.payload(rows["n"])),
    )
    start = dt.datetime(1990, 1, 1, tzinfo=dt.timezone.utc)
    end = dt.datetime(2100, 1, 1, tzinfo=dt.timezone.utc)

    with pytest.raises(VendorRowCapError):
        case.source().fetch_window(case.instrument_id, start, end, "1d")

    rows["n"] = 3
    assert len(case.source().fetch_window(case.instrument_id, start, end, "1d")) == 3


def test_a_databento_answer_at_its_line_cap_is_refused() -> None:
    line = (
        '{"hd":{"ts_event":"1704067200000000000"},"open":"1","high":"1","low":"1","close":"1",'
        '"volume":"1"}'
    )
    text = "\n".join([line] * databento.DATABENTO_ROW_LIMIT)
    session = SimpleNamespace(
        get=lambda *a, **k: SimpleNamespace(status_code=200, ok=True, text=text)
    )
    source = databento.DatabentoEquityBarFetchSource("k", session=session)

    with pytest.raises(VendorRowCapError):
        source.fetch_window("databento_equity:AAPL", _START, _END, "1m")

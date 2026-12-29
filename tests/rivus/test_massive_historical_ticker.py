"""A series whose ticker moved on is requested under the old ticker, never past its last day."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from rivus.adapters.massive.bars import MassiveEquityBarFetchSource


def _at(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("series", "ticker", "start_day", "last_day"),
    [
        ("ANSS-DELISTED", "ANSS", date(2025, 1, 2), date(2025, 7, 16)),
        ("NFX-DELISTED", "NFX", date(2018, 1, 2), date(2019, 2, 14)),
        ("NYX-DELISTED", "NYX", date(2013, 1, 2), date(2013, 11, 12)),
    ],
)
def test_a_departed_companys_request_stops_before_the_tickers_next_holder(
    series: str, ticker: str, start_day: date, last_day: date
) -> None:
    session = MagicMock()
    session.get.return_value.status_code = 200
    session.get.return_value.json.return_value = {"status": "OK", "results": []}
    source = MassiveEquityBarFetchSource("k" * 20, session=session)
    end_day = date(2026, 12, 1)

    source.fetch_window(f"massive_equity:{series}", _at(start_day), _at(end_day), "1d")

    url = session.get.call_args.args[0]
    assert url.endswith(
        f"/ticker/{ticker}/range/1/day/{start_day.isoformat()}/{last_day.isoformat()}"
    )

    session.get.reset_mock()
    assert not source.fetch_window(
        f"massive_equity:{series}", _at(last_day + timedelta(days=1)), _at(end_day), "1d"
    )
    session.get.assert_not_called()

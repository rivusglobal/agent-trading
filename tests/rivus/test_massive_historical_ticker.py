"""A series whose ticker moved on is requested under the old ticker, never past its last day."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

from rivus.adapters.massive.bars import MassiveEquityBarFetchSource


def _at(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


def test_a_departed_companys_request_stops_before_the_tickers_next_holder() -> None:
    session = MagicMock()
    session.get.return_value.status_code = 200
    session.get.return_value.json.return_value = {"status": "OK", "results": []}
    source = MassiveEquityBarFetchSource("k" * 20, session=session)

    source.fetch_window("massive_equity:ANSS-DELISTED", _at(2025, 1, 2), _at(2026, 12, 1), "1d")

    url = session.get.call_args.args[0]
    assert url.endswith("/ticker/ANSS/range/1/day/2025-01-02/2025-07-16")

    session.get.reset_mock()
    assert not source.fetch_window(
        "massive_equity:ANSS-DELISTED", _at(2026, 1, 2), _at(2026, 12, 1), "1d"
    )
    session.get.assert_not_called()

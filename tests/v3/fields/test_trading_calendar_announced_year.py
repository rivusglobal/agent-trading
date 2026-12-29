"""An announced closure list covers its whole year, not only up to its last holiday."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import pytest

from rivus.core.market_data.trading_calendar import is_trading_session


def test_the_rest_of_an_announced_year_is_known(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.ERROR)

    assert is_trading_session(
        "ashare_equity:600519.SH", datetime(2027, 12, 31, tzinfo=timezone.utc)
    )
    assert "weekdays_stand_in_for_sessions" not in caplog.text

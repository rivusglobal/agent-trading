"""A plan without real-time SIP is asked for the delayed window, not refused for the whole fetch."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from rivus.adapters.alpaca.adapter import ALPACA_RECENT_SIP_REFUSAL, AlpacaEquityBarFetchSource
from rivus.adapters.local.http import VendorHttpResponse
from rivus.core.market_data.fetch.errors import VenueHTTPError

_REFUSAL_BODY = json.dumps({"message": f"{ALPACA_RECENT_SIP_REFUSAL}"})


def _bar_body_for(end: datetime) -> str:
    bar_day = (end - timedelta(days=2)).astimezone(timezone.utc).date()
    return json.dumps(
        {
            "bars": {
                "EQR": [
                    {
                        "t": f"{bar_day.isoformat()}T12:00:00Z",
                        "o": 1,
                        "h": 2,
                        "l": 1,
                        "c": 2,
                        "v": 10,
                    }
                ]
            }
        }
    )


class _RecentSipGate:
    """Refuses any ``end`` inside the last 15 minutes, as an Alpaca plan without SIP does."""

    def __init__(
        self, refusal_body: str = _REFUSAL_BODY, status: int = 403, always: bool = False
    ) -> None:
        self.ends: list[str] = []
        self._refusal_body = refusal_body
        self._status = status
        self._always = always

    def get(self, url, params, headers, timeout):
        del url, headers, timeout
        self.ends.append(params["end"])
        end = datetime.fromisoformat(params["end"].replace("Z", "+00:00"))
        if self._always or end > datetime.now(timezone.utc) - timedelta(minutes=15):
            return VendorHttpResponse(self._status, self._refusal_body)
        return VendorHttpResponse(200, _bar_body_for(end))


def _fetch(session: _RecentSipGate, end: datetime):
    source = AlpacaEquityBarFetchSource("key", "secret", session=session)
    return source.fetch_window("EQR", end - timedelta(days=10), end, "1d")


def test_end_in_the_future_is_clamped_to_the_delayed_window_and_bars_returned() -> None:
    session = _RecentSipGate()
    bars = _fetch(session, datetime.now(timezone.utc) + timedelta(days=1))
    assert [bar.close for bar in bars] == [2.0]
    assert len(session.ends) == 2
    assert datetime.fromisoformat(session.ends[1].replace("Z", "+00:00")) < datetime.now(
        timezone.utc
    ) - timedelta(minutes=15)


def test_a_different_refusal_is_not_retried_with_another_window() -> None:
    session = _RecentSipGate(refusal_body='{"message": "forbidden"}')
    with pytest.raises(VenueHTTPError):
        _fetch(session, datetime.now(timezone.utc) + timedelta(days=1))
    assert len(session.ends) == 1


def test_a_window_that_starts_inside_the_delay_is_refused_not_emptied() -> None:
    session = _RecentSipGate()
    now = datetime.now(timezone.utc)
    source = AlpacaEquityBarFetchSource("key", "secret", session=session)
    with pytest.raises(VenueHTTPError):
        source.fetch_window("EQR", now - timedelta(minutes=5), now + timedelta(days=1), "1m")
    assert len(session.ends) == 1


def test_a_refusal_that_persists_after_the_clamp_is_raised_after_one_retry() -> None:
    session = _RecentSipGate(always=True)
    with pytest.raises(VenueHTTPError):
        _fetch(session, datetime.now(timezone.utc) + timedelta(days=1))
    assert len(session.ends) == 2


def test_a_non_403_status_with_the_refusal_text_is_not_retried() -> None:
    session = _RecentSipGate(status=401)
    with pytest.raises(VenueHTTPError):
        _fetch(session, datetime.now(timezone.utc) + timedelta(days=1))
    assert len(session.ends) == 1

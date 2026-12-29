"""An ended market's contract is found at Gamma from the instrument id a book still holds."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from rivus.adapters.polymarket import run_services
from rivus.adapters.polymarket.discovery import spec_discovery as psd
from rivus.adapters.polymarket.market_data import client as client_module
from rivus.core.prediction_markets.discovery.types import SpecDiscoveryConfig

_ENDS = datetime(2026, 5, 1, 12, 15, tzinfo=timezone.utc)
_BUCKET = int(_ENDS.timestamp()) - 900
_EVENT_ID = "polymarket:event:will-it-rain-aabbccdd"
_EVENT = {
    "conditionId": "0x11111111aabbccdd",
    "question": "Will it rain?",
    "slug": "will-it-rain",
    "startDate": "2026-04-01T00:00:00Z",
    "endDate": "2026-05-31T00:00:00Z",
    "closedTime": "2026-05-01 12:00:00+00",
    "clobTokenIds": json.dumps(["yes", "no"]),
    "outcomes": json.dumps(["Yes", "No"]),
    "feesEnabled": True,
    "feeType": "general_fees",
    "feeSchedule": {"rate": 0.01, "exponent": 1, "takerOnly": True, "rebateRate": 0.1},
    "active": True,
    "closed": True,
    "volume": "10",
}
_ROLLING = {
    "conditionId": "0xc1",
    "question": "Bitcoin Up or Down - May 1, 8:00AM-8:15AM ET",
    "slug": f"btc-updown-15m-{_BUCKET}",
    "startDate": "2026-04-30T12:00:00Z",
    "endDate": "2026-05-01T12:15:00Z",
    "clobTokenIds": json.dumps(["up", "down"]),
    "active": True,
    "closed": True,
    "volume": "10",
}


class _Response:
    status_code = 200

    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows

    def raise_for_status(self) -> None: ...

    def json(self) -> list[dict[str, object]]:
        return self._rows


class _Gamma:
    """Answers the exact event slug only, as Gamma does for a series it does not list. A closed
    market comes only when closed ones are asked for."""

    def __init__(self, event_closed: bool = True) -> None:
        self._event = {**_EVENT, "closed": event_closed}

    def get(self, url: str, params: dict[str, object], **_: object) -> _Response:
        if url.endswith("/events"):
            wanted = params.get("slug") == _ROLLING["slug"]
            return _Response([{"slug": _ROLLING["slug"], "markets": [_ROLLING]}] if wanted else [])
        asked = [*params.get("slug", []), *params.get("condition_ids", [])]
        listed = params["closed"] == str(self._event["closed"]).lower()
        named = _EVENT["slug"] in asked or _EVENT["conditionId"] in asked
        return _Response([self._event] if listed and named else [])

    def close(self) -> None: ...


@pytest.fixture
def discovery(monkeypatch: pytest.MonkeyPatch, tmp_path) -> psd.PolymarketSpecDiscovery:
    monkeypatch.setattr(psd, "_merge_specs_best_effort", lambda *a, **k: None)
    return psd.PolymarketSpecDiscovery(
        client=SimpleNamespace(is_connected=True, _session=_Gamma()),
        storage_backend=SimpleNamespace(),
        config=SpecDiscoveryConfig(include_closed=True),
        seed_path=tmp_path / "seed.json",
    )


def test_an_ended_rolling_market_is_found_by_its_id(discovery: psd.PolymarketSpecDiscovery) -> None:
    spec = discovery.market_spec("polymarket:BTC-DIR-15min-20260501T1215Z")

    assert (spec.condition_id, spec.yes_token_id, spec.expiry) == ("0xc1", "up", _ENDS)


@pytest.mark.parametrize(
    "instrument_id",
    [
        "polymarket:BTC-DIR-15min-20260501T1230Z",
        "polymarket:event:never-listed",
        "polymarket:BTC-ATH-20260501",
        "polymarket:BTC-DIR-20260501T1215Z",
    ],
)
def test_a_market_gamma_does_not_return_is_named(
    discovery: psd.PolymarketSpecDiscovery, instrument_id: str
) -> None:
    with pytest.raises(RuntimeError, match=instrument_id):
        discovery.market_spec(instrument_id)


def test_the_services_find_an_ended_market_and_an_ended_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(psd, "_merge_specs_best_effort", lambda *a, **k: None)
    monkeypatch.setattr(client_module.requests, "Session", _Gamma)

    rolling = run_services.open_game_spec("polymarket:BTC-DIR-15min-20260501T1215Z")
    event = run_services.open_game_spec(_EVENT_ID)

    assert (rolling.condition_id, rolling.expiry) == ("0xc1", _ENDS)
    assert (event.condition_id, event.yes_token_id) == (_EVENT["conditionId"], "yes")


@pytest.mark.parametrize(
    ("instrument_id", "last_minute_open"),
    [
        ("polymarket:BTC-DIR-15min-20260501T1215Z", datetime(2026, 5, 1, 12, 14)),
        ("polymarket:BTC-DIR-20260501T1215Z", datetime(2026, 5, 1, 12, 14)),
        ("polymarket:BTC-98K-20260501", datetime(2026, 5, 1, 23, 59)),
        ("polymarket:BTC-98K-BELOW-20260501", datetime(2026, 5, 1, 23, 59)),
        ("polymarket:BTC-ATH-20260501", datetime(2026, 5, 1, 23, 59)),
    ],
)
def test_an_id_that_names_its_end_needs_no_answer_from_the_venue(
    monkeypatch: pytest.MonkeyPatch, instrument_id: str, last_minute_open: datetime
) -> None:
    def refuse() -> None:
        raise AssertionError("the venue was asked")

    monkeypatch.setattr(client_module.requests, "Session", refuse)
    before = last_minute_open.replace(tzinfo=timezone.utc)

    ended = [
        run_services.market_has_ended(instrument_id, now)
        for now in (before, before + timedelta(minutes=1))
    ]

    assert ended == [False, True]


@pytest.mark.parametrize("closed", [True, False])
def test_an_event_has_ended_when_the_venue_closed_it_whatever_its_planned_end(
    monkeypatch: pytest.MonkeyPatch, closed: bool
) -> None:
    monkeypatch.setattr(client_module.requests, "Session", lambda: _Gamma(closed))
    long_before, long_after = _ENDS, _ENDS + timedelta(days=365)

    assert run_services.market_has_ended(_EVENT_ID, long_before) is closed
    assert run_services.market_has_ended(_EVENT_ID, long_after) is closed


def test_the_end_of_an_event_the_venue_does_not_know_is_no_guess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(client_module.requests, "Session", _Gamma)

    with pytest.raises(RuntimeError, match="polymarket:event:never-listed"):
        run_services.market_has_ended("polymarket:event:never-listed", _ENDS)

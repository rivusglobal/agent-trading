"""A connection check never raises a key into a log and never takes a redirect as accepted."""

from __future__ import annotations

import base64
import html
import logging
import unicodedata
import urllib.parse
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
import requests

from rivus.adapters.trading.connections import probes
from rivus.adapters.trading.connections.connection_test_result import (
    KNOWN_VENUE_PHRASES,
    scrub_venue_text,
    venue_error_line,
)
from rivus.adapters.trading.connections.probes import (
    probe_coinbase,
    probe_polymarket,
    probe_polymarket_us,
)
from rivus.core.trading.brokers.types import ConnectionTestStatus

_SECRET = base64.urlsafe_b64encode(b"secret").decode()
_PRIVATE_KEY = "0x" + "1" * 64


@pytest.mark.parametrize(("api_key", "passphrase"), [("key​", "pass"), ("key", "“pass")])
def test_a_pasted_hidden_character_in_the_fallback_fails_without_a_check(
    api_key: str, passphrase: str
) -> None:
    relay = MagicMock()
    get = relay.apply_to.return_value.get
    get.return_value = MagicMock(status_code=400, json=MagicMock(return_value={}))
    result = probe_polymarket(api_key, _SECRET, passphrase, _PRIVATE_KEY, cast(Any, relay))
    assert result.status is ConnectionTestStatus.FAILED
    assert get.call_count == 1


@pytest.mark.parametrize("status_code", [201, 302])
def test_only_a_200_means_the_key_was_accepted(status_code: int) -> None:
    relay = MagicMock()
    session = relay.apply_to.return_value
    session.get.return_value = MagicMock(status_code=status_code, ok=True)
    result = probe_polymarket("key", _SECRET, "pass", _PRIVATE_KEY, cast(Any, relay))
    assert result.status is ConnectionTestStatus.UNREACHABLE


def test_a_hidden_character_in_a_coinbase_key_fails_before_any_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = MagicMock()
    monkeypatch.setattr(probes, "CoinbaseExchangeAdapter", client)
    assert probe_coinbase("key\u200b", "secret").status is ConnectionTestStatus.FAILED
    assert not client.called


def _answer(status_code: int, body: object) -> MagicMock:
    relay = MagicMock()
    relay.apply_to.return_value.get.return_value = MagicMock(
        status_code=status_code, json=MagicMock(return_value=body)
    )
    return relay


def test_no_answer_names_the_connection_that_did_not_answer() -> None:
    relay = MagicMock(label="the set route")
    relay.apply_to.return_value.get.side_effect = requests.exceptions.ConnectionError()
    result = probe_polymarket("key", _SECRET, "pass", _PRIVATE_KEY, cast(Any, relay))
    assert result.status is ConnectionTestStatus.UNREACHABLE
    assert "no answer from the set route" in result.detail


def test_a_401_shows_the_venue_status_and_message() -> None:
    relay = _answer(401, {"error": "Unauthorized/Invalid api key"})
    result = probe_polymarket("key", _SECRET, "pass", _PRIVATE_KEY, cast(Any, relay))
    assert result.status is ConnectionTestStatus.FAILED
    assert result.venue_error == "HTTP 401: Unauthorized/Invalid api key"


def test_a_403_shows_its_status_and_stays_no_verdict() -> None:
    relay = _answer(403, {"message": "Trading restricted in your region"})
    result = probe_polymarket("key", _SECRET, "pass", _PRIVATE_KEY, cast(Any, relay))
    assert result.status is ConnectionTestStatus.UNREACHABLE
    assert result.venue_error == "HTTP 403: Trading restricted in your region"


_SECRETS = ("pass-phrase-value", "Sx7", "abc123", "abcdefgh", "0x" + "ab" * 20)


def _encodings(secret: str) -> list[str]:
    return [
        secret,
        urllib.parse.quote(urllib.parse.quote(secret, safe=""), safe=""),
        unicodedata.normalize("NFKC", secret).translate({c: c + 0xFEE0 for c in range(33, 127)}),
        "".join(f"\\x{ord(c):02x}" for c in secret),
        html.escape(secret),
        secret[:6],
        f"Bearer {secret}",
        f"token={secret}",
        f"X-API-KEY {secret}",
    ]


@pytest.mark.parametrize("secret", _SECRETS)
def test_no_credential_in_any_encoding_reaches_the_card_or_the_log(
    secret: str, caplog: pytest.LogCaptureFixture
) -> None:
    echoed = " ".join(_encodings(secret))
    body = {"error": f"Unauthorized/Invalid api key {echoed}", "POLY_SIGNATURE": echoed}
    relay = MagicMock()
    relay.apply_to.return_value.get.return_value = MagicMock(
        status_code=401, text=echoed, json=MagicMock(return_value=body)
    )
    with caplog.at_level(logging.WARNING, logger="rivus.broker_connection_test"):
        result = probe_polymarket("key", _SECRET, secret, _PRIVATE_KEY, cast(Any, relay))
    assert result.venue_error == "HTTP 401: Unauthorized/Invalid api key"
    assert not any(
        variant in result.venue_error + caplog.text for variant in _encodings(secret)[1:]
    )
    assert secret not in caplog.text


def test_a_message_outside_the_known_list_shows_only_the_status() -> None:
    relay = _answer(401, {"error": "something new and unlisted"})
    result = probe_polymarket("key", _SECRET, "pass", _PRIVATE_KEY, cast(Any, relay))
    assert result.venue_error == "HTTP 401"


def test_a_known_phrase_is_found_through_width_case_and_percent_encoding() -> None:
    folded = "%2549nvalid%2520api%2520key"
    assert scrub_venue_text(f"ＵＮＡＵＴＨＯＲＩＺＥＤ/{folded}") == "Unauthorized/Invalid api key"


def test_a_non_json_answer_shows_only_the_status() -> None:
    relay = MagicMock()
    relay.apply_to.return_value.get.return_value = MagicMock(
        status_code=407, json=MagicMock(side_effect=ValueError)
    )
    result = probe_polymarket("key", _SECRET, "pass", _PRIVATE_KEY, cast(Any, relay))
    assert result.venue_error == "HTTP 407"


def test_a_known_phrase_is_found_through_html_entities() -> None:
    assert scrub_venue_text("Invalid&#32;api&#32;key") == "Invalid api key"


@pytest.mark.parametrize("phrase", KNOWN_VENUE_PHRASES)
def test_every_known_phrase_is_recognised_in_any_case(phrase: str) -> None:
    assert scrub_venue_text(f"x {phrase.upper()} y") == phrase


def test_two_phrases_are_joined_and_a_phrase_inside_another_is_dropped() -> None:
    assert scrub_venue_text("Forbidden and Too many requests") == "Forbidden; Too many requests"
    assert scrub_venue_text("Unauthorized/Invalid api key") == "Unauthorized/Invalid api key"


def test_a_phrase_under_triple_percent_encoding_is_found() -> None:
    triple = urllib.parse.quote(
        urllib.parse.quote(urllib.parse.quote("Forbidden ok", safe=""), safe=""), safe=""
    )
    assert scrub_venue_text(triple) == "Forbidden"


def test_the_error_field_wins_and_a_non_text_error_falls_to_message() -> None:
    assert (
        venue_error_line(400, {"error": "Forbidden", "message": "Invalid api key"})
        == "HTTP 400: Forbidden"
    )
    assert (
        venue_error_line(400, {"error": 5, "message": "Invalid api key"})
        == "HTTP 400: Invalid api key"
    )
    assert venue_error_line(400, {"other": "Forbidden"}) == "HTTP 400"


@pytest.mark.parametrize("body", [None, ["Forbidden"], "Forbidden", 7])
def test_a_body_that_is_not_an_object_shows_only_the_status(body: object) -> None:
    assert venue_error_line(502, body) == "HTTP 502"


def test_a_200_is_ok_with_no_venue_error_and_a_redirect_is_no_verdict_with_status() -> None:
    ok = probe_polymarket("key", _SECRET, "pass", _PRIVATE_KEY, cast(Any, _answer(200, {})))
    assert (ok.status, ok.venue_error) == (ConnectionTestStatus.OK, None)
    moved = probe_polymarket("key", _SECRET, "pass", _PRIVATE_KEY, cast(Any, _answer(302, {})))
    assert (moved.status, moved.venue_error) == (ConnectionTestStatus.UNREACHABLE, "HTTP 302")


def test_a_refused_key_logs_the_scrubbed_venue_line(caplog: pytest.LogCaptureFixture) -> None:
    relay = _answer(401, {"error": "Unauthorized/Invalid api key"})
    with caplog.at_level(logging.WARNING, logger="rivus.broker_connection_test"):
        probe_polymarket("key", _SECRET, "pass", _PRIVATE_KEY, cast(Any, relay))
    assert "HTTP 401: Unauthorized/Invalid api key" in caplog.text


def test_only_a_401_is_a_failed_verdict_and_any_other_refusal_is_no_verdict() -> None:
    for status in (400, 403, 429, 500):
        result = probe_polymarket(
            "key", _SECRET, "pass", _PRIVATE_KEY, cast(Any, _answer(status, {}))
        )
        assert result.status is ConnectionTestStatus.UNREACHABLE
        assert result.venue_error == f"HTTP {status}"


def test_probe_polymarket_us_handles_http_error_without_response_and_auth_statuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_b64 = base64.b64encode(b"x" * 32).decode("ascii")

    def _raise(exc: requests.HTTPError) -> None:
        def _fail(_self: object) -> None:
            raise exc

        monkeypatch.setattr(probes.PolymarketUsReadClient, "get_balances", _fail)

    _raise(requests.HTTPError("missing response", response=None))
    no_resp = probe_polymarket_us("key-1", secret_b64)
    assert no_resp.status is ConnectionTestStatus.UNREACHABLE

    _raise(requests.HTTPError("unauthorized", response=cast(Any, SimpleNamespace(status_code=401))))
    rejected = probe_polymarket_us("key-1", secret_b64)
    assert rejected.status is ConnectionTestStatus.FAILED

    _raise(requests.HTTPError("server error", response=cast(Any, SimpleNamespace(status_code=503))))
    unavailable = probe_polymarket_us("key-1", secret_b64)
    assert unavailable.status is ConnectionTestStatus.UNREACHABLE

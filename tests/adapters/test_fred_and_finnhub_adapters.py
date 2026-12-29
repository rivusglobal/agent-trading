"""Unit tests for the direct-HTTP FRED and Finnhub enricher adapters."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import pytest
import requests

from rivus.adapters.finnhub.adapter import FinnhubAdapter
from rivus.adapters.fred.adapter import FredAdapter, FredMacroError
from rivus.core.market_data.fundamentals.constants import (
    ENRICHER_FINNHUB_COMPANY_NEWS_URL,
    ENRICHER_FRED_OBSERVATIONS_URL,
    ENRICHER_NEWS_MAX_RESULTS,
)


class _FakeResponse:
    def __init__(self, payload: object, *, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> object:
        return self._payload


@pytest.mark.parametrize("raw_key", [None, "", "   "])
def test_fred_returns_empty_without_key(
    raw_key: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if raw_key is None:
        monkeypatch.delenv("FRED_API_KEY", raising=False)
    else:
        monkeypatch.setenv("FRED_API_KEY", raw_key)
    monkeypatch.setattr(
        "rivus.adapters.fred.adapter.requests.get",
        lambda *_a, **_kw: pytest.fail("must not call network when key is absent"),
    )

    assert FredAdapter().get_macro() == {}


def test_fred_parses_latest_non_missing_observation_and_isolates_series_errors(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("FRED_API_KEY", "  fake-fred-key-123456  ")
    seen_calls: list[tuple[str, dict[str, str], int]] = []

    def _fake_get(url: str, *, params: dict[str, str], timeout: int) -> _FakeResponse:
        seen_calls.append((url, dict(params), timeout))
        sid = params["series_id"]
        if sid == "DFF":
            return _FakeResponse(
                {"observations": [{"date": "2026-12-12", "value": "."}, {"value": "4.33126"}]}
            )
        if sid == "T10Y2Y":
            return _FakeResponse({"observations": [{"value": "0.25"}]})
        if sid == "VIXCLS":
            raise requests.ConnectionError("transient vix error")
        if sid == "CPIAUCSL":
            return _FakeResponse({"observations": [{"value": "315.493"}]})
        raise AssertionError(f"unexpected series_id {sid}")

    monkeypatch.setattr("rivus.adapters.fred.adapter.requests.get", _fake_get)
    caplog.set_level(logging.WARNING)

    result = FredAdapter(timeout=7).get_macro(as_of_date="2026-12-12")

    assert result == {
        "fed_funds_rate": 4.3313,
        "yield_curve_10y2y": 0.25,
        "cpi": 315.493,
    }
    assert any(
        rec.levelno == logging.WARNING and "VIXCLS" in rec.getMessage() for rec in caplog.records
    )
    assert len(seen_calls) == 4
    for url, params, timeout in seen_calls:
        assert url == ENRICHER_FRED_OBSERVATIONS_URL
        assert params["api_key"] == "fake-fred-key-123456"
        assert params["file_type"] == "json"
        assert params["sort_order"] == "desc"
        assert params["observation_end"] == "2026-12-12"
        assert (params["realtime_start"], params["realtime_end"]) == ("2026-12-12", "2026-12-12")
        assert timeout == 7


@pytest.mark.parametrize("raw_key", [None, "", "   "])
def test_fred_strict_raises_without_key(
    raw_key: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if raw_key is None:
        monkeypatch.delenv("FRED_API_KEY", raising=False)
    else:
        monkeypatch.setenv("FRED_API_KEY", raw_key)
    monkeypatch.setattr(
        "rivus.adapters.fred.adapter.requests.get",
        lambda *_a, **_kw: pytest.fail("must not call network when key is absent"),
    )

    with pytest.raises(FredMacroError, match="FRED_API_KEY"):
        FredAdapter().get_macro(strict=True)


def test_fred_strict_raises_on_series_http_error_and_redacts_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_key = "strictFredSecretKey987654"
    monkeypatch.setenv("FRED_API_KEY", secret_key)

    def _fake_get(_url: str, *, params: dict[str, str], timeout: int) -> _FakeResponse:
        if params["series_id"] == "VIXCLS":
            raise requests.ConnectionError(f"failed with api_key={secret_key}")
        return _FakeResponse({"observations": [{"value": "1.25"}]})

    monkeypatch.setattr("rivus.adapters.fred.adapter.requests.get", _fake_get)

    with pytest.raises(FredMacroError) as caught:
        FredAdapter().get_macro(strict=True)

    assert "VIXCLS" in str(caught.value)
    assert secret_key not in str(caught.value)


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"error_code": 400, "error_message": "Bad Request"},
        {"observations": [{"value": "not-a-number"}]},
        ["unexpected-list"],
    ],
)
def test_fred_strict_raises_on_malformed_or_unparseable_payload(
    bad_payload: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FRED_API_KEY", "fake-fred-key-parse")
    monkeypatch.setattr(
        "rivus.adapters.fred.adapter.requests.get",
        lambda *_a, **_kw: _FakeResponse(bad_payload),
    )

    with pytest.raises(FredMacroError):
        FredAdapter().get_macro(strict=True)


@pytest.mark.parametrize("raw_key", [None, "", "   "])
def test_finnhub_returns_empty_without_key(
    raw_key: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if raw_key is None:
        monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    else:
        monkeypatch.setenv("FINNHUB_API_KEY", raw_key)
    monkeypatch.setattr(
        "rivus.adapters.finnhub.adapter.requests.get",
        lambda *_a, **_kw: pytest.fail("must not call network when key is absent"),
    )

    assert FinnhubAdapter().get_news("AAPL") == []


def test_finnhub_sends_header_token_bounds_as_of_and_caps_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FINNHUB_API_KEY", " fake-finnhub-key-98765 ")
    captured: dict[str, object] = {}
    in_window_epoch = int(datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc).timestamp())
    future_epoch = int(datetime(2026, 12, 11, 0, 0, 1, tzinfo=timezone.utc).timestamp())
    articles: list[dict[str, object]] = [
        {
            "headline": f"Article {idx}",
            "source": "Reuters",
            "datetime": in_window_epoch,
            "summary": f"Summary {idx}",
            "sentiment": None,
            "url": f"https://example.invalid/{idx}",
        }
        for idx in range(ENRICHER_NEWS_MAX_RESULTS + 3)
    ]
    articles.insert(
        0,
        {
            "headline": "Leaked future article",
            "source": "Reuters",
            "datetime": future_epoch,
            "summary": "After cutoff",
            "url": "https://example.invalid/future",
        },
    )

    def _fake_get(
        url: str,
        *,
        params: dict[str, str],
        headers: dict[str, str],
        timeout: int,
    ) -> _FakeResponse:
        captured["url"] = url
        captured["params"] = dict(params)
        captured["headers"] = dict(headers)
        captured["timeout"] = timeout
        return _FakeResponse(articles)

    monkeypatch.setattr("rivus.adapters.finnhub.adapter.requests.get", _fake_get)

    rows = FinnhubAdapter(timeout=9).get_news("AAPL", as_of_date="2026-12-10")

    assert captured == {
        "url": ENRICHER_FINNHUB_COMPANY_NEWS_URL,
        "params": {"symbol": "AAPL", "from": "2026-12-03", "to": "2026-12-10"},
        "headers": {"X-Finnhub-Token": "fake-finnhub-key-98765"},
        "timeout": 9,
    }
    assert len(rows) == ENRICHER_NEWS_MAX_RESULTS
    assert all(row["headline"] != "Leaked future article" for row in rows)
    assert rows[0]["headline"] == "Article 0"
    assert rows[0]["source"] == "Reuters"


def test_finnhub_handles_non_list_error_payload_cleanly(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("FINNHUB_API_KEY", "fake-finnhub-key-err")
    monkeypatch.setattr(
        "rivus.adapters.finnhub.adapter.requests.get",
        lambda *_a, **_kw: _FakeResponse({"error": "Invalid API key"}),
    )

    assert FinnhubAdapter().get_news("AAPL") == []
    assert "unexpected payload" in caplog.text

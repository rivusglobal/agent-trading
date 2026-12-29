"""Regression tests for read-only shared ESPN NBA cache writes on least-privilege pools.

Covers ``load_scoreboard`` and ``load_summary`` write opportunistically to
``espn/nba/scoreboard/{et_date}.json`` and ``espn/nba/summary/{slug}.json``. Least-privilege
Batch jobs hold read-only grants on those prefixes; a read-only storage denial must log a
structured warning with the cache key and return the fetched payload in memory, while
non-permission write failures still raise loudly and writable backends still persist JSON.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

import pytest
from azure.core.exceptions import HttpResponseError

from rivus.adapters.espn.market_data import nba_data_client
from rivus.adapters.espn.types import EspnScoreboard, EspnSummary
from rivus.adapters.local.storage.local_backend import LocalStorageBackend

_PAST_DATE = "2025-11-12"
_TODAY_DATE = "2026-12-28"
_SLUG = "nba-atl-sac-2025-11-12"
_EVENT_ID = "401704784"

_SAMPLE_SCOREBOARD: EspnScoreboard = {
    "events": [
        {
            "id": _EVENT_ID,
            "date": "2025-11-13T03:00Z",
            "season": {"type": 2},
            "status": {"type": {"id": "3", "state": "post", "completed": True}},
            "competitions": [
                {
                    "type": {"abbreviation": "STD"},
                    "competitors": [
                        {
                            "homeAway": "home",
                            "score": "108",
                            "team": {"abbreviation": "SAC"},
                        },
                        {
                            "homeAway": "away",
                            "score": "114",
                            "team": {"abbreviation": "ATL"},
                        },
                    ],
                }
            ],
        }
    ]
}

_SAMPLE_SUMMARY: EspnSummary = {
    "header": {
        "competitions": [
            {"status": {"type": {"state": "post", "completed": True}}},
        ]
    },
    "plays": [
        {
            "id": "1",
            "sequenceNumber": "1",
            "period": {"number": 4},
            "clock": {"displayValue": "0:00"},
            "homeScore": 108,
            "awayScore": 114,
            "wallclock": "2025-11-13T05:18:12Z",
            "text": "End of Game",
            "type": {"text": "End Game"},
        }
    ],
}


class _AzurePermissionMismatchError(HttpResponseError):
    error_code: str = "AuthorizationPermissionMismatch"


class JobBlobRouteError(RuntimeError):
    """Test double matching the runtime class name checked by ``is_readonly_storage_denial``."""


def _azure_403_permission_mismatch() -> HttpResponseError:
    err = _AzurePermissionMismatchError(
        message=(
            "This request is not authorized to perform this operation using this permission.\n"
            "ErrorCode:AuthorizationPermissionMismatch"
        )
    )
    err.status_code = 403
    return err


def _azure_500_server_error() -> HttpResponseError:
    err = HttpResponseError(message="InternalServerError")
    err.status_code = 500
    return err


def _azure_401_unauthorized() -> HttpResponseError:
    err = HttpResponseError(message="AuthenticationFailed")
    err.status_code = 401
    return err


class _FailingWriteBackend(LocalStorageBackend):
    def __init__(self, root_dir: Path, make_error: Callable[[], Exception]) -> None:
        super().__init__(root_dir=root_dir)
        self._make_error = make_error

    def write_bytes(self, key: str, data: bytes) -> None:
        raise self._make_error()


_READONLY_ERRORS = [
    pytest.param(_azure_403_permission_mismatch, id="azure_403_permission_mismatch"),
    pytest.param(lambda: PermissionError("read-only espn/nba/"), id="permission_error"),
    pytest.param(
        lambda: JobBlobRouteError("blob route refused 'url' (HTTP 403)"),
        id="job_blob_route_403",
    ),
]

_NON_PERMISSION_ERRORS = [
    pytest.param(_azure_500_server_error, HttpResponseError, id="azure_500"),
    pytest.param(_azure_401_unauthorized, HttpResponseError, id="azure_401"),
    pytest.param(
        lambda: RuntimeError("storage transport broken"),
        RuntimeError,
        id="runtime_error",
    ),
    pytest.param(lambda: OSError("No space left on device"), OSError, id="os_error"),
    pytest.param(lambda: ValueError("corrupt payload"), ValueError, id="value_error"),
]


@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("make_error", _READONLY_ERRORS)
def test_load_scoreboard_returns_payload_and_warns_on_readonly_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    refresh: bool,
    make_error: Callable[[], Exception],
) -> None:
    backend = _FailingWriteBackend(tmp_path, make_error)
    monkeypatch.setattr(nba_data_client, "get_storage_backend", lambda: backend)
    monkeypatch.setattr(nba_data_client, "today_et", lambda on=None: _TODAY_DATE)
    monkeypatch.setattr(
        nba_data_client, "fetch_espn_scoreboard", lambda et_date: _SAMPLE_SCOREBOARD
    )

    with caplog.at_level(logging.WARNING, logger=nba_data_client.__name__):
        payload = nba_data_client.load_scoreboard(_PAST_DATE, refresh=refresh)

    assert payload == _SAMPLE_SCOREBOARD
    expected_key = nba_data_client.scoreboard_key(_PAST_DATE)
    assert not backend.exists(expected_key)
    matching = [
        rec
        for rec in caplog.records
        if rec.levelname == "WARNING" and rec.getMessage() == "espn_nba_durable_cache_write_skipped"
    ]
    assert len(matching) == 1
    assert vars(matching[0]).get("key") == expected_key
    assert vars(matching[0]).get("error")


@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("make_error", _READONLY_ERRORS)
def test_load_summary_returns_payload_and_warns_on_readonly_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    refresh: bool,
    make_error: Callable[[], Exception],
) -> None:
    backend = _FailingWriteBackend(tmp_path, make_error)
    monkeypatch.setattr(nba_data_client, "get_storage_backend", lambda: backend)
    monkeypatch.setattr(nba_data_client, "today_et", lambda on=None: _TODAY_DATE)
    monkeypatch.setattr(nba_data_client, "_fetch_summary", lambda event_id: _SAMPLE_SUMMARY)

    with caplog.at_level(logging.WARNING, logger=nba_data_client.__name__):
        payload = nba_data_client.load_summary(_SLUG, _EVENT_ID, refresh=refresh)

    assert payload == _SAMPLE_SUMMARY
    expected_key = nba_data_client.summary_key(_SLUG)
    assert not backend.exists(expected_key)
    matching = [
        rec
        for rec in caplog.records
        if rec.levelname == "WARNING" and rec.getMessage() == "espn_nba_durable_cache_write_skipped"
    ]
    assert len(matching) == 1
    assert vars(matching[0]).get("key") == expected_key
    assert vars(matching[0]).get("error")


def test_window_games_and_skips_succeeds_without_skips_on_readonly_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    backend = _FailingWriteBackend(tmp_path, _azure_403_permission_mismatch)
    monkeypatch.setattr(nba_data_client, "get_storage_backend", lambda: backend)
    monkeypatch.setattr(nba_data_client, "today_et", lambda on=None: _TODAY_DATE)
    monkeypatch.setattr(
        nba_data_client, "fetch_espn_scoreboard", lambda et_date: _SAMPLE_SCOREBOARD
    )

    with caplog.at_level(logging.WARNING, logger=nba_data_client.__name__):
        rows, skipped = nba_data_client.window_games_and_skips(
            _PAST_DATE, "2025-11-13", refresh=False
        )

    assert skipped == []
    assert len(rows) == 1
    assert rows[0]["game_id"] == _SLUG
    assert rows[0]["home_score"] == 108
    assert rows[0]["away_score"] == 114
    assert rows[0]["espn_event_id"] == _EVENT_ID


@pytest.mark.parametrize(("make_error", "expected_exc"), _NON_PERMISSION_ERRORS)
def test_load_scoreboard_still_raises_on_non_permission_storage_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_error: Callable[[], Exception],
    expected_exc: type[Exception],
) -> None:
    backend = _FailingWriteBackend(tmp_path, make_error)
    monkeypatch.setattr(nba_data_client, "get_storage_backend", lambda: backend)
    monkeypatch.setattr(nba_data_client, "today_et", lambda on=None: _TODAY_DATE)
    monkeypatch.setattr(
        nba_data_client, "fetch_espn_scoreboard", lambda et_date: _SAMPLE_SCOREBOARD
    )

    with pytest.raises(expected_exc):
        nba_data_client.load_scoreboard(_PAST_DATE, refresh=False)


@pytest.mark.parametrize(("make_error", "expected_exc"), _NON_PERMISSION_ERRORS)
def test_load_summary_still_raises_on_non_permission_storage_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_error: Callable[[], Exception],
    expected_exc: type[Exception],
) -> None:
    backend = _FailingWriteBackend(tmp_path, make_error)
    monkeypatch.setattr(nba_data_client, "get_storage_backend", lambda: backend)
    monkeypatch.setattr(nba_data_client, "today_et", lambda on=None: _TODAY_DATE)
    monkeypatch.setattr(nba_data_client, "_fetch_summary", lambda event_id: _SAMPLE_SUMMARY)

    with pytest.raises(expected_exc):
        nba_data_client.load_summary(_SLUG, _EVENT_ID, refresh=False)


def test_writable_cache_persists_json_and_serves_subsequent_hit_without_refetch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(nba_data_client, "get_storage_backend", lambda: backend)
    monkeypatch.setattr(nba_data_client, "today_et", lambda on=None: _TODAY_DATE)

    scoreboard_calls = 0

    def _fetch_board(et_date: str) -> EspnScoreboard:
        nonlocal scoreboard_calls
        scoreboard_calls += 1
        return _SAMPLE_SCOREBOARD

    summary_calls = 0

    def _fetch_sum(event_id: str) -> EspnSummary:
        nonlocal summary_calls
        summary_calls += 1
        return _SAMPLE_SUMMARY

    monkeypatch.setattr(nba_data_client, "fetch_espn_scoreboard", _fetch_board)
    monkeypatch.setattr(nba_data_client, "_fetch_summary", _fetch_sum)

    board_first = nba_data_client.load_scoreboard(_PAST_DATE, refresh=False)
    board_second = nba_data_client.load_scoreboard(_PAST_DATE, refresh=False)
    assert board_first == _SAMPLE_SCOREBOARD
    assert board_second == _SAMPLE_SCOREBOARD
    assert scoreboard_calls == 1
    board_key = nba_data_client.scoreboard_key(_PAST_DATE)
    assert json.loads(backend.read_bytes(board_key).decode("utf-8")) == _SAMPLE_SCOREBOARD

    summary_first = nba_data_client.load_summary(_SLUG, _EVENT_ID, refresh=False)
    summary_second = nba_data_client.load_summary(_SLUG, _EVENT_ID, refresh=False)
    assert summary_first == _SAMPLE_SUMMARY
    assert summary_second == _SAMPLE_SUMMARY
    assert summary_calls == 1
    sum_key = nba_data_client.summary_key(_SLUG)
    assert json.loads(backend.read_bytes(sum_key).decode("utf-8")) == _SAMPLE_SUMMARY


def test_load_scoreboard_today_does_not_persist_incomplete_date(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    monkeypatch.setattr(nba_data_client, "get_storage_backend", lambda: backend)
    monkeypatch.setattr(nba_data_client, "today_et", lambda on=None: _TODAY_DATE)
    monkeypatch.setattr(
        nba_data_client, "fetch_espn_scoreboard", lambda et_date: _SAMPLE_SCOREBOARD
    )

    payload = nba_data_client.load_scoreboard(_TODAY_DATE, refresh=False)

    assert payload == _SAMPLE_SCOREBOARD
    assert not backend.exists(nba_data_client.scoreboard_key(_TODAY_DATE))

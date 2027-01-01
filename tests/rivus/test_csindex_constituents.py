"""HTTP safety limits for the CSIndex constituent workbook client."""

from __future__ import annotations

import datetime as dt
import io
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast, override

import pandas as pd
import pytest
import requests
from requests.adapters import BaseAdapter

from rivus.adapters.local import csindex_constituents as constituents
from rivus.adapters.local.http_retry import (
    DEFAULT_CHUNK_BYTES,
    HttpAccessBlockedError,
    HttpBlockReason,
    _peek_bounded_prefix,
    retry_with_budget,
)


@dataclass(frozen=True)
class _StubSpec:
    status_code: int
    raw_bytes: bytes = b""
    headers: Mapping[str, str] | None = None


class _TrackingBytesIO(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.bytes_read = 0
        self.was_closed = False

    def read(self, size: int | None = -1) -> bytes:
        chunk = super().read(size)
        self.bytes_read += len(chunk)
        return chunk

    def close(self) -> None:
        self.was_closed = True
        super().close()

    def release_conn(self) -> None:
        self.was_closed = True


class _StubAdapter(BaseAdapter):
    def __init__(self, specs: list[_StubSpec]) -> None:
        super().__init__()
        self._specs = list(specs)
        self.calls: list[tuple[str | None, str | None]] = []
        self.request_headers: list[dict[str, str]] = []
        self.streams: list[bool] = []
        self.verifies: list[bool | str] = []
        self.raw_handles: list[_TrackingBytesIO] = []

    @override
    def send(
        self,
        request: requests.PreparedRequest,
        stream: bool = False,
        timeout: float | tuple[float, float] | tuple[float, None] | None = None,
        verify: bool | str = True,
        cert: bytes | str | tuple[bytes | str, bytes | str] | None = None,
        proxies: object = None,
    ) -> requests.Response:
        del timeout, cert, proxies
        self.calls.append((request.method, request.url))
        self.request_headers.append(dict(request.headers))
        self.streams.append(stream)
        self.verifies.append(verify)
        spec = self._specs.pop(0)
        response = requests.Response()
        response.status_code = spec.status_code
        response.url = request.url or ""
        response.request = request
        if spec.headers:
            response.headers.update(spec.headers)
        raw = _TrackingBytesIO(spec.raw_bytes)
        self.raw_handles.append(raw)
        response.raw = raw
        return response

    def close(self) -> None:
        return None


def _workbook_bytes() -> bytes:
    rows = [
        [
            "20261215",
            "000300",
            "沪深300",
            "CSI 300",
            "1",
            "平安银行",
            "Ping An",
            "深圳证券交易所",
            "SZ",
        ],
        [
            "20261215",
            "000300",
            "沪深300",
            "CSI 300",
            "600519",
            "贵州茅台",
            "Moutai",
            "上海证券交易所",
            "SH",
        ],
    ]
    buf = io.BytesIO()
    pd.DataFrame(rows, columns=list("abcdefghi")).to_excel(buf, index=False)
    return buf.getvalue()


def _session_with(specs: list[_StubSpec]) -> tuple[requests.Session, _StubAdapter]:
    session = requests.Session()
    adapter = _StubAdapter(specs)
    session.mount("https://", adapter)
    return session, adapter


def test_fetch_constituent_list_streams_verifies_tls_and_parses_workbook() -> None:
    session, adapter = _session_with(
        [
            _StubSpec(
                200,
                raw_bytes=_workbook_bytes(),
                headers={"Content-Type": "application/vnd.ms-excel"},
            )
        ]
    )
    with session:
        result = constituents.fetch_constituent_list("300", session=session)
    assert result.index_code == "300"
    assert result.list_date == dt.date(2026, 12, 15)
    assert result.members == ("000001.SZ", "600519.SH")
    assert adapter.streams == [True]
    assert adapter.verifies == [True]
    assert adapter.request_headers[0].get("Accept-Encoding") == "identity"
    assert adapter.raw_handles[0].was_closed


@pytest.mark.parametrize("status_code", [500, 502, 503])
def test_fetch_constituent_list_does_not_retry_5xx(status_code: int) -> None:
    session, adapter = _session_with(
        [_StubSpec(status_code), _StubSpec(200, raw_bytes=_workbook_bytes())]
    )
    with session, pytest.raises(RuntimeError, match="failed after 1 attempt"):
        constituents.fetch_constituent_list("300", session=session)
    assert len(adapter.calls) == 1
    assert adapter.raw_handles[0].was_closed


def test_fetch_constituent_list_does_not_retry_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def timeout_request(*_args: object, **_kwargs: object) -> requests.Response:
        nonlocal calls
        calls += 1
        raise requests.exceptions.ReadTimeout("timed out")

    session = requests.Session()
    monkeypatch.setattr(session, "request", timeout_request)
    with session, pytest.raises(RuntimeError, match="failed after 1 attempt"):
        constituents.fetch_constituent_list("300", session=session)
    assert calls == 1


@pytest.mark.parametrize(
    ("spec", "expected_reason", "expected_status"),
    [
        (_StubSpec(403, raw_bytes=b"Forbidden"), HttpBlockReason.HTTP_403, 403),
        (_StubSpec(429, raw_bytes=b"Too Many Requests"), HttpBlockReason.HTTP_429, 429),
        (
            _StubSpec(
                503,
                raw_bytes=b"challenge",
                headers={"cf-mitigated": "challenge, extra"},
            ),
            HttpBlockReason.CHALLENGE_RESPONSE,
            503,
        ),
        (
            _StubSpec(
                503,
                raw_bytes=b"<html><body>Checking your browser before accessing...</body></html>",
                headers={"Content-Type": "text/html"},
            ),
            HttpBlockReason.CHALLENGE_RESPONSE,
            503,
        ),
        (
            _StubSpec(
                200,
                raw_bytes=(
                    b"\xef\xbb\xbf<!doctype\thtml><html><title>Just a moment...</title></html>"
                ),
                headers={"Content-Type": "application/vnd.ms-excel"},
            ),
            HttpBlockReason.CHALLENGE_RESPONSE,
            200,
        ),
        (
            _StubSpec(
                200,
                raw_bytes=b"<!-- waf --><html><script>x()</script></html>",
                headers={"Content-Type": "application/octet-stream"},
            ),
            HttpBlockReason.CHALLENGE_RESPONSE,
            200,
        ),
        (
            _StubSpec(
                200,
                raw_bytes=b"<html><body>Please enable JavaScript and cookies</body></html>",
                headers={"Content-Type": "text/html"},
            ),
            HttpBlockReason.CHALLENGE_RESPONSE,
            200,
        ),
        (
            _StubSpec(
                200,
                raw_bytes=(
                    b'<html><head><meta http-equiv="refresh" content="0;url=/verify"></head></html>'
                ),
                headers={"Content-Type": "text/html"},
            ),
            HttpBlockReason.CHALLENGE_RESPONSE,
            200,
        ),
        (
            _StubSpec(
                200,
                raw_bytes=b"window.__cf_chl_opt={};",
                headers={"Content-Type": "application/x-javascript"},
            ),
            HttpBlockReason.CHALLENGE_RESPONSE,
            200,
        ),
        (
            _StubSpec(
                200,
                raw_bytes=b"window.__cf_chl_opt={};",
                headers={"Content-Type": "text/plain"},
            ),
            HttpBlockReason.CHALLENGE_RESPONSE,
            200,
        ),
        (
            _StubSpec(
                200,
                raw_bytes=b"<!DOCTYPE html><html>"
                + b" " * 4200
                + b"<script>verify()</script></html>",
                headers={"Content-Type": "text/html"},
            ),
            HttpBlockReason.CHALLENGE_RESPONSE,
            200,
        ),
    ],
)
def test_fetch_constituent_list_stops_immediately_on_block_or_challenge(
    spec: _StubSpec,
    expected_reason: HttpBlockReason,
    expected_status: int,
) -> None:
    session, adapter = _session_with([spec, _StubSpec(200, raw_bytes=_workbook_bytes())])
    with session, pytest.raises(HttpAccessBlockedError) as exc_info:
        constituents.fetch_constituent_list("300", session=session)
    assert exc_info.value.reason is expected_reason
    assert exc_info.value.status_code == expected_status
    assert "http_access_blocked" in str(exc_info.value)
    assert f"reason={expected_reason.value}" in str(exc_info.value)
    assert "unavailable" in str(exc_info.value)
    assert len(adapter.calls) == 1
    assert adapter.raw_handles[0].was_closed


def test_fetch_constituent_list_does_not_retry_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def broken_request(*_args: object, **_kwargs: object) -> requests.Response:
        nonlocal calls
        calls += 1
        raise requests.exceptions.ConnectionError("reset")

    session = requests.Session()
    monkeypatch.setattr(session, "request", broken_request)
    with session, pytest.raises(RuntimeError, match="failed after 1 attempt"):
        constituents.fetch_constituent_list("300", session=session)
    assert calls == 1


def test_fetch_constituent_list_default_session_drops_cookies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _workbook_bytes()
    adapter = _StubAdapter(
        [
            _StubSpec(200, raw_bytes=payload, headers={"Set-Cookie": "SESSIONID=abc; Path=/"}),
            _StubSpec(200, raw_bytes=payload),
        ]
    )
    created: list[requests.Session] = []
    real_session_cls = requests.Session

    def _make_session() -> requests.Session:
        s = real_session_cls()
        s.mount("https://", adapter)
        created.append(s)
        return s

    monkeypatch.setattr(constituents.requests, "Session", _make_session)
    constituents.fetch_constituent_list("300")
    constituents.fetch_constituent_list("300")
    assert len(adapter.request_headers) == 2
    assert "Cookie" not in adapter.request_headers[1]
    assert len(created[0].cookies) == 0
    assert len(created[1].cookies) == 0


def test_fetch_constituent_list_disables_and_refuses_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_allow_redirects: list[object] = []
    session, adapter = _session_with(
        [
            _StubSpec(
                302,
                headers={"Location": "https://other.example/000300cons.xls"},
            )
        ]
    )
    original_request = session.request

    def recording_request(
        method: str | bytes,
        url: str | bytes,
        **kwargs: object,
    ) -> requests.Response:
        seen_allow_redirects.append(kwargs.get("allow_redirects"))
        assert isinstance(method, str) and isinstance(url, str)
        return original_request(
            method,
            url,
            allow_redirects=bool(kwargs.get("allow_redirects")),
            verify=bool(kwargs.get("verify", True)),
            stream=bool(kwargs.get("stream", False)),
        )

    monkeypatch.setattr(session, "request", recording_request)
    with session, pytest.raises(RuntimeError, match="Unexpected HTTP redirect 302"):
        constituents.fetch_constituent_list("300", session=session)
    assert seen_allow_redirects == [False]
    assert len(adapter.calls) == 1
    assert adapter.raw_handles[0].was_closed


def test_fetch_constituent_list_rejects_non_identity_encoding_and_oversized_stream() -> None:
    enc_session, enc_adapter = _session_with(
        [_StubSpec(200, raw_bytes=_workbook_bytes(), headers={"Content-Encoding": "gzip"})]
    )
    with enc_session, pytest.raises(RuntimeError, match="Unexpected Content-Encoding"):
        constituents.fetch_constituent_list("300", session=enc_session)
    assert enc_adapter.raw_handles[0].was_closed

    header_session, header_adapter = _session_with(
        [
            _StubSpec(
                200,
                raw_bytes=b"x",
                headers={"Content-Length": str(constituents._MAX_RESPONSE_BYTES + 1)},
            )
        ]
    )
    with header_session, pytest.raises(RuntimeError, match="exceeds"):
        constituents.fetch_constituent_list("300", session=header_session)
    assert header_adapter.raw_handles[0].bytes_read == 0
    assert header_adapter.raw_handles[0].was_closed

    oversized = b"x" * (constituents._MAX_RESPONSE_BYTES + 256 * 1024)
    stream_session, stream_adapter = _session_with([_StubSpec(200, raw_bytes=oversized)])
    with stream_session, pytest.raises(RuntimeError, match="exceeds"):
        constituents.fetch_constituent_list("300", session=stream_session)
    assert stream_adapter.raw_handles[0].was_closed
    assert stream_adapter.raw_handles[0].bytes_read <= (
        constituents._MAX_RESPONSE_BYTES + DEFAULT_CHUNK_BYTES
    )


@pytest.mark.parametrize(
    "raw_length",
    [
        "abc",
        "10, 10",
        "9" * 5000,
        "123\n",
        "\n123",
        "123\r",
        "123\r\n",
        "123\v",
        "123\f",
        "123\u00a0",
    ],
)
def test_fetch_constituent_list_rejects_malformed_content_length(raw_length: str) -> None:
    session, adapter = _session_with(
        [_StubSpec(200, raw_bytes=b"x", headers={"Content-Length": raw_length})]
    )
    with session, pytest.raises(RuntimeError, match="Malformed Content-Length"):
        constituents.fetch_constituent_list("300", session=session)
    assert adapter.raw_handles[0].bytes_read == 0
    assert adapter.raw_handles[0].was_closed


@pytest.mark.parametrize(
    "encoding",
    ["identity\n", "\nidentity", "identity\r", "identity\r\n", "identity\v", "identity\f"],
)
def test_fetch_constituent_list_rejects_non_ows_content_encoding(encoding: str) -> None:
    session, adapter = _session_with(
        [_StubSpec(200, raw_bytes=_workbook_bytes(), headers={"Content-Encoding": encoding})]
    )
    with session, pytest.raises(RuntimeError, match="Unexpected Content-Encoding"):
        constituents.fetch_constituent_list("300", session=session)
    assert adapter.raw_handles[0].was_closed

    response = requests.Response()
    response.headers["Content-Encoding"] = encoding
    response.raw = _TrackingBytesIO(b"<html>captcha</html>")
    assert _peek_bounded_prefix(response, 64) == b""


def test_fetch_constituent_list_accepts_rfc9110_ows_in_content_headers() -> None:
    payload = _workbook_bytes()
    session, adapter = _session_with(
        [
            _StubSpec(
                200,
                raw_bytes=payload,
                headers={
                    "Content-Encoding": " \tidentity\t ",
                    "Content-Length": f" \t{len(payload)}\t ",
                },
            )
        ]
    )
    with session:
        result = constituents.fetch_constituent_list("300", session=session)
    assert result.members == ("000001.SZ", "600519.SH")
    assert adapter.raw_handles[0].was_closed

    response = requests.Response()
    response.headers["Content-Encoding"] = " \tidentity\t "
    response.raw = _TrackingBytesIO(b"hello")
    assert _peek_bounded_prefix(response, 64) == b"hello"


@pytest.mark.parametrize("bad_max_retries", [True, False, 1.5])
def test_retry_with_budget_rejects_bool_and_non_int_max_retries(bad_max_retries: object) -> None:
    calls = 0

    def once() -> int:
        nonlocal calls
        calls += 1
        return 1

    with pytest.raises(TypeError, match="max_retries must be an int"):
        retry_with_budget(
            once,
            transient=(RuntimeError,),
            deadline=0.0,
            label="test",
            max_retries=cast(int, bad_max_retries),
        )
    assert calls == 0


def test_fetch_constituent_list_accepts_mislabeled_excel_workbook() -> None:
    session, adapter = _session_with(
        [
            _StubSpec(
                200,
                raw_bytes=_workbook_bytes(),
                headers={"Content-Type": "text/html"},
            )
        ]
    )
    with session:
        result = constituents.fetch_constituent_list("300", session=session)
    assert result.members == ("000001.SZ", "600519.SH")
    assert adapter.raw_handles[0].was_closed

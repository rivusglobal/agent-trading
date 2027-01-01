"""CSI verified rebalance announcements and announcement-backed effective dates."""

from __future__ import annotations

import datetime as dt
import io
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import override

import pytest
import requests
from requests.adapters import BaseAdapter

from rivus.adapters.local import csindex_announcements as announcements
from rivus.adapters.local.csindex_announcements import (
    fetch_rebalance_notices,
    parse_rebalance_notice,
)
from rivus.adapters.local.http_retry import (
    DEFAULT_CHUNK_BYTES,
    HttpAccessBlockedError,
    HttpBlockReason,
)
from rivus.core.market_data.catalog import csi_membership
from rivus.core.market_data.catalog.csi_membership import (
    ChangeCounts,
    MembershipListError,
    MembershipSource,
    MembershipSpan,
    MembershipStamp,
    RebalanceNotice,
    announced_change,
    apply_constituent_list,
    membership_diff,
    rebalance_effective_date,
)

NOTICE_TITLE = "关于沪深300、中证500、中证1000、中证A500等指数定期调整结果的公告"
NOTICE_HTML = (
    "<p>根据指数规则，经指数专家委员会审议，中证指数有限公司决定调整沪深300、中证500等指数样本，"
    "于2026年12月11日收市后生效。其中&nbsp;沪深300指数更换 30 只样本，"
    "中证500指数更换50只样本。</p>"
)


@dataclass(frozen=True)
class _StubResponseSpec:
    status_code: int
    payload: object = None
    raw_bytes: bytes | None = None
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
    def __init__(self, responses: list[_StubResponseSpec | tuple[int, object]]) -> None:
        super().__init__()
        self._responses: list[_StubResponseSpec] = [
            item if isinstance(item, _StubResponseSpec) else _StubResponseSpec(item[0], item[1])
            for item in responses
        ]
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
        spec = self._responses.pop(0)
        response = requests.Response()
        response.status_code = spec.status_code
        response.url = request.url or ""
        response.request = request
        if spec.headers:
            response.headers.update(spec.headers)
        body = (
            spec.raw_bytes
            if spec.raw_bytes is not None
            else json.dumps(spec.payload).encode("utf-8")
        )
        raw = _TrackingBytesIO(body)
        self.raw_handles.append(raw)
        response.raw = raw
        return response

    def close(self) -> None:
        return None


def _session_with(
    responses: list[_StubResponseSpec | tuple[int, object]],
) -> tuple[requests.Session, _StubAdapter]:
    session = requests.Session()
    adapter = _StubAdapter(responses)
    session.mount("https://", adapter)
    return session, adapter


def _sample_spans() -> tuple[MembershipSpan, ...]:
    return (
        MembershipSpan(
            index_code="300",
            instrument_id="ashare_equity:600000.SH",
            effective_from=dt.date(2026, 6, 15),
            effective_to=None,
            source=MembershipSource.SEED_REBALANCE,
            announced_at=None,
        ),
        MembershipSpan(
            index_code="300",
            instrument_id="ashare_equity:600519.SH",
            effective_from=dt.date(2026, 6, 15),
            effective_to=None,
            source=MembershipSource.SEED_REBALANCE,
            announced_at=None,
        ),
    )


def test_parse_rebalance_notice_extracts_dates_and_counts() -> None:
    notice = parse_rebalance_notice(NOTICE_TITLE, NOTICE_HTML, "2026-11-27")
    assert notice == RebalanceNotice(
        announced_at=dt.date(2026, 11, 27),
        after_close=dt.date(2026, 12, 11),
        changed=(("300", 30), ("500", 50)),
    )


@pytest.mark.parametrize(
    ("title", "content", "published"),
    [
        ("关于沪深300等指数样本临时调整的公告", "决定自退市日起调整沪深300指数。", "2026-11-27"),
        (NOTICE_TITLE, "于2026年12月11日收市后生效。其中沪深300指数更换30只样本。", "2026-11-27"),
        (
            NOTICE_TITLE,
            "另行通知。其中沪深300指数更换30只样本，中证500指数更换50只样本。",
            "2026-11-27",
        ),
        (
            NOTICE_TITLE,
            (
                "于2026年12月11日收市后生效，另于2026年12月18日收市后生效。"
                "沪深300指数更换30只样本，中证500指数更换50只样本。"
            ),
            "2026-11-27",
        ),
        (
            NOTICE_TITLE,
            (
                "于2026年12月11日收市后生效。沪深300指数更换30只样本，"
                "沪深300指数更换25只样本，中证500指数更换50只样本。"
            ),
            "2026-11-27",
        ),
        (
            NOTICE_TITLE,
            "于2026年12月11日收市后生效。沪深300指数更换0只样本，中证500指数更换50只样本。",
            "2026-11-27",
        ),
        # Retroactive announcement (published after after_close) is rejected for PIT causality.
        (NOTICE_TITLE, NOTICE_HTML, "2026-12-20"),
    ],
)
def test_parse_rebalance_notice_ignores_non_scheduled_ambiguous_or_retroactive_notices(
    title: str, content: str, published: str
) -> None:
    assert parse_rebalance_notice(title, content, published) is None


def test_parse_rebalance_notice_linear_time_on_unclosed_angle_brackets() -> None:
    adversarial = "<" * 30_000
    start = time.perf_counter()
    assert parse_rebalance_notice(NOTICE_TITLE, adversarial, "2026-11-27") is None
    assert parse_rebalance_notice("其他公告", adversarial, "2026-11-27") is None
    elapsed = time.perf_counter() - start
    assert elapsed < 0.05


def test_fetch_rebalance_notices_uses_streaming_identity_tls_and_closes_responses() -> None:
    session, adapter = _session_with(
        [
            (
                200,
                {
                    "data": [
                        {"id": 1001, "title": "其他公告"},
                        {"id": "3006324", "title": NOTICE_TITLE},
                    ]
                },
            ),
            (
                200,
                {
                    "data": {
                        "title": NOTICE_TITLE,
                        "content": NOTICE_HTML,
                        "publishDate": "2026-11-27",
                    }
                },
            ),
        ]
    )
    with session:
        notices = fetch_rebalance_notices(session)
    assert notices == (
        RebalanceNotice(
            announced_at=dt.date(2026, 11, 27),
            after_close=dt.date(2026, 12, 11),
            changed=(("300", 30), ("500", 50)),
        ),
    )
    assert all(
        url is not None and url.startswith("https://www.csindex.com.cn/")
        for _, url in adapter.calls
    )
    assert adapter.calls[-1] == (
        "GET",
        "https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementById?id=3006324",
    )
    assert all(stream is True for stream in adapter.streams)
    assert all(verify is True for verify in adapter.verifies)
    assert all(headers.get("Accept-Encoding") == "identity" for headers in adapter.request_headers)
    assert all(handle.was_closed for handle in adapter.raw_handles)


@pytest.mark.parametrize("status_code", [500, 502, 503])
def test_fetch_rebalance_notices_does_not_retry_5xx(status_code: int) -> None:
    session, adapter = _session_with([(status_code, {"data": []}), (200, {"data": []})])
    with session, pytest.raises(RuntimeError, match="failed after 1 attempt"):
        fetch_rebalance_notices(session)
    assert len(adapter.calls) == 1
    assert all(handle.was_closed for handle in adapter.raw_handles)


def test_fetch_rebalance_notices_does_not_retry_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def timeout_request(*_args: object, **_kwargs: object) -> requests.Response:
        nonlocal calls
        calls += 1
        raise requests.exceptions.ReadTimeout("timed out")

    session = requests.Session()
    monkeypatch.setattr(session, "request", timeout_request)
    with session, pytest.raises(RuntimeError, match="failed after 1 attempt"):
        fetch_rebalance_notices(session)
    assert calls == 1


def test_fetch_rebalance_notices_does_not_retry_connection_error(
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
        fetch_rebalance_notices(session)
    assert calls == 1


def test_fetch_rebalance_notices_passes_stateless_safety_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[object, object, object]] = []
    session, adapter = _session_with([(200, {"data": []})])
    original_request = session.request

    def recording_request(
        method: str | bytes,
        url: str | bytes,
        **kwargs: object,
    ) -> requests.Response:
        seen.append((kwargs.get("allow_redirects"), kwargs.get("verify"), kwargs.get("timeout")))
        assert isinstance(method, str) and isinstance(url, str)
        return original_request(
            method,
            url,
            allow_redirects=bool(kwargs.get("allow_redirects")),
            verify=bool(kwargs.get("verify", True)),
            stream=bool(kwargs.get("stream", False)),
        )

    monkeypatch.setattr(session, "request", recording_request)
    with session:
        assert fetch_rebalance_notices(session) == ()
    assert len(seen) == 1
    allow_redirects, verify, timeout = seen[0]
    assert allow_redirects is False
    assert verify is True
    assert isinstance(timeout, float) and 0 < timeout <= 30.0
    assert adapter.raw_handles[0].was_closed


def test_fetch_rebalance_notices_stops_detail_loop_immediately_on_block() -> None:
    session, adapter = _session_with(
        [
            (
                200,
                {
                    "data": [
                        {"id": 1001, "title": NOTICE_TITLE},
                        {"id": 1002, "title": NOTICE_TITLE},
                    ]
                },
            ),
            _StubResponseSpec(429, raw_bytes=b"Too Many Requests"),
            (
                200,
                {
                    "data": {
                        "title": NOTICE_TITLE,
                        "content": NOTICE_HTML,
                        "publishDate": "2026-11-27",
                    }
                },
            ),
        ]
    )
    with session, pytest.raises(HttpAccessBlockedError) as exc_info:
        fetch_rebalance_notices(session)
    assert exc_info.value.reason is HttpBlockReason.HTTP_429
    assert exc_info.value.status_code == 429
    assert len(adapter.calls) == 2
    assert all(handle.was_closed for handle in adapter.raw_handles)


def test_fetch_rebalance_notices_ignores_challenge_words_in_mislabeled_json() -> None:
    session, adapter = _session_with(
        [
            _StubResponseSpec(
                200,
                payload={"data": [{"id": 1001, "title": "captcha akamai note"}]},
                headers={"Content-Type": "text/html"},
            )
        ]
    )
    with session:
        assert fetch_rebalance_notices(session) == ()
    assert all(handle.was_closed for handle in adapter.raw_handles)


@pytest.mark.parametrize(
    ("spec", "expected_reason", "expected_status"),
    [
        (_StubResponseSpec(403, raw_bytes=b"Forbidden"), HttpBlockReason.HTTP_403, 403),
        (_StubResponseSpec(429, raw_bytes=b"Too Many Requests"), HttpBlockReason.HTTP_429, 429),
        (
            _StubResponseSpec(
                503,
                raw_bytes=b"challenge",
                headers={"cf-mitigated": "challenge"},
            ),
            HttpBlockReason.CHALLENGE_RESPONSE,
            503,
        ),
        (
            _StubResponseSpec(
                200,
                raw_bytes=b"<!DOCTYPE html><html><title>Just a moment...</title></html>",
                headers={"Content-Type": "text/html; charset=utf-8"},
            ),
            HttpBlockReason.CHALLENGE_RESPONSE,
            200,
        ),
    ],
)
def test_fetch_rebalance_notices_stops_immediately_on_block_or_challenge(
    spec: _StubResponseSpec,
    expected_reason: HttpBlockReason,
    expected_status: int,
) -> None:
    session, adapter = _session_with([spec, (200, {"data": []})])
    with session, pytest.raises(HttpAccessBlockedError) as exc_info:
        fetch_rebalance_notices(session)
    assert exc_info.value.reason is expected_reason
    assert exc_info.value.status_code == expected_status
    assert "http_access_blocked" in str(exc_info.value)
    assert f"reason={expected_reason.value}" in str(exc_info.value)
    assert len(adapter.calls) == 1
    assert all(handle.was_closed for handle in adapter.raw_handles)


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"wrong": []},
        {"data": "not-a-list"},
        {"data": [{"id": True, "title": NOTICE_TITLE}]},
        {"data": [{"id": -5, "title": NOTICE_TITLE}]},
        {"data": [{"id": 0, "title": NOTICE_TITLE}]},
        {"data": [{"id": 10**18, "title": NOTICE_TITLE}]},
        {"data": [{"id": "+42", "title": NOTICE_TITLE}]},
        {"data": [{"id": "007", "title": NOTICE_TITLE}]},
        {"data": [{"id": "1_000", "title": NOTICE_TITLE}]},
        {"data": [{"id": "١٢٣", "title": NOTICE_TITLE}]},
        {"data": [{"id": "9" * 4000, "title": NOTICE_TITLE}]},
    ],
)
def test_fetch_rebalance_notices_wraps_malformed_payload_and_ids_as_runtime_error(
    bad_payload: object,
) -> None:
    session, adapter = _session_with([(200, bad_payload)])
    with session, pytest.raises(RuntimeError, match="CSIndex announcements unavailable"):
        fetch_rebalance_notices(session)
    assert all(handle.was_closed for handle in adapter.raw_handles)


def test_fetch_rebalance_notices_rejects_non_identity_encoding_and_oversized_responses() -> None:
    for encoding in ("gzip", "br", "deflate", "gzip, identity"):
        session, adapter = _session_with(
            [_StubResponseSpec(200, payload={"data": []}, headers={"Content-Encoding": encoding})]
        )
        with session, pytest.raises(RuntimeError, match="Unexpected Content-Encoding"):
            fetch_rebalance_notices(session)
        assert all(handle.was_closed for handle in adapter.raw_handles)

    header_session, header_adapter = _session_with(
        [
            _StubResponseSpec(
                200,
                raw_bytes=b'{"data": []}',
                headers={"Content-Length": str(announcements._MAX_RESPONSE_BYTES + 1)},
            )
        ]
    )
    with header_session, pytest.raises(RuntimeError, match="exceeds"):
        fetch_rebalance_notices(header_session)
    assert header_adapter.raw_handles[0].bytes_read == 0
    assert header_adapter.raw_handles[0].was_closed

    bad_len_session, _ = _session_with(
        [_StubResponseSpec(200, raw_bytes=b'{"data": []}', headers={"Content-Length": "abc"})]
    )
    with bad_len_session, pytest.raises(RuntimeError, match="Malformed Content-Length"):
        fetch_rebalance_notices(bad_len_session)

    oversized_body = b"x" * (announcements._MAX_RESPONSE_BYTES + 256 * 1024)
    stream_session, stream_adapter = _session_with(
        [_StubResponseSpec(200, raw_bytes=oversized_body)]
    )
    with stream_session, pytest.raises(RuntimeError, match="exceeds"):
        fetch_rebalance_notices(stream_session)
    assert stream_adapter.raw_handles[0].was_closed
    assert stream_adapter.raw_handles[0].bytes_read <= (
        announcements._MAX_RESPONSE_BYTES + DEFAULT_CHUNK_BYTES
    )


def test_fetch_rebalance_notices_shares_single_retry_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    times = iter([100.0, 100.0, 100.0, 260.0])
    monkeypatch.setattr(announcements.time, "monotonic", lambda: next(times, 260.0))
    session, adapter = _session_with(
        [
            (200, {"data": [{"id": 3006324, "title": NOTICE_TITLE}]}),
            (
                200,
                {
                    "data": {
                        "title": NOTICE_TITLE,
                        "content": NOTICE_HTML,
                        "publishDate": "2026-11-27",
                    }
                },
            ),
        ]
    )
    with session, pytest.raises(RuntimeError, match="budget exhausted"):
        fetch_rebalance_notices(session)
    assert len(adapter.calls) == 1


def test_fetch_rebalance_notices_default_session_is_stateless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _StubAdapter(
        [
            _StubResponseSpec(
                200,
                payload={"data": [{"id": 3006324, "title": NOTICE_TITLE}]},
                headers={"Set-Cookie": "SESSIONID=secret; Path=/"},
            ),
            _StubResponseSpec(
                200,
                payload={
                    "data": {
                        "title": NOTICE_TITLE,
                        "content": NOTICE_HTML,
                        "publishDate": "2026-11-27",
                    }
                },
            ),
        ]
    )
    real_session_cls = requests.Session

    def _make_session() -> requests.Session:
        created = real_session_cls()
        created.mount("https://", adapter)
        return created

    monkeypatch.setattr(announcements.requests, "Session", _make_session)
    notices = fetch_rebalance_notices()
    assert len(notices) == 1
    assert len(adapter.request_headers) == 2
    assert "Cookie" not in adapter.request_headers[1]


def test_fetch_rebalance_notices_caps_detail_fetches_and_rejects_redirects() -> None:
    many_rows = [{"id": idx + 1, "title": NOTICE_TITLE} for idx in range(30)]
    detail = {
        "title": NOTICE_TITLE,
        "content": NOTICE_HTML,
        "publishDate": "2026-11-27",
    }
    responses = [(200, {"data": many_rows}), *([(200, {"data": detail})] * 20)]
    session, adapter = _session_with(responses)
    with session:
        notices = fetch_rebalance_notices(session)
    assert len(notices) == 20
    assert len(adapter.calls) == 21

    redirect_session, redirect_adapter = _session_with(
        [
            _StubResponseSpec(
                302,
                headers={"Location": "https://other.example/announcements"},
            )
        ]
    )
    with redirect_session, pytest.raises(RuntimeError, match="Unexpected HTTP redirect"):
        fetch_rebalance_notices(redirect_session)
    assert all(handle.was_closed for handle in redirect_adapter.raw_handles)


def test_pit_causal_invariants_and_notice_validation() -> None:
    with pytest.raises(ValueError, match="announced_at"):
        RebalanceNotice(
            announced_at=dt.date(2026, 12, 20),
            after_close=dt.date(2026, 12, 11),
            changed=(("300", 30),),
        )
    with pytest.raises(ValueError, match="duplicate index code"):
        RebalanceNotice(
            announced_at=dt.date(2026, 11, 27),
            after_close=dt.date(2026, 12, 11),
            changed=(("300", 30), ("300", 25)),
        )
    with pytest.raises(ValueError, match="positive"):
        RebalanceNotice(
            announced_at=dt.date(2026, 11, 27),
            after_close=dt.date(2026, 12, 11),
            changed=(("300", 0),),
        )

    with pytest.raises(ValueError, match="announced_at"):
        MembershipStamp(
            effective=dt.date(2026, 12, 14),
            source=MembershipSource.CSINDEX_DIFF,
            announced_at=dt.date(2026, 12, 20),
        )
    same_day = MembershipStamp(
        effective=dt.date(2026, 12, 14),
        source=MembershipSource.CSINDEX_DIFF,
        announced_at=dt.date(2026, 12, 14),
    )
    assert same_day.announced_at == same_day.effective

    spans = _sample_spans()
    bypassed_stamp = object.__new__(MembershipStamp)
    object.__setattr__(bypassed_stamp, "effective", dt.date(2026, 12, 14))
    object.__setattr__(bypassed_stamp, "source", MembershipSource.CSINDEX_DIFF)
    object.__setattr__(bypassed_stamp, "announced_at", dt.date(2026, 12, 20))
    with pytest.raises(MembershipListError, match="announced_at"):
        apply_constituent_list(
            spans,
            index_code="300",
            members=("600519.SH", "000001.SZ"),
            stamp=bypassed_stamp,
        )

    bypassed_notice = object.__new__(RebalanceNotice)
    object.__setattr__(bypassed_notice, "announced_at", dt.date(2026, 12, 20))
    object.__setattr__(bypassed_notice, "after_close", dt.date(2026, 12, 11))
    object.__setattr__(bypassed_notice, "changed", (("300", 1),))
    assert (
        announced_change(
            spans,
            "300",
            counts=ChangeCounts(1, 1),
            list_date=dt.date(2026, 12, 15),
            notices=(bypassed_notice,),
        )
        is None
    )


def test_session_after_and_announced_change_handle_extreme_dates() -> None:
    with pytest.raises(ValueError, match="calendar bounds"):
        csi_membership._session_after(dt.date.max)
    with pytest.raises(ValueError, match="calendar bounds"):
        csi_membership._session_after(dt.date(2100, 12, 31))
    with pytest.raises(ValueError, match="calendar bounds"):
        csi_membership._session_after(dt.date(1989, 1, 1))
    with pytest.raises(ValueError, match="calendar bounds"):
        rebalance_effective_date(2101, 12)

    spans = _sample_spans()
    extreme_future = RebalanceNotice(
        announced_at=dt.date(2099, 11, 1),
        after_close=dt.date.max,
        changed=(("300", 1),),
    )
    extreme_past = RebalanceNotice(
        announced_at=dt.date(1988, 11, 1),
        after_close=dt.date(1988, 12, 1),
        changed=(("300", 1),),
    )
    assert (
        announced_change(
            spans,
            "300",
            counts=ChangeCounts(1, 1),
            list_date=dt.date(2026, 12, 15),
            notices=(extreme_future, extreme_past),
        )
        is None
    )


def test_membership_diff_and_announced_change_verification() -> None:
    spans = _sample_spans()
    added, removed = membership_diff(spans, "300", ("600519.SH", "000001.SZ"))
    assert added == frozenset({"ashare_equity:000001.SZ"})
    assert removed == frozenset({"ashare_equity:600000.SH"})

    notice = RebalanceNotice(
        announced_at=dt.date(2026, 11, 27),
        after_close=dt.date(2026, 12, 11),
        changed=(("300", 1), ("500", 2)),
    )
    list_date = dt.date(2026, 12, 15)
    assert announced_change(
        spans, "300", counts=ChangeCounts(1, 1), list_date=list_date, notices=(notice,)
    ) == (dt.date(2026, 12, 14), dt.date(2026, 11, 27))

    assert (
        announced_change(
            spans, "300", counts=ChangeCounts(1, 1), list_date=list_date, notices=(notice, notice)
        )
        is None
    )
    assert (
        announced_change(
            spans, "300", counts=ChangeCounts(2, 2), list_date=list_date, notices=(notice,)
        )
        is None
    )
    assert (
        announced_change(
            spans, "300", counts=ChangeCounts(0, 0), list_date=list_date, notices=(notice,)
        )
        is None
    )
    assert (
        announced_change(
            spans, "300", counts=ChangeCounts(1, 2), list_date=list_date, notices=(notice,)
        )
        is None
    )
    assert (
        announced_change(
            spans,
            "300",
            counts=ChangeCounts(1, 1),
            list_date=dt.date(2026, 12, 13),
            notices=(notice,),
        )
        is None
    )


def test_apply_constituent_list_records_announced_at_and_removes_31d_inference() -> None:
    assert not hasattr(csi_membership, "change_effective_date")
    assert not hasattr(csi_membership, "REBALANCE_ATTRIBUTION_DAYS")
    spans = _sample_spans()
    updated, changes = apply_constituent_list(
        spans,
        index_code="300",
        members=("600519.SH", "000001.SZ"),
        stamp=MembershipStamp(
            effective=dt.date(2026, 12, 14),
            source=MembershipSource.CSINDEX_DIFF,
            announced_at=dt.date(2026, 11, 27),
        ),
    )
    assert len(changes) == 2
    by_id = {s.instrument_id: s for s in updated}
    assert by_id["ashare_equity:600000.SH"].effective_to == dt.date(2026, 12, 14)
    assert by_id["ashare_equity:600000.SH"].announced_at == dt.date(2026, 11, 27)
    assert by_id["ashare_equity:000001.SZ"].effective_from == dt.date(2026, 12, 14)
    assert by_id["ashare_equity:000001.SZ"].announced_at == dt.date(2026, 11, 27)
    assert by_id["ashare_equity:600519.SH"].announced_at is None
    assert announcements._BASE.startswith("https://")

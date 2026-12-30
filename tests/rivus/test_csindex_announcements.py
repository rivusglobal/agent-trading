"""CSI verified rebalance announcements and announcement-backed effective dates."""

from __future__ import annotations

import datetime as dt
import json
from typing import override

import pytest
import requests
from requests.adapters import BaseAdapter

from rivus.adapters.local import csindex_announcements as announcements
from rivus.adapters.local.csindex_announcements import (
    fetch_rebalance_notices,
    parse_rebalance_notice,
)
from rivus.core.market_data.catalog import csi_membership
from rivus.core.market_data.catalog.csi_membership import (
    ChangeCounts,
    MembershipSource,
    MembershipSpan,
    MembershipStamp,
    RebalanceNotice,
    announced_change,
    apply_constituent_list,
    membership_diff,
)

NOTICE_TITLE = "关于沪深300、中证500、中证1000、中证A500等指数定期调整结果的公告"
NOTICE_HTML = (
    "<p>根据指数规则，经指数专家委员会审议，中证指数有限公司决定调整沪深300、中证500等指数样本，"
    "于2026年12月11日收市后生效。其中&nbsp;沪深300指数更换 30 只样本，"
    "中证500指数更换50只样本。</p>"
)


class _StubAdapter(BaseAdapter):
    def __init__(self, responses: list[tuple[int, object]]) -> None:
        super().__init__()
        self._responses = list(responses)
        self.calls: list[tuple[str | None, str | None]] = []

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
        del stream, timeout, verify, cert, proxies
        self.calls.append((request.method, request.url))
        status_code, payload = self._responses.pop(0)
        response = requests.Response()
        response.status_code = status_code
        response.url = request.url or ""
        response._content = json.dumps(payload).encode("utf-8")
        return response

    def close(self) -> None:
        return None


def _session_with(responses: list[tuple[int, object]]) -> tuple[requests.Session, _StubAdapter]:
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
    ("title", "content"),
    [
        ("关于沪深300等指数样本临时调整的公告", "决定自退市日起调整沪深300指数。"),
        (NOTICE_TITLE, "于2026年12月11日收市后生效。其中沪深300指数更换30只样本。"),
        (NOTICE_TITLE, "另行通知。其中沪深300指数更换30只样本，中证500指数更换50只样本。"),
    ],
)
def test_parse_rebalance_notice_ignores_non_scheduled_or_incomplete_notices(
    title: str, content: str
) -> None:
    assert parse_rebalance_notice(title, content, "2026-11-27") is None


def test_fetch_rebalance_notices_retries_5xx_and_filters_titles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("rivus.adapters.local.http_retry.DEFAULT_BACKOFF", (0.0, 0.0, 0.0))
    session, adapter = _session_with(
        [
            (503, {"data": []}),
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


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"wrong": []},
        {"data": "not-a-list"},
        {"data": [{"id": True, "title": NOTICE_TITLE}]},
        {"data": [{"id": -5, "title": NOTICE_TITLE}]},
    ],
)
def test_fetch_rebalance_notices_wraps_malformed_payload_as_runtime_error(
    bad_payload: object,
) -> None:
    session, _ = _session_with([(200, bad_payload)])
    with session, pytest.raises(RuntimeError, match="CSIndex announcements unavailable"):
        fetch_rebalance_notices(session)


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

    redirect_session, _ = _session_with([(302, {})])
    with redirect_session, pytest.raises(RuntimeError, match="Unexpected HTTP redirect"):
        fetch_rebalance_notices(redirect_session)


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

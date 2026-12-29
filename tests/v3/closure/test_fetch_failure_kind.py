"""A failed fetch names a closed reason on its outcome and on the skip reason."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import cast

import pytest

from rivus.core.market_data.bars.ensure import vendor_text
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.ensure import _split_by_failed_input
from rivus.core.market_data.bars.ensure.outcome import (
    circuit_open_outcome,
    fetch_failed_outcome,
)
from rivus.core.market_data.bars.ensure.vendor_text import fetch_failure_kind
from rivus.core.market_data.closure.constant import SKIP_REASON_MAX_CHARS
from rivus.core.market_data.closure.types import FetchFailureKind, SkipCause
from rivus.core.market_data.closure.universe_skip import skip_cause_name, skip_reason
from rivus.core.market_data.fetch.errors import (
    TransientVenueError,
    VenueHTTPError,
    VenueQuotaExhaustedError,
    VenueRateLimitError,
)
from rivus.core.market_data.fetch.quota import QuotaWindow

AS_OF = datetime(2026, 1, 2, tzinfo=UTC)


@pytest.mark.parametrize(
    ("cause", "kind"),
    [
        (VenueRateLimitError("slow down", http_status=429), FetchFailureKind.RATE_LIMITED),
        (VenueHTTPError("denied", http_status=403), FetchFailureKind.AUTH),
        (VenueHTTPError("no such symbol", http_status=404), FetchFailureKind.UNKNOWN_SYMBOL),
        (VenueHTTPError("bad request", http_status=400), FetchFailureKind.VENUE_REJECTED),
        (TransientVenueError("boom", http_status=503), FetchFailureKind.VENUE_UNAVAILABLE),
        (ValueError("odd"), FetchFailureKind.VENUE_ERROR),
        (VenueRateLimitError("no status"), FetchFailureKind.RATE_LIMITED),
        (TransientVenueError("throttled", http_status=429), FetchFailureKind.RATE_LIMITED),
        (VenueHTTPError("throttled", http_status=429), FetchFailureKind.RATE_LIMITED),
        (ConnectionError("reset"), FetchFailureKind.VENUE_UNAVAILABLE),
        (TimeoutError("slow"), FetchFailureKind.VENUE_UNAVAILABLE),
        (
            VenueQuotaExhaustedError(
                "spent", window=QuotaWindow.DAILY, evidence="quota", http_status=429
            ),
            FetchFailureKind.QUOTA_EXHAUSTED,
        ),
    ],
)
def test_kind_of_fault(cause: BaseException, kind: FetchFailureKind) -> None:
    assert fetch_failure_kind(cause) is kind


def test_outcome_carries_kind_and_circuit_open_is_unavailable() -> None:
    request = BarEnsureRequest("c", "AAPL", "1d", AS_OF, AS_OF + timedelta(days=1))
    failed = fetch_failed_outcome(request, AS_OF, VenueHTTPError("denied", http_status=401))
    assert failed.failure_kind is FetchFailureKind.AUTH
    assert circuit_open_outcome(request, AS_OF).failure_kind is FetchFailureKind.VENUE_UNAVAILABLE


def test_skip_reason_names_kind_within_cap_and_keeps_cause_prefix() -> None:
    frequency = "1d" * 100
    reason = skip_reason(SkipCause.FETCH_FAILED, "AAPL", frequency, FetchFailureKind.RATE_LIMITED)
    assert reason.endswith(" [rate_limited]")
    assert len(reason) == SKIP_REASON_MAX_CHARS
    assert skip_cause_name(reason) == "fetch_failed"
    assert skip_reason(SkipCause.NO_BARS, "AAPL", "1d") == "no_bars: AAPL @ 1d"


class _ClientError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__("client")
        self.status = status


@pytest.mark.parametrize(
    ("status", "kind"),
    [(404, FetchFailureKind.UNKNOWN_SYMBOL), (429, FetchFailureKind.RATE_LIMITED)],
)
def test_kind_from_installed_status_reader(
    monkeypatch: pytest.MonkeyPatch, status: int, kind: FetchFailureKind
) -> None:
    monkeypatch.setattr(
        vendor_text, "_http_status_reader", lambda cause: cast(_ClientError, cause).status
    )
    assert fetch_failure_kind(_ClientError(status)) is kind


def test_blocked_outcome_carries_failed_input_kind() -> None:
    request = BarEnsureRequest("c", "AAPL", "1d", AS_OF, AS_OF + timedelta(days=1))
    input_request = BarEnsureRequest("in", "AAPL", "1d", AS_OF, AS_OF + timedelta(days=1))
    failed = fetch_failed_outcome(
        input_request, AS_OF, VenueHTTPError("no such symbol", http_status=404)
    )
    to_fetch, blocked = _split_by_failed_input([request], ["in"], {input_request: failed}, AS_OF)
    assert to_fetch == []
    assert [o.failure_kind for o in blocked] == [FetchFailureKind.UNKNOWN_SYMBOL]

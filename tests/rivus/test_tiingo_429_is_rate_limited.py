"""Tiingo's own hourly-allocation 429 is an ordinary rate-limited failure, never a quota wait."""

from __future__ import annotations

import pytest

from rivus.core.contracts import rivus_constant
from rivus.core.market_data.fetch.errors import VenueQuotaExhaustedError, VenueRateLimitError
from rivus.core.market_data.fetch.quota import match_quota_marker
from rivus.core.market_data.fetch.retry import raise_for_venue_status

_TIINGO_HOURLY_429_BODY = (
    '{"detail":"Error: You have run over your hourly request allocation. Please upgrade at '
    'https://api.tiingo.com/pricing to have your limits increased."}'
)


def test_the_tiingo_hourly_429_raises_a_rate_limit_with_backoff_not_a_quota_exhaustion() -> None:
    marker = match_quota_marker("tiingo_iex", 429, _TIINGO_HOURLY_429_BODY)
    with pytest.raises(VenueRateLimitError) as caught:
        raise_for_venue_status("tiingo 429", 429, retry_after_seconds=30.0, quota_marker=marker)
    assert not isinstance(caught.value, VenueQuotaExhaustedError)
    assert caught.value.retry_after_seconds == 30.0


def test_no_quota_variables_are_forwarded_to_batch_tasks() -> None:
    assert not [n for n in dir(rivus_constant) if n.startswith("VENDOR_QUOTA")]

"""A ``requests`` session whose every GET timeout is clamped to a resolve's wall-clock budget."""

from __future__ import annotations

import requests

from rivus.adapters.local.rate_limit_retry_get import HttpGetSession
from rivus.core.market_data.bars.ensure.deadline import EnsureDeadline


class DeadlineBoundSession:
    """Raises ``BasketDeadlineExpiredError`` instead of issuing a GET once ``deadline`` is spent."""

    def __init__(self, session: HttpGetSession, deadline: EnsureDeadline, what: str) -> None:
        self._session = session
        self._deadline = deadline
        self._what = what

    def get(self, url: str, *, params: dict[str, str], timeout: float) -> requests.Response:
        return self._session.get(
            url, params=params, timeout=self._deadline.request_timeout(timeout, self._what)
        )

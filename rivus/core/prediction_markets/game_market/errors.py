"""Errors of ``rivus.core.prediction_markets.game_market``."""

from rivus.core.prediction_markets.game_market.constant import (
    HTTP_SERVER_ERROR_MIN,
    HTTP_TRANSIENT_CLIENT_STATUSES,
)
from rivus.core.prediction_markets.game_market.types import FetchFailureKind


class GameMarketFetchError(OSError):
    """Non-200, encoded, oversized, slow, undecodable body or refused URL.

    ``status`` is the HTTP status if any; ``kind`` is explicit for refused URL, deadline
    or transport, else derived (408/425/429/5xx unavailable, other status a config error,
    none an invalid payload). ``check`` is a fixed code, the only part that reaches logs
    (never a payload value).
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        kind: FetchFailureKind | None = None,
        check: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.check = check
        self.retry_after_seconds = retry_after_seconds
        if kind is not None:
            self.kind = kind
        elif status is None:
            self.kind = FetchFailureKind.INVALID_PAYLOAD
        elif status in HTTP_TRANSIENT_CLIENT_STATUSES or status >= HTTP_SERVER_ERROR_MIN:
            self.kind = FetchFailureKind.UNAVAILABLE
        else:
            self.kind = FetchFailureKind.CONFIG_ERROR

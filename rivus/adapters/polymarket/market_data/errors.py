"""Errors of ``rivus.adapters.polymarket.market_data``."""

from __future__ import annotations


class PolymarketDataApiRejectedError(ValueError):
    """A 4xx other than 408/429: the same request fails the same way, so it is not retried.

    A ``ValueError``, not a ``RuntimeError``/``OSError``, so a caller that skips
    transient failures (the wallet-flow producer) does not count it as one.
    """

    def __init__(self, endpoint: str, status: int) -> None:
        self.endpoint = endpoint
        self.status = status
        super().__init__(
            f"Polymarket Data API rejected the {endpoint} request with HTTP {status}; a "
            "deterministic client error, not retried."
        )


class PolymarketFeedHorizonError(ValueError):
    """The window start is older than the feed's horizon, so the feed cannot return its history.

    A ``ValueError`` (the pre-existing type) so callers that do not classify it keep failing loudly.
    """

    def __init__(self, condition_id: str, start_ts: int, horizon_start_ts: int) -> None:
        self.condition_id = condition_id
        self.start_ts = start_ts
        self.horizon_start_ts = horizon_start_ts
        super().__init__(
            f"Polymarket trade window start {start_ts} for {condition_id} is older than the v2 "
            f"trade feed horizon ({horizon_start_ts}, three years back): the feed cannot return "
            f"history before it, so the result would be silently short. Use start_ts >= "
            f"{horizon_start_ts}."
        )


class PolymarketPriceResolutionError(ValueError):
    """The venue no longer holds prices for this window as finely as asked."""

    def __init__(self, token_id: str, requested_seconds: int, available_seconds: int) -> None:
        self.token_id = token_id
        self.requested_seconds = requested_seconds
        self.available_seconds = available_seconds
        super().__init__(
            f"Polymarket price history of token {token_id} is not available every "
            f"{requested_seconds}s over the whole window (the venue covers it every "
            f"{available_seconds}s): ask for a coarser or more recent window, or build bars "
            "from trades."
        )


class PolymarketMalformedMessageError(ValueError):
    """A Polymarket venue message carries a field that does not parse as its declared type.

    A ``ValueError`` so the existing malformed-record handlers (``MALFORMED_RECORD_ERRORS``)
    still classify it; callers that skip one bad market name this type explicitly.
    """

    def __init__(self, field: str, value: object) -> None:
        self.field = field
        self.value = value
        super().__init__(f"Polymarket message field {field!r} does not parse: {value!r}")

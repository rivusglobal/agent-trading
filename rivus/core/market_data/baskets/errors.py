"""Errors of ``rivus.core.market_data.baskets``."""

from __future__ import annotations

from datetime import date


class BasketCoverageUnavailableError(ValueError):
    """Raised by ``ensure_index_basket_covers`` when the source has no snapshot filed on or before
    ``as_of``.

    A ``ValueError`` so the callers that already map "no snapshot at the start date"
    to a 422 keep doing so. The text names only the index and dates: never a store path.
    """

    def __init__(self, etf_instrument_id: str, as_of: date, earliest: date | None) -> None:
        self.etf_instrument_id = etf_instrument_id
        self.as_of = as_of
        self.earliest = earliest
        have = "no snapshot at all" if earliest is None else f"earliest snapshot filed {earliest}"
        super().__init__(
            f"{etf_instrument_id!r} has no N-PORT snapshot filed on or before {as_of} even after "
            f"a fetch from the source ({have}); choose a window starting on or after "
            f"{earliest or 'the first published filing'}"
        )


class BasketNotOnDemandError(ValueError):
    """The index has no stored snapshot and ``ensure_index_basket_covers`` does not fetch it.

    A ``ValueError`` so it stays a 422; the text names only indices and dates.
    """


class BasketDeadlineExpiredError(RuntimeError):
    """Raised by ``publish_basket`` before a filing document or CUSIP chunk is fetched.

    Nothing is written for the basket; resolved CUSIPs stay in the crosswalk overlay.
    """


class BasketNotFoundError(FileNotFoundError):
    """No basket parquet exists for the requested ETF; the HTTP layer maps it to a 503."""

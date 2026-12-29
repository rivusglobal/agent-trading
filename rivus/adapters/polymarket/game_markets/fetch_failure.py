"""The one classification and description of a failed game-market fetch (standing order 13)."""

from __future__ import annotations

from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.types import FetchFailureKind


def classify_fetch_failure(exc: OSError) -> FetchFailureKind:
    """The kind of ``exc``: a ``GameMarketFetchError`` carries its own, any other ``OSError``
    (a timeout, a reset, a ``requests`` transport error) is a transport failure."""
    return exc.kind if isinstance(exc, GameMarketFetchError) else FetchFailureKind.UNAVAILABLE


def describe_fetch_failure(exc: OSError) -> str:
    """``<kind>: <exception class>[ HTTP <status>][ <check code>]``; never the exception text,
    which can carry a URL, a query string or vendor payload values."""
    status = exc.status if isinstance(exc, GameMarketFetchError) else None
    check = exc.check if isinstance(exc, GameMarketFetchError) else None
    suffix = ("" if status is None else f" HTTP {status}") + ("" if check is None else f" {check}")
    return f"{classify_fetch_failure(exc).value}: {stored_class_name(exc)}{suffix}"

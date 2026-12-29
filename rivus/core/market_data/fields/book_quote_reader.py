"""The only thing a strategy's ``DataContext`` holds of the engine's books."""

from __future__ import annotations

from typing import Callable, Mapping

from rivus.core.market_data.fields.book_quote import BookQuote
from rivus.core.market_data.fields.book_snapshot import BookSnapshot


def book_quote_reader(books: Mapping[str, BookSnapshot]) -> Callable[[str], BookQuote]:
    """A reader of ``BookQuote`` over the live book map.

    A closure, not an object: it has no public attribute that returns the map (user code could
    mutate engine books through one) and no bound engine method; it returns only ``BookQuote``,
    which holds Decimals, a datetime and an enum.
    """
    get_book = books.get

    def read(instrument_id: str) -> BookQuote:
        return BookQuote.from_l2_snapshot(get_book(instrument_id))

    return read

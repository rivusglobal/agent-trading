"""The current top-of-book of one instrument as a typed quote.

A quote is NOT a bar: bars stay trade-only. It is the venue's current best
bid, best ask and their mid, read through ``DataContext.get_book_quote`` so user code can price a
registered market that has not traded. A book with one side is ``ONE_SIDED`` (that side, no mid) and
``NO_QUOTE`` is an explicit state; a price is never defaulted.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rivus.core.market_data.fields.book_snapshot import BookSnapshot


class BookQuoteState(StrEnum):
    """Which sides the instrument's current valid book has."""

    QUOTED = "quoted"
    ONE_SIDED = "one_sided"
    NO_QUOTE = "no_quote"


@dataclass(frozen=True)
class BookQuote:
    """QUOTED sets ``best_bid``/``best_ask``/``mid``/``as_of``; ONE_SIDED sets ``as_of`` and
    exactly one of ``best_bid``/``best_ask``, with no ``mid``; NO_QUOTE sets none.

    ``as_of`` is the venue timestamp of the book update the quote was read from (UTC); the caller
    judges its age. The quote is the latest book the engine holds when the strategy runs; it is
    never backfilled and a backtest never produces one.
    """

    state: BookQuoteState
    best_bid: Decimal | None
    best_ask: Decimal | None
    mid: Decimal | None
    as_of: datetime | None

    def __post_init__(self) -> None:
        values = (self.best_bid, self.best_ask, self.mid, self.as_of)
        if self.state is BookQuoteState.QUOTED:
            if any(value is None for value in values):
                raise ValueError("a QUOTED BookQuote requires best_bid, best_ask, mid and as_of")
        elif self.state is BookQuoteState.ONE_SIDED:
            one_price = (self.best_bid is None) != (self.best_ask is None)
            if not one_price or self.mid is not None or self.as_of is None:
                raise ValueError("a ONE_SIDED BookQuote has one best price, as_of and no mid")
        elif any(value is not None for value in values):
            raise ValueError("a NO_QUOTE BookQuote carries no prices and no as_of")

    @classmethod
    def no_quote(cls) -> "BookQuote":
        return cls(BookQuoteState.NO_QUOTE, None, None, None, None)

    @classmethod
    def from_l2_snapshot(cls, snapshot: "BookSnapshot | None") -> "BookQuote":
        """QUOTED from a valid two-sided snapshot, ONE_SIDED from a one-sided one; NO_QUOTE for a
        missing, invalid or empty one."""
        if snapshot is None or not snapshot.is_valid or not (snapshot.bids or snapshot.asks):
            return cls.no_quote()
        best_bid = Decimal(str(snapshot.bids[0][0])) if snapshot.bids else None
        best_ask = Decimal(str(snapshot.asks[0][0])) if snapshot.asks else None
        if best_bid is None or best_ask is None:
            return cls(BookQuoteState.ONE_SIDED, best_bid, best_ask, None, snapshot.timestamp)
        return cls(
            BookQuoteState.QUOTED,
            best_bid,
            best_ask,
            (best_bid + best_ask) / 2,
            snapshot.timestamp,
        )

    @property
    def is_quoted(self) -> bool:
        return self.state is BookQuoteState.QUOTED

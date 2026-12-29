"""The symbol an owner-account venue trades for one engine instrument id."""

from __future__ import annotations


def venue_symbol(instrument_id: str) -> str:
    """The text after the instrument id's first ``:``, stripped (a bare id is its own symbol);
    empty when the id names none.

    The one parse the Alpaca, Robinhood and Polymarket US adapters send to their venue and the
    engine-slot fence keys an owner's instrument on, so two ids naming one venue symbol are one
    instrument. Case is kept: Alpaca and Robinhood upper-case it for their case-blind tickers.
    """
    return instrument_id.split(":", 1)[-1].strip()


def venue_ticker(instrument_id: str) -> str:
    """``venue_symbol``, raising for an id that names no symbol."""
    ticker = venue_symbol(instrument_id)
    if not ticker:
        raise ValueError(f"instrument id {instrument_id!r} carries no venue symbol")
    return ticker

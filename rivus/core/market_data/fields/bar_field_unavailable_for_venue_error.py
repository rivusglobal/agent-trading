"""Raised when a built-in bar field is read on a venue whose history cannot reproduce it."""

from __future__ import annotations


class BarFieldUnavailableForVenueError(ValueError):
    """A built-in bar field was read for an instrument no persisted history can serve.

    Backtest cannot reproduce what live may carry (``trade_count``: no persisted bar history
    stores it, so historical bars read 0 while a live feed can carry real counts).
    Candidate-authored read: the author amends the source.
    """

    def __init__(self, field_name: str, instrument_ids: tuple[str, ...]) -> None:
        self.field_name = field_name
        self.instrument_ids = instrument_ids
        shown = ", ".join(instrument_ids[:3]) + (" ..." if len(instrument_ids) > 3 else "")
        where = f"for {shown}" if shown else "on every venue"
        super().__init__(
            f"built-in bar field {field_name!r} is unavailable {where}: no persisted bar "
            "history stores it, so backtest cannot reproduce it (history reads 0 while live may "
            "carry real values) and a backtested score would not be the one that trades. Use "
            "$volume, $close, $high, $low or $open, or a registered external field."
        )

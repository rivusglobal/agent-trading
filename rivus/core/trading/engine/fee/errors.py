"""Errors of ``rivus.core.trading.engine.fee``."""


class FeeRateBelowFloorError(Exception):
    """A ``VENUE_SCHEDULE`` run set ``min_venue_fee_rate`` but a schedule charges less.

    Never lower the floor to get a run through.
    Raised at start, before any bar. The store holds each market's CURRENT Gamma schedule, so a
    pre-fee market reads 0.
    """


class FeeScheduleMissingError(Exception):
    """A ``VENUE_SCHEDULE`` fill was asked for an instrument with no captured schedule.

    Capture the schedule; never substitute a rate.
    """


class FeeScheduleUnsupportedError(Exception):
    """The schedule exists but charges something the fee model does not model.

    Raised for a schedule that charges makers (``taker_only`` false) or was captured from a host
    other than the run assumes.
    """

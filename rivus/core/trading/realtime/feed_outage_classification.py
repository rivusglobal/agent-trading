"""Classification of a primary-feed silence episode's likely root cause."""

from enum import StrEnum


class FeedOutageClassification(StrEnum):
    """Outcome of the CLOB REST cross-check run during a silence episode.

    ``PLATFORM_OUTAGE``: the venue's CLOB has no priceable book for the
    subscribed token — the platform itself is frozen, so recycling our socket
    would only produce a reconnect storm against a dead venue. Alert and back
    off; do not reconnect.

    ``WS_LIVE_ZERO_TRADES``: real market frames (order-book snapshots or
    ``price_change`` updates) ARE arriving on the websocket, but zero trade
    prints have arrived since the last sealed bar — trade-driven bars cannot
    seal during a zero-trade lull. Do not reconnect the healthy socket.

    ``LOCAL_PIPELINE``: real trade frames ARE arriving on the websocket (or a
    non-trade-bar feed is delivering market frames), yet no primary bar has
    sealed — the fault is downstream of the socket (normalizer/bar builder),
    i.e. our own bug. Alert with diagnostics; recycling the socket would not
    fix it.

    ``CLASSIFICATION_UNAVAILABLE``: the cross-check could not run or could not
    produce an answer (no contract spec to check for a crypto primary, or the
    REST probe itself failed/timed out) — an honest "cannot tell", never a
    guessed default.
    Never classify from the Data API ``/trades``: no recent trade cannot tell a quiet market from a
    dead venue.
    ``LOCAL_CONNECTION``: the CLOB still quotes the subscribed token while our websocket delivered
    no real market frame, so our transport or subscription is broken; route into the streaming
    client's bounded reconnect.
    """

    PLATFORM_OUTAGE = "platform_outage"
    LOCAL_CONNECTION = "local_connection"
    LOCAL_PIPELINE = "local_pipeline"
    WS_LIVE_ZERO_TRADES = "ws_live_zero_trades"
    CLASSIFICATION_UNAVAILABLE = "classification_unavailable"

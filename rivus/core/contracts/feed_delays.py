"""The JSON boundary of a backtest's per-feed publication delays (``{"<feed>": 75}``)."""

from __future__ import annotations

from typing import Mapping, cast

from rivus.core.contracts.constant import MAX_FEED_DELAY_SECONDS, FeedId
from rivus.core.contracts.venue.descriptor import require_venue_descriptors


def check_feed_delay_seconds(feed: FeedId, seconds: object) -> None:
    """Raise ``ValueError`` unless ``seconds`` is a whole
    number in ``[0, MAX_FEED_DELAY_SECONDS]``.
    """
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, int)
        or not 0 <= seconds <= MAX_FEED_DELAY_SECONDS
    ):
        raise ValueError(
            f"feed delay for {feed} must be a whole number of seconds in "
            f"[0, {MAX_FEED_DELAY_SECONDS}]"
        )


def feed_delays_from_dict(
    raw: Mapping[str, object],  # JSON boundary
) -> dict[FeedId, int]:
    """Parse ``{feed name: whole seconds in [0, MAX_FEED_DELAY_SECONDS]}``; an unknown feed or a bad
    value raises.
    A feed left out has no entry and reads as 0 (``RivusConfig.feed_delay``).
    """
    delays: dict[FeedId, int] = {}
    for name, seconds in raw.items():
        feed = require_venue_descriptors().feed_id(name)
        check_feed_delay_seconds(feed, seconds)
        delays[feed] = cast(int, seconds)
    return delays


def feed_delays_to_dict(delays: Mapping[FeedId, int]) -> dict[str, int]:
    return {feed: seconds for feed, seconds in delays.items()}

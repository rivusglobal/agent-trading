"""The ``BarDataProducer`` a paper/live engine aggregates its trade stream with."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List, Mapping, Optional

from pydantic import StrictFloat, StrictInt, TypeAdapter, ValidationError

from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS
from rivus.core.market_data.bars.period import frequency_seconds
from rivus.core.market_data.poll_interval_param import poll_interval_override
from rivus.core.prediction_markets.game_market.constant import (
    GAME_MARKET_INSTRUMENT_PREFIX,
    LIVE_FEED_LAG_BUDGET_SECONDS,
    LIVE_FEED_POLL_SECONDS,
)
from rivus.core.prediction_markets.instrument_convention import is_per_game_bar_instrument
from rivus.core.trading.engine.market.bar_data_producer import FREQUENCY_MAP, BarDataProducer
from rivus.core.trading.realtime.constant import (
    LIVE_NBA_DEFAULT_POLL_SECONDS,
    LIVE_NBA_FEED_LAG_BUDGET_SECONDS,
    LIVE_NBA_INSTRUMENT_PREFIX,
)
from rivus.core.trading.realtime.frequency_canonicalization import canonical_frequency


def nba_poll_interval_override(strategy_params: Mapping[str, object]) -> int:
    """The run's ``poll_interval_s`` strategy param, or the default poll (the one parse)."""
    return poll_interval_override(strategy_params, default=LIVE_NBA_DEFAULT_POLL_SECONDS)


def live_nba_poll_seconds(
    frequencies: Iterable[str], poll_interval_s: int = LIVE_NBA_DEFAULT_POLL_SECONDS
) -> int:
    """The NBA feed's poll interval: the fastest declared bar
    cadence, at most ``poll_interval_s``.
    Shared by the client's poll and the bucket hold; both must be given the same frequency list and
    ``poll_interval_s``.
    """
    if poll_interval_s < 1:
        raise ValueError(f"NBA poll_interval_s must be at least 1 second, got {poll_interval_s}")
    cadences = [frequency_seconds(canonical_frequency(f)) for f in frequencies]
    if not cadences:
        raise ValueError("NBA poll interval needs at least one declared bar frequency")
    cadence = min(cadences)
    if cadence < 1:
        raise ValueError(f"NBA poll interval needs a bar cadence of at least 1s, got {cadence}s")
    return min(poll_interval_s, cadence)


def live_nba_sealing_delay_seconds(
    frequencies: List[str], poll_interval_s: int = LIVE_NBA_DEFAULT_POLL_SECONDS
) -> int:
    """How long NBA buckets stay open: the feed's poll interval plus the lag budget.

    ``BarDataProducer`` refuses a hold above ``MAX_SEALING_DELAY_SECONDS``.
    """
    return live_nba_poll_seconds(frequencies, poll_interval_s) + LIVE_NBA_FEED_LAG_BUDGET_SECONDS


@dataclass(frozen=True)
class LiveFeedDeclaration:
    """What decides a live engine's bucket hold: its primary universe and its declared feeds."""

    primary_instrument_ids: Iterable[str]
    nba_schedule_driven: bool
    nba_poll_interval_s: int
    game_market_feed: bool = False


def build_live_bar_producer(
    *,
    instrument_ids: List[str],
    feed: LiveFeedDeclaration,
    frequencies: List[str],
    primary_frequency: str,
    frequencies_by_instrument: Optional[Dict[str, List[str]]],
) -> BarDataProducer:
    """The one place the live engine builds its producer (the clock-seal path is tested on it).

    The venue publishes a trade seconds after it happened, so sealing at the bucket end would reject
    late trades and understate bar volume.
    """
    # Only when every PRIMARY instrument is NBA (reference instruments take no part in the
    # primary dispatch step, and a schedule-driven run lists none or only the sentinel because its
    # games register at runtime): in a mixed primary universe the step closes when the other
    # instrument's next bar arrives, before a held NBA bar would seal, so the held bar would be
    # rejected as late and never reach the strategy. A mixed engine keeps sealing at the bucket
    # end (its NBA volume stays a partial fraction; filed follow-up). An engine with no NBA data
    # instrument (e.g. a wallet-follow engine with an empty primary set) is not an NBA engine: no
    # hold and no longer barrier timeout.
    # A schedule-driven NBA run configures no instrument at all: the feed's sentinel is
    # added for the data client only and the games register at runtime, so the run's declaration
    # (``feed.nba_schedule_driven``) stands in for the NBA data instrument it does not list.
    prefix = LIVE_NBA_INSTRUMENT_PREFIX
    has_nba = feed.nba_schedule_driven or any(is_per_game_bar_instrument(i) for i in instrument_ids)
    pure_nba = has_nba and all(i.startswith(prefix) for i in feed.primary_instrument_ids)
    # A game-market feed has the same late-trade problem and the same remedy: its buckets
    # stay open one poll plus the lag budget. Same all-primary rule as above.
    pure_game_market = feed.game_market_feed and all(
        i.startswith(GAME_MARKET_INSTRUMENT_PREFIX) for i in feed.primary_instrument_ids
    )
    hold_by_prefix: Dict[str, int] = {}
    if pure_nba:
        hold_by_prefix[LIVE_NBA_INSTRUMENT_PREFIX] = live_nba_sealing_delay_seconds(
            frequencies, feed.nba_poll_interval_s
        )
    if pure_game_market:
        hold_by_prefix[GAME_MARKET_INSTRUMENT_PREFIX] = (
            LIVE_FEED_POLL_SECONDS + LIVE_FEED_LAG_BUDGET_SECONDS
        )
    return BarDataProducer(
        instrument_ids=instrument_ids,
        frequencies=frequencies,
        primary_frequency=primary_frequency,
        frequencies_by_instrument=frequencies_by_instrument,
        sealing_delay_seconds_by_prefix=hold_by_prefix or None,
    )


def bar_dispatch_timeout(primary_frequency: str, producer: Optional[BarDataProducer]) -> timedelta:
    """A primary step waits one bar plus the longest hold, or a held-open bar arrives 'late'."""
    hold = 0 if producer is None else producer.max_sealing_delay_seconds
    return FREQUENCY_DELTAS[FREQUENCY_MAP[canonical_frequency(primary_frequency)]] + timedelta(
        seconds=hold
    )


_SEALING_DELAY_ADAPTER: TypeAdapter[StrictInt | StrictFloat] = TypeAdapter(StrictInt | StrictFloat)


def bar_dispatch_clock_closed_through(
    now: datetime, producer: Optional[BarDataProducer]
) -> datetime:
    """Latest bucket end closed by ``producer.seal_through(now)`` (UTC-aware).

    Applies to zero-hold feeds as well (returning UTC ``now``) so unheld
    multi-instrument feeds release partial steps on clock close instead of
    waiting a full ``bar_dispatch_timeout``. Event-driven callers keep passing
    ``clock_closed_through=None`` so early single-instrument closes wait for
    siblings. Callers should pass UTC-aware ``now`` to stay consistent with
    ``BarBuilder.seal_through``.
    """
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError(f"clock timestamp must be timezone-aware, got naive {now!r}")
    raw_hold = 0 if producer is None else producer.max_sealing_delay_seconds
    try:
        hold = _SEALING_DELAY_ADAPTER.validate_python(raw_hold)
    except ValidationError as exc:
        raise ValueError(
            f"sealing delay must be a finite non-negative number, got {raw_hold!r}"
        ) from exc
    if not math.isfinite(hold):
        raise ValueError(f"sealing delay must be a finite non-negative number, got {hold!r}")
    if hold < 0:
        raise ValueError(f"sealing delay must be non-negative, got {hold!r}")
    now_utc = now if now.tzinfo is timezone.utc else now.astimezone(timezone.utc)
    return now_utc - timedelta(seconds=hold)

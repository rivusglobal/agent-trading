"""One-shot seeder of an empty bar subject from vendor candles (shared bar stream).

1. The subject's last entry must be empty or an already-closed seed marker.
2. Fetch ``SEED_DEPTH_BARS`` bars with start labels in ``[start, through)``, ``through`` =
   start of the current bucket. ``fetch_window`` selects by END instant, so ask for
   ``[start + delta, through + delta)``. Bounded retries, then ``BarSeedError``.
3. Claim (epoch ``SEED_PRODUCER_EPOCH``), publish ascending, publish the closing claim with
   ``seeded_from`` / ``seeded_through``.

Every publish carries the previous fence token, so a concurrent seeder or producer raises
``WriterFencedError``. The producer's ``start()`` then reads the marker claim, takes epoch 2
and continues ``seq``. Seeding must run strictly before the producer's first claim: a claimed
or torn subject raises ``SeedOrderViolatedError`` (the stream is monotonic, so older bars can
never be appended; a torn seed cannot be repaired).

Holes are not repaired (reported as ``gapped``). Volume is in coin units (the vendor adapter
converts, refusing an unknown contract size); there is no trade_count, vwap or taker split;
vendor revisions are ignored. Not wired into any app.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Callable

from rivus.core.market_data.bar_stream.bar.constant import (
    SEED_DEPTH_BARS,
    SEED_FETCH_MAX_ATTEMPTS,
    SEED_FETCH_RETRY_SECONDS,
    SEED_PRODUCER_EPOCH,
    SEEDABLE_FREQUENCIES,
)
from rivus.core.market_data.bar_stream.bar.errors import BarSeedError
from rivus.core.market_data.bar_stream.bar.stream_publisher import BarStreamPublisher
from rivus.core.market_data.bar_stream.constant import BAR_FOLD_VERSION
from rivus.core.market_data.bar_stream.errors import SeedOrderViolatedError
from rivus.core.market_data.bar_stream.seed_types import SeedResult
from rivus.core.market_data.bar_stream.shared.bar_record import SealedBarRecord
from rivus.core.market_data.bar_stream.stream.entry import ClaimEntry, StreamEntry
from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.stream.types import StreamClaim
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bar_stream.types import NumericKind
from rivus.core.market_data.bars.bar_builder import (
    FREQUENCY_DELTAS,
    Frequency,
    bucket_start_for_timestamp,
)
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.client import Bar as CandleBar
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fetch.errors import TransientVenueError

logger = logging.getLogger(__name__)


class BarSeeder:
    def __init__(
        self,
        publisher: BarStreamPublisher,
        source: BarFetchSource,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._publisher = publisher
        self._source = source
        self._sleep = sleep

    def seed(self, stream: StreamKey, now: datetime) -> SeedResult:
        """Seed ``stream`` as of ``now`` (a real wall clock, timezone-aware); see the module doc."""
        if stream.frequency not in SEEDABLE_FREQUENCIES:
            raise ValueError(
                f"{safe_log_text(str(stream))}: only "
                f"{safe_log_text(str(sorted(SEEDABLE_FREQUENCIES)))} are seeded"
            )
        if now.tzinfo is None:
            raise ValueError("seed time must be timezone-aware")
        frequency = Frequency(stream.frequency)
        delta = FREQUENCY_DELTAS[frequency]
        through = bucket_start_for_timestamp(now, delta)
        seeded_from = through - SEED_DEPTH_BARS * delta
        position, last = self._publisher.last_bar_entry(stream)
        if last is not None:
            return self._already_seeded(stream, last)
        records = self._fetch_records(stream, frequency, seeded_from, through)
        token = self._publisher.claim_bar_stream(
            StreamClaim(stream, now, SEED_PRODUCER_EPOCH), expected_last_seq=position
        )
        for record in records:
            token = self._publisher.publish_bar(record, expected_last_seq=token)
        self._publisher.claim_bar_stream(
            StreamClaim(
                stream,
                now,
                SEED_PRODUCER_EPOCH,
                seeded_from=seeded_from,
                seeded_through=through,
            ),
            expected_last_seq=token,
        )
        logger.info(
            "bar_seed_completed",
            extra={
                "stream": str(stream),
                "published": len(records),
                "seeded_from": seeded_from.isoformat(),
                "seeded_through": through.isoformat(),
            },
        )
        return SeedResult(stream, len(records), False, seeded_from, through)

    def _already_seeded(self, stream: StreamKey, last: StreamEntry) -> SeedResult:
        """The subject is not empty: a closed seed is a no-op, anything else is loud."""
        if (
            not isinstance(last, ClaimEntry)
            or last.claim.seeded_from is None
            or last.claim.seeded_through is None
        ):
            raise SeedOrderViolatedError(
                f"{safe_log_text(str(stream))}: the subject is not empty and does not end in a "
                "seed marker: a producer already claimed it, or a seed was interrupted (delete and "
                "recreate the stream; a torn seed cannot be repaired in place). Nothing was "
                "published"
            )
        return SeedResult(stream, 0, True, last.claim.seeded_from, last.claim.seeded_through)

    def _fetch_records(
        self, stream: StreamKey, frequency: Frequency, start: datetime, end: datetime
    ) -> list[SealedBarRecord]:
        delta = FREQUENCY_DELTAS[frequency]
        candles = self._fetch(stream, start + delta, end + delta)
        inside = sorted(
            (c for c in candles if start <= c.timestamp < end), key=lambda c: c.timestamp
        )
        if not inside:
            raise BarSeedError(
                f"{safe_log_text(str(stream))}: the vendor returned no candles in [{start}, {end})"
            )
        if any(c.instrument_id != stream.instrument_id for c in inside):
            raise BarSeedError(
                f"{safe_log_text(str(stream))}: the vendor returned a candle of another instrument"
            )
        starts = [c.timestamp for c in inside]
        if len(set(starts)) != len(starts):
            raise BarSeedError(
                f"{safe_log_text(str(stream))}: the vendor returned a candle start twice"
            )
        return [_record(c, frequency, seq) for seq, c in enumerate(inside, start=1)]

    def _fetch(
        self, stream: StreamKey, window_start: datetime, window_end: datetime
    ) -> list[CandleBar]:
        """Fetch with the source's window, which is half-open on the bar END instant."""
        failure: Exception
        for attempt in range(1, SEED_FETCH_MAX_ATTEMPTS + 1):
            try:
                return self._source.fetch_window(
                    stream.instrument_id, window_start, window_end, stream.frequency
                )
            except (TransientVenueError, ConnectionError) as exc:
                failure = exc
                logger.warning(
                    "bar_seed_fetch_failed",
                    extra={
                        "stream": str(stream),
                        "attempt": attempt,
                        "error": stored_class_name(exc),
                    },
                )
                if attempt < SEED_FETCH_MAX_ATTEMPTS:
                    self._sleep(SEED_FETCH_RETRY_SECONDS)
        raise BarSeedError(
            f"{safe_log_text(str(stream))}: vendor fetch failed {SEED_FETCH_MAX_ATTEMPTS} times "
            f"({safe_log_text(stored_class_name(failure))})"
        ) from failure


def _record(candle: CandleBar, frequency: Frequency, seq: int) -> SealedBarRecord:
    return SealedBarRecord(
        instrument_id=candle.instrument_id,
        frequency=frequency,
        start=candle.timestamp,
        numeric_kind=NumericKind.FLOAT,
        open=float(candle.open),
        high=float(candle.high),
        low=float(candle.low),
        close=float(candle.close),
        volume=float(candle.volume),
        trade_count=None,
        vwap=None,
        buy_volume=None,
        sell_volume=None,
        seq=seq,
        producer_epoch=SEED_PRODUCER_EPOCH,
        fold_version=BAR_FOLD_VERSION,
    )

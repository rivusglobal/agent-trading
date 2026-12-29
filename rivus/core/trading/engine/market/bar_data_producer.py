"""Bar Data Producer

Sits outside ``TradingEngine``; the single bar-production path for every mode.
Paper and live fold ``TRADE`` and ``BOOK_L2`` events through ``BarBuilder``; backtest replays sealed
``BAR`` events through the identity fold.
"""

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterator, List, Optional

from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.market_data.bars.bar_builder import (
    FREQUENCY_DELTAS,
    Bar,
    BarBuilder,
    Frequency,
    bucket_start_for_timestamp,
)
from rivus.core.market_data.book_plugins import BookBuilder, new_book_builder
from rivus.core.market_data.fields.book_snapshot import BookSnapshot
from rivus.core.trading.engine.constant import MAX_SEALING_DELAY_SECONDS

# Frequency string to enum mapping
FREQUENCY_MAP = {
    "250ms": Frequency.MS_250,
    "1s": Frequency.S_1,
    "2s": Frequency.S_2,
    "5s": Frequency.S_5,
    "15s": Frequency.S_15,
    "30s": Frequency.S_30,
    "60s": Frequency.M_1,
    "1m": Frequency.M_1,
    "5m": Frequency.M_5,
    "15m": Frequency.M_15,
    "30m": Frequency.M_30,
    "1h": Frequency.H_1,
    "2h": Frequency.H_2,
    "4h": Frequency.H_4,
    "6h": Frequency.H_6,
    "1d": Frequency.D_1,
}

# Exact ``Frequency.value`` -> ``Frequency`` round-trip, used by the BAR fold.
# Unlike FREQUENCY_MAP this is lossless: every enum member maps to itself.
_FREQUENCY_BY_VALUE = {freq.value: freq for freq in Frequency}
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MICROSECOND = timedelta(microseconds=1)
_FREQUENCY_MICROS: Dict[Frequency, int] = {
    freq: int(delta // _MICROSECOND) for freq, delta in FREQUENCY_DELTAS.items()
}


class BarDataProducer:
    """Converts raw MarketEvent stream into sealed bars.
    Sits OUTSIDE TradingEngine. Used by paper and live modes.
    """

    def __init__(
        self,
        instrument_ids: Optional[List[str]] = None,
        frequencies: Optional[List[str]] = None,
        primary_frequency: str = "1h",
        frequencies_by_instrument: Optional[Dict[str, List[str]]] = None,
        sealing_delay_seconds_by_prefix: Optional[Dict[str, int]] = None,
    ):
        # A feed that publishes a trade after its bucket closed (polled venue tape) needs its
        # buckets held open that long, or the late trade is rejected and the bar volume is only
        # a fraction of the bucket's. An instrument matches the longest prefix; no match = 0.
        delays = dict(sealing_delay_seconds_by_prefix or {})
        for prefix, delay in delays.items():
            if type(prefix) is not str or not prefix:
                raise ValueError(f"sealing delay prefix must be a non-empty str, got {prefix!r}")
            if type(delay) is not int or delay < 0:
                raise ValueError(
                    f"sealing delay for {prefix!r} must be a non-negative int, got {delay!r}"
                )
            if delay > MAX_SEALING_DELAY_SECONDS:
                raise ValueError(
                    f"sealing delay for {prefix!r} must be at most "
                    f"{MAX_SEALING_DELAY_SECONDS}s, got {delay}"
                )
        self._sealing_delay_seconds_by_prefix = delays
        self._instrument_ids = instrument_ids or []
        self._frequencies = frequencies or ["1m", "5m", "15m", "1h"]
        self._frequencies_by_instrument = frequencies_by_instrument
        self._primary_frequency = primary_frequency

        if frequencies_by_instrument is not None:
            missing_instruments = [
                instrument_id
                for instrument_id in self._instrument_ids
                if instrument_id not in frequencies_by_instrument
            ]
            empty_instruments = [
                instrument_id
                for instrument_id in self._instrument_ids
                if instrument_id in frequencies_by_instrument
                and not frequencies_by_instrument[instrument_id]
            ]
            if missing_instruments or empty_instruments:
                problems: List[str] = []
                if missing_instruments:
                    problems.append(
                        "missing entries for "
                        + ", ".join(repr(item) for item in missing_instruments)
                    )
                if empty_instruments:
                    problems.append(
                        "empty entries for " + ", ".join(repr(item) for item in empty_instruments)
                    )
                raise ValueError(
                    "frequencies_by_instrument must provide at least one frequency for every "
                    "configured instrument_id; " + "; ".join(problems)
                )

        # Materializers (created lazily per instrument)
        self._bar_builders: Dict[str, Dict[str, BarBuilder]] = {}
        self._book_builders: Dict[str, BookBuilder] = {}

        # Current order book snapshots
        self.current_books: Dict[str, BookSnapshot] = {}

        # Historical bars (for context passing to TradingEngine)
        self.historical_bars: Dict[str, Dict[str, List[Bar]]] = {}

    def process_event(self, event: MarketEvent) -> List[Bar]:
        """
        Feed a raw event, get back sealed bars (if any).
        Delegates to BarBuilder internally.
        """
        instrument_id = event.instrument_id
        sealed_bars: List[Bar] = []

        if event.event_type == EventType.BOOK_L2:
            if instrument_id not in self._book_builders:
                # An event's sequence is not +1 per book (venue ids, trades in between):
                # each venue's adapter checks continuity and every event is a full book.
                self._book_builders[instrument_id] = new_book_builder(instrument_id)

            snapshot = self._book_builders[instrument_id].apply_update(event)
            if snapshot and snapshot.is_valid:
                self.current_books[instrument_id] = snapshot

        elif event.event_type == EventType.TRADE:
            if instrument_id not in self._bar_builders:
                self._bar_builders[instrument_id] = {}
                self.historical_bars[instrument_id] = {}

            frequencies = self._frequencies_for(instrument_id)
            for freq_str in frequencies:
                freq_enum = FREQUENCY_MAP.get(freq_str)
                if freq_enum is None:
                    continue

                if freq_str not in self._bar_builders[instrument_id]:
                    self._bar_builders[instrument_id][freq_str] = BarBuilder(
                        instrument_id=instrument_id,
                        frequency=freq_enum,
                        sealing_delay_seconds=self._sealing_delay_for(instrument_id),
                    )
                    self.historical_bars[instrument_id][freq_str] = []

                new_bars = self._bar_builders[instrument_id][freq_str].apply_trade(event)
                if new_bars:
                    sealed_bars.extend(new_bars)
                    self._extend_history(instrument_id, freq_str, new_bars)

        elif event.event_type == EventType.BAR:
            sealed_bars.append(self._fold_bar_event(event))

        return sealed_bars

    @property
    def max_sealing_delay_seconds(self) -> int:
        """The longest hold any instrument can get (0 when none is configured)."""
        return max(self._sealing_delay_seconds_by_prefix.values(), default=0)

    def _sealing_delay_for(self, instrument_id: str) -> int:
        matching = [p for p in self._sealing_delay_seconds_by_prefix if instrument_id.startswith(p)]
        return self._sealing_delay_seconds_by_prefix[max(matching, key=len)] if matching else 0

    def _frequencies_for(self, instrument_id: str) -> List[str]:
        """Resolve the configured bar frequencies for ``instrument_id``.

        A mixed data universe can have an independent cadence for each
        instrument (for example, a prediction market at 1s plus a crypto reference at 1m).
        Preserve that routing when supplied. The global list remains the
        legacy contract for callers that do not provide the map.
        """
        if self._frequencies_by_instrument is None:
            return self._frequencies
        if instrument_id not in self._frequencies_by_instrument:
            raise ValueError(
                f"frequencies_by_instrument is missing an entry for instrument_id={instrument_id!r}"
            )
        frequencies = self._frequencies_by_instrument[instrument_id]
        if not frequencies:
            raise ValueError(
                "frequencies_by_instrument must provide at least one frequency for "
                f"instrument_id={instrument_id!r}"
            )
        return frequencies

    def _fold_bar_event(self, event: MarketEvent) -> Bar:
        """Fold an already-sealed ``EventType.BAR`` event into a ``Bar`` (identity fold, seals on
        arrival; never synthesizes a trade for a ``BarBuilder``, which would flatten OHLC).

        No down-sampling: the bar is folded at its own declared frequency; the configured
        ``frequencies`` govern only TRADE streams. These bars are returned but NOT appended to
        ``historical_bars`` (the only caller, backtest replay, keeps its own bounded history); a
        live BAR feed needing history would call ``_extend_history`` here.
        """
        instrument_id = event.instrument_id
        payload = event.payload
        # Boundary adapter: MarketEvent.payload is the serialized event dict.
        if "frequency" not in payload:
            raise ValueError(
                f"BAR event for instrument_id={instrument_id!r} carries no 'frequency' payload"
            )
        freq_str = str(payload["frequency"])
        # Exact enum round-trip of ``Frequency.value``, deliberately NOT
        # ``FREQUENCY_MAP``: that map is a config-string alias table whose
        # "60s" entry resolves to ``M_1``, which would silently rewrite a
        # ``S_60`` bar's frequency and break the identity fold.
        if freq_str not in _FREQUENCY_BY_VALUE:
            raise ValueError(
                f"BAR event for instrument_id={instrument_id!r} carries unknown "
                f"frequency={freq_str!r}"
            )
        freq_enum = _FREQUENCY_BY_VALUE[freq_str]

        # ``MarketEvent.timestamp`` is the bar's interval START. The identity
        # fold is an identity map only if that start is already epoch-aligned
        # to its own frequency; a misaligned source series is a data-integrity
        # failure, not a case to smooth over by re-bucketing.
        ts = event.timestamp
        delta_td = ts - _EPOCH
        total_us = (delta_td.days * 86_400 + delta_td.seconds) * 1_000_000 + delta_td.microseconds
        if total_us % _FREQUENCY_MICROS[freq_enum] != 0:
            aligned_start = bucket_start_for_timestamp(ts, FREQUENCY_DELTAS[freq_enum])
            raise ValueError(
                "BAR event timestamp is not epoch-aligned to its frequency: "
                f"instrument_id={instrument_id!r} frequency={freq_str!r} "
                f"timestamp={ts.isoformat()} "
                f"expected_bucket_start={aligned_start.isoformat()}"
            )

        # Boundary adapter: these fields are in the payload only for bars that carry them;
        # otherwise the ``Bar`` defaults (0 trades, NaN vwap / split) stand.
        if (
            "buy_volume" in payload
            or "sell_volume" in payload
            or "trade_count" in payload
            or "vwap" in payload
            or "split_factor" in payload
            or "price_scale_factor" in payload
        ):
            optional_fields: Dict[str, Any] = {
                name: payload[name]
                for name in (
                    "buy_volume",
                    "sell_volume",
                    "trade_count",
                    "vwap",
                    "split_factor",
                    "price_scale_factor",
                )
                if name in payload
            }
            return Bar(
                instrument_id=instrument_id,
                timestamp=event.timestamp,
                frequency=freq_enum,
                open=payload["open"],
                high=payload["high"],
                low=payload["low"],
                close=payload["close"],
                volume=payload["volume"],
                is_sealed=True,
                **optional_fields,
            )
        return Bar(
            instrument_id=instrument_id,
            timestamp=event.timestamp,
            frequency=freq_enum,
            open=payload["open"],
            high=payload["high"],
            low=payload["low"],
            close=payload["close"],
            volume=payload["volume"],
            is_sealed=True,
        )

    @property
    def late_trades_rejected(self) -> int:
        """Trades the builders refused because their bucket was already sealed, all builders."""
        return sum(
            builder.late_trades_rejected
            for builders in self._bar_builders.values()
            for builder in builders.values()
        )

    def seal_through(self, now: datetime) -> List[Bar]:
        """Drive every configured builder's clock seal for wall-clock ``now``."""
        sealed_bars: List[Bar] = []
        for instrument_id, builders in self._bar_builders.items():
            for freq_str, builder in builders.items():
                new_bars = builder.seal_through(now)
                if new_bars:
                    sealed_bars.extend(new_bars)
                    self._extend_history(instrument_id, freq_str, new_bars)
        return sealed_bars

    def _extend_history(self, instrument_id: str, freq_str: str, new_bars: List[Bar]) -> None:
        """Append newly sealed bars to history and trim to ``max_bars``."""
        self.historical_bars[instrument_id][freq_str].extend(new_bars)

        # Trim history
        max_bars = 10000
        if len(self.historical_bars[instrument_id][freq_str]) > max_bars:
            self.historical_bars[instrument_id][freq_str] = self.historical_bars[instrument_id][
                freq_str
            ][-max_bars:]

    def reset_after_gap(self, instruments: List[str]) -> None:
        """Discard partial pre-gap builders so they can never seal after recovery."""
        for instrument_id in instruments:
            self._bar_builders.pop(instrument_id, None)
            self._book_builders.pop(instrument_id, None)
            self.current_books.pop(instrument_id, None)

    def evict_instrument(self, instrument_id: str) -> None:
        """Drop every per-instrument structure for a retired instrument.

        Superset of ``reset_after_gap`` (which intentionally keeps
        ``historical_bars`` — a gap recovery still needs that baseline) plus
        ``historical_bars`` and ``_instrument_ids`` themselves, which
        ``reset_after_gap`` never touches and which otherwise grow one dead
        entry per rolling-contract retirement forever.
        """
        self.reset_after_gap([instrument_id])
        self.historical_bars.pop(instrument_id, None)
        if instrument_id in self._instrument_ids:
            self._instrument_ids.remove(instrument_id)

    def stream_bars(self, events: Iterator[MarketEvent]) -> Iterator[Bar]:
        """
        Convert event stream to bar stream.
        Yields sealed bars as they close.
        """
        for event in events:
            sealed = self.process_event(event)
            for bar in sealed:
                yield bar

"""NbaBarSource — BarFetchSource backed by produce_bars().

On a cache miss for a polymarket_nba: instrument, this source calls
produce_bars() to reconstruct the per-game bars on demand from the cached
play-by-play + Polymarket price parquet. The result is returned directly
(not re-cached here — the HistoricalDataFetcher caches it via the standard
daily-parquet tier on the caller side).
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import List, Optional

from rivus.adapters.polymarket.game_markets.nba_game_quality_validator import log_violations
from rivus.adapters.polymarket.game_markets.nba_game_tick_bar_producer import (
    NbaBarLoaders,
    produce_bars,
)
from rivus.adapters.polymarket.game_markets.nba_trade_volume_loader import NbaTradeVolumeLoader
from rivus.adapters.polymarket.game_markets.trade_tape_errors import MissingTradeTapeError
from rivus.adapters.polymarket.market_data.price_loader import PolymarketPriceLoader
from rivus.core.market_data.client import Bar
from rivus.core.market_data.constant import NbaQualityPolicy
from rivus.core.prediction_markets.data.nba_game_date import et_game_date

logger = logging.getLogger(__name__)


def _freq_to_seconds(frequency: str) -> int:
    """Convert a frequency string to an integer number of seconds.

    Supported suffixes: s (seconds), m (minutes), h (hours).
    """
    if frequency.endswith("s"):
        return int(frequency[:-1])
    if frequency.endswith("m"):
        return int(frequency[:-1]) * 60
    if frequency.endswith("h"):
        return int(frequency[:-1]) * 3600
    raise ValueError(
        f"Unrecognised frequency string {frequency!r} (expected e.g. '15s', '5m', '1h')"
    )


class NbaBarSource:
    """BarFetchSource that produces NBA per-game bars via produce_bars().

    Intended for use as the fallback source in HistoricalDataFetcher for
    polymarket_nba: instruments when the per-game daily-parquet cache is absent.
    ``fetch_window`` is called by HistoricalDataFetcher on a cache miss.
    """

    def __init__(
        self,
        price_loader: PolymarketPriceLoader,
        trade_loader: Optional[NbaTradeVolumeLoader],
        *,
        price_only_ok: bool,
    ) -> None:
        """``trade_loader=None`` with ``price_only_ok=True`` is the paper/live wiring
        (price-only snapshots, volume "0.0", unchanged). ``price_only_ok=False`` (backtest)
        with no loader makes a cache miss raise instead of writing a zero-volume bar file
        at the canonical key. Pass an ``NbaTradeVolumeLoader`` to produce real volume."""
        self._loader = price_loader
        self._trade_loader = trade_loader
        self._price_only_ok = price_only_ok

    def fetch_window(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        **kwargs: object,
    ) -> List[Bar]:
        """Produce bars for one ``polymarket_nba:<game_id>`` and return those in ``[start, end)``.

        Extra ``**kwargs`` from ``HistoricalDataFetcher`` are ignored.
        """
        _, game_id = instrument_id.split(":", 1)
        earliest = self._loader.earliest_timestamp(game_id)
        if earliest is None:
            raise RuntimeError(
                f"NbaBarSource: no price data for game_id={game_id!r} in the price loader. "
                "Ensure the game is present in nba_prices_parquet_path."
            )
        if self._trade_loader is None and not self._price_only_ok:
            raise MissingTradeTapeError(
                game_id,
                "bar-file miss in a backtest and no trade tape is wired, so producing bars here "
                "would write a zero-volume (unfillable) file at the canonical key. Run "
                "scripts/fetch_polymarket_nba_trades.py then scripts/produce_nba_bars.py first",
            )
        game_date = et_game_date(game_id)
        freq_s = _freq_to_seconds(frequency)
        logger.info(
            "NbaBarSource: producing bars on cache miss",
            extra={"game_id": game_id, "game_date": game_date, "frequency": frequency},
        )
        produced = produce_bars(
            game_id,
            game_date,
            frequency_seconds=freq_s,
            loaders=NbaBarLoaders(self._loader, self._trade_loader),
            # Backtest (price_only_ok False) raises on corrupt data: a study must not run on it.
            # Paper/live (price_only_ok True) reports at ERROR and continues: halting a running
            # engine on a feed glitch is worse (same policy as NbaLiveBarProducer).
            quality_policy=(
                NbaQualityPolicy.REPORT if self._price_only_ok else NbaQualityPolicy.RAISE
            ),
        )
        log_violations(game_id, produced.violations)
        bars: List[Bar] = []
        for record in produced.bars:
            ts = record["timestamp"].to_pydatetime()
            if ts < start or ts >= end:
                continue
            bars.append(
                Bar(
                    instrument_id=record["instrument_id"],
                    timestamp=ts,
                    open=float(record["open"]),
                    high=float(record["high"]),
                    low=float(record["low"]),
                    close=float(record["close"]),
                    volume=float(record["volume"]),
                    buy_volume=float(record["buy_volume"]),
                    sell_volume=float(record["sell_volume"]),
                )
            )
        return bars

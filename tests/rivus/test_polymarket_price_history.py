"""Price history never comes back shorter or coarser than asked, and NBA prices are its trades."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rivus.adapters.polymarket.game_markets.nba_price_client import PolymarketNbaPriceClient
from rivus.adapters.polymarket.game_markets.nba_tape_types import NbaTapeMarket
from rivus.adapters.polymarket.game_markets.nba_trade_tape import tape_prices, write_trade_tape
from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.adapters.polymarket.market_data.errors import PolymarketPriceResolutionError
from rivus.adapters.polymarket.market_data.price_loader import PolymarketPriceLoader
from rivus.adapters.polymarket.market_data.trade_types import PolymarketTrade
from rivus.core.prediction_markets.constant import NBA_TRADE_BAR_SOURCE_VERSION

_DAY = 86_400
_NOW = 2_000 * _DAY


class _Response:
    status_code = 200

    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return {"data": self._rows, "pagination": {"has_more": False, "next_cursor": None}}


class _DecayingVenue:
    """Keeps 60s samples for ``fine_days`` back and 1800s samples for everything."""

    def __init__(self, fine_days: int) -> None:
        self._fine_from = _NOW - fine_days * _DAY

    def get(self, _url: str, *, params: dict[str, int], timeout: float) -> _Response:
        assert params["end"] - params["start"] <= 15 * _DAY
        spacing = params.get("bucketSeconds", 1800)
        first = params["start"] if spacing >= 1800 else max(params["start"], self._fine_from)
        first += -first % spacing
        return _Response(
            [
                {"timestamp": ts, "price": 0.5, "resolution_seconds": spacing}
                for ts in range(first, params["end"], spacing)
            ]
        )


def _history(fine_days: int, window_days: int, minutes: int) -> list[tuple[int, float]]:
    client = PolymarketDataClient()
    client._session = _DecayingVenue(fine_days)
    return asyncio.run(
        client.get_price_history("token", _NOW - window_days * _DAY, _NOW, fidelity=minutes)
    )


@given(fine_days=st.integers(1, 40), window_days=st.integers(1, 40))
def test_a_window_is_served_whole_at_the_asked_spacing_or_refused(
    fine_days: int, window_days: int
) -> None:
    if window_days > fine_days:
        with pytest.raises(PolymarketPriceResolutionError):
            _history(fine_days, window_days, minutes=1)
    else:
        stamps = [ts for ts, _ in _history(fine_days, window_days, minutes=1)]
        assert stamps == list(range(_NOW - window_days * _DAY, _NOW, 60))


class _CoarseTailVenue:
    """Starts where asked, but the bucketed rows are coarser than asked."""

    def get(self, _url: str, *, params: dict[str, int], timeout: float) -> _Response:
        return _Response(
            [
                {"timestamp": ts, "price": 0.5, "resolution_seconds": 1800}
                for ts in range(params["start"], params["end"], 1800)
            ]
        )


def test_rows_coarser_than_asked_are_refused_even_when_none_is_missing_at_the_start() -> None:
    client = PolymarketDataClient()
    client._session = _CoarseTailVenue()

    with pytest.raises(PolymarketPriceResolutionError):
        asyncio.run(client.get_price_history("token", _NOW - _DAY, _NOW, fidelity=1))


def test_live_history_prices_are_marked_as_trade_built() -> None:
    trade = PolymarketTrade(
        condition_id="c",
        asset_id="yes",
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=Decimal("0.4"),
        size=Decimal("1"),
        side="buy",
        transaction_hash="t",
        proxy_wallet="0x0",
        stable_identity="t",
    )

    loader = PolymarketNbaPriceClient.for_bar_fetch()._prices("g", [trade])

    assert loader.source_version("g") == NBA_TRADE_BAR_SOURCE_VERSION


def test_nba_prices_are_the_tape_trades_in_tape_order(tmp_path: Path) -> None:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    trades = [
        PolymarketTrade(
            condition_id="c",
            asset_id="yes",
            timestamp=start + timedelta(seconds=offset),
            price=Decimal(price),
            size=Decimal("1"),
            side="buy",
            transaction_hash=price,
            proxy_wallet="0x0",
            stable_identity=price,
        )
        for offset, price in ((0, "0.41"), (5, "0.44"), (5, "0.43"), (9, "0.47"))
    ]
    end = int(start.timestamp()) + 60
    write_trade_tape(
        tmp_path, "g", NbaTapeMarket("c", "yes", "no", int(start.timestamp()), end), trades
    )
    path = tmp_path / "prices.parquet"
    tape_prices(tmp_path, ["g"]).to_parquet(path, index=False)

    loader = PolymarketPriceLoader(str(path))
    seen = loader.prices_in_window("g", start, start + timedelta(minutes=1))

    assert [price for _, price in seen] == [trade.price for trade in trades]
    assert loader.source_version("g") == NBA_TRADE_BAR_SOURCE_VERSION

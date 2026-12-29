"""PolymarketStreamingClient trade-frame clock and RollingContractCoordinator prompt pruning."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import MagicMock

from rivus.adapters.polymarket.market_data.streaming import PolymarketStreamingClient
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.types import PredictionContractSubtype
from rivus.core.prediction_markets.rolling_contract_coordinator import (
    RollingContractCoordinator,
    RolloverEngineHooks,
)
from rivus.core.trading.realtime.feed_outage_classification import FeedOutageClassification

_T0 = datetime(2026, 12, 14, 6, 0, tzinfo=timezone.utc)


def _spec(
    instrument_id: str, yes_token: str, no_token: str, expiry: datetime
) -> PredictionContractSpec:
    return PredictionContractSpec(
        instrument_id=instrument_id,
        venue="polymarket",
        condition_id=f"cond-{yes_token}",
        yes_token_id=yes_token,
        no_token_id=no_token,
        underlying="BTC",
        strike_usd=None,
        expiry=expiry,
        contract_subtype=PredictionContractSubtype.DIRECTION,
        duration_minutes=15,
        market_start=expiry - timedelta(hours=1),
        question=f"Will BTC be up by {expiry.isoformat()}?",
        slug=instrument_id,
        tick_size=Decimal("0.01"),
    )


def test_book_frames_advance_market_clock_without_advancing_trade_clock() -> None:
    spec = _spec("polymarket:btc-0615", "yes-1", "no-1", _T0 + timedelta(minutes=15))
    client = PolymarketStreamingClient([spec])
    client._connected = True
    ts_ms = int(_T0.timestamp() * 1000)

    client._on_message(
        None,
        (
            '{"event_type":"book","asset_id":"yes-1","timestamp":'
            f'"{ts_ms}","bids":[{{"price":"0.49","size":"10"}}],'
            '"asks":[{"price":"0.51","size":"10"}]}'
        ),
    )

    assert client.last_market_frame_at is not None
    assert client.last_market_frame_at_for(spec.instrument_id) is not None
    assert client.last_trade_frame_at is None
    assert client.last_trade_frame_at_for(spec.instrument_id) is None

    client._on_message(
        None,
        (
            '{"event_type":"last_trade_price","asset_id":"yes-1","timestamp":'
            f'"{ts_ms + 1000}","price":"0.50","size":"5","side":"BUY"}}'
        ),
    )

    assert client.last_trade_frame_at is not None
    assert client.last_trade_frame_at_for(spec.instrument_id) is not None
    assert FeedOutageClassification.WS_LIVE_ZERO_TRADES == "ws_live_zero_trades"

    client._connected = False
    client.unsubscribe_contracts([spec.instrument_id])
    assert client.last_market_frame_at_for(spec.instrument_id) is None
    assert client.last_trade_frame_at_for(spec.instrument_id) is None


def test_rolling_coordinator_prunes_retired_flat_contract_without_24h_delay() -> None:
    c1 = _spec("polymarket:btc-0615", "yes-1", "no-1", _T0 + timedelta(minutes=15))
    c2 = _spec("polymarket:btc-0630", "yes-2", "no-2", _T0 + timedelta(minutes=30))
    c3 = _spec("polymarket:btc-0645", "yes-3", "no-3", _T0 + timedelta(minutes=45))
    published: list[dict[str, PredictionContractSpec]] = []
    evicted: list[str] = []
    allow_evict = False
    is_flat = True

    client = MagicMock()
    client.disconnect_requested = False

    def _prune(instrument_id: str) -> bool:
        if not allow_evict:
            return False
        evicted.append(instrument_id)
        return True

    coordinator = RollingContractCoordinator(
        initial_specs={c1.instrument_id: c1, c2.instrument_id: c2},
        discover=lambda _now: [c2, c3],
        streaming_client=client,
        spawn_thread=lambda target, name: MagicMock(),
        engine_hooks=RolloverEngineHooks(
            publish_specs=lambda specs: published.append(dict(specs)),
            position_is_flat=lambda _iid: is_flat,
            prune_reconciliation_baseline=_prune,
        ),
    )

    roll_time = c1.expiry + timedelta(seconds=30)
    coordinator.refresh_once(roll_time)
    client.unsubscribe_contracts.assert_called_once_with([c1.instrument_id])
    assert c1.instrument_id not in coordinator.specs_snapshot
    assert c1.instrument_id in published[-1]
    assert evicted == []

    allow_evict = True
    coordinator.refresh_once(roll_time + timedelta(seconds=30))
    assert evicted == [c1.instrument_id]
    assert c1.instrument_id not in published[-1]
    assert set(published[-1]) == {c2.instrument_id, c3.instrument_id}

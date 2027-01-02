"""Tests for runtime-discovery manual-holding exclusion and drift-based sell capping."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Generator
from datetime import datetime, timezone
from decimal import Decimal
from typing import cast
from unittest.mock import MagicMock, patch

import pytest

from rivus.adapters.polymarket.trading import exchange_adapter as adapter_mod
from rivus.adapters.polymarket.trading.exchange_adapter import (
    PolymarketExchangeAdapter,
    VenueHolding,
)
from rivus.adapters.polymarket.trading.positions import PolymarketPositionsUnavailableError
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.signal import Signal, SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.prediction_markets.contracts.prediction_contract import ContractSide
from rivus.core.prediction_markets.contracts.types import DiscoveredMarket
from rivus.core.trading.engine.account_comparison import FirstStartHoldingError
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter
from rivus.core.trading.engine.fee.rate_source import FeeRateSource
from rivus.core.trading.engine.trading_engine import EngineConfig, TradingEngine
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule
from rivus.core.trading.exchange import Order

_MARKET = "polymarket_sports:demo-home-away-2027-01-01"
_YES_TOKEN = "11111111111111111111"
_NO_TOKEN = "22222222222222222222"
_CONDITION_ID = "0x" + "a" * 64
_MODULE = "rivus.adapters.polymarket.trading.exchange_adapter"


class _IdleStrategy(StrategyBase):
    @classmethod
    def required_warmup_bars(cls) -> dict[str, int]:
        return {"1m": 0}

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        return []


def _discovered_spec(instrument_id: str = _MARKET) -> DiscoveredMarket:
    return DiscoveredMarket(
        instrument_id=instrument_id,
        condition_id=_CONDITION_ID,
        yes_token_id=_YES_TOKEN,
        no_token_id=_NO_TOKEN,
        tick_size="0.01",
        neg_risk=False,
        gamma_market_row=None,
    )


def _engine(*, initial_position: Decimal = Decimal("0")) -> TradingEngine:
    engine = TradingEngine(
        strategy=_IdleStrategy(),
        execution_adapter=SimulatedAdapter(),
        config=EngineConfig(initial_capital=Decimal("1000"), primary_frequency="1m"),
    )
    if initial_position != 0:
        engine._tracker.seed_position(
            instrument_id=_MARKET,
            quantity=initial_position,
            entry_price=Decimal("0.50"),
            current_price=Decimal("0.50"),
        )
    return engine


def _fee_rates() -> FeeRateSource:
    schedule = VenueFeeSchedule(
        condition_id=_CONDITION_ID,
        captured_at=datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc),
        source_host="gamma-api.polymarket.com",
        fee_type="sports_fees_v2",
        fees_enabled=True,
        rate=Decimal("0.05"),
        exponent=1,
        taker_only=True,
        rebate_rate=Decimal("0"),
    )
    source = MagicMock(spec=FeeRateSource)
    source.schedule_for.return_value = schedule
    return cast(FeeRateSource, source)


def _make_adapter(
    monkeypatch: pytest.MonkeyPatch,
    specs: dict[str, DiscoveredMarket],
    positions_fn: Callable[..., list[dict[str, str]]],
) -> Generator[tuple[PolymarketExchangeAdapter, MagicMock], None, None]:
    monkeypatch.setattr(f"{_MODULE}.require_deployed_env_for", lambda what: None)
    monkeypatch.setattr(
        f"{_MODULE}.polymarket_positions.fetch_open_positions",
        positions_fn,
    )
    client = MagicMock()
    client.get_open_orders.return_value = []
    client.order_book.return_value = {
        "min_order_size": "5",
        "bids": [{"price": "0.49", "size": "200"}],
        "asks": [{"price": "0.51", "size": "200"}],
        "timestamp": str(int(datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc).timestamp())),
    }
    client.create_order.return_value = object()
    client.order_number.return_value = "0x" + "b" * 64
    client.post_order.return_value = {"orderID": "0x" + "c" * 64}
    with patch(f"{_MODULE}.build_clob_client", return_value=client):
        adapter = PolymarketExchangeAdapter(
            contract_specs=lambda: specs,
            fee_rates=_fee_rates(),
            unpriced_instruments=lambda: frozenset(),
        )
    adapter._min_order_size_by_token[_YES_TOKEN] = Decimal("5")
    adapter._min_order_size_by_token[_NO_TOKEN] = Decimal("5")
    try:
        yield adapter, client
    finally:
        adapter.close()


@pytest.mark.parametrize(
    ("token_side", "asset_id", "shares"),
    [
        (ContractSide.YES, _YES_TOKEN, Decimal("25")),
        (ContractSide.NO, _NO_TOKEN, Decimal("30")),
    ],
    ids=["yes-token", "no-token"],
)
def test_runtime_discovery_leaves_manual_holdings_alone(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    token_side: ContractSide,
    asset_id: str,
    shares: Decimal,
) -> None:
    specs = {_MARKET: _discovered_spec()}
    reads = 0

    def _positions(*_args: object, **_kwargs: object) -> list[dict[str, str]]:
        nonlocal reads
        reads += 1
        return [{"asset": asset_id, "size": str(shares), "avgPrice": "0.45"}]

    gen = _make_adapter(monkeypatch, specs, _positions)
    adapter, client = next(gen)
    try:
        engine = _engine(initial_position=Decimal("0"))
        caplog.set_level(logging.WARNING, logger=_MODULE)

        first = adapter.reconcile_registered_instrument(engine, _MARKET)
        second = adapter.reconcile_registered_instrument(engine, _MARKET)

        assert first is False
        assert second is False
        assert _MARKET not in adapter._holdings
        assert engine._tracker.get_position_quantity(_MARKET) == Decimal("0")
        assert engine.trades == []
        assert reads == 1

        warnings = [
            rec
            for rec in caplog.records
            if rec.levelno >= logging.WARNING and getattr(rec, "instrument_id", None) == _MARKET
        ]
        assert len(warnings) == 1
        rec = warnings[0]
        assert rec.message == "polymarket_discovered_market_manual_holding_skipped"
        assert rec.__dict__["token_side"] == token_side.value
        assert rec.__dict__["token_id"] == asset_id
        assert rec.__dict__["venue_shares"] == str(shares)

        sell_attempt = adapter.submit_order(
            Order(
                order_id="sell-manual",
                instrument_id=_MARKET,
                order_type=SignalOrderType.LIMIT,
                side="sell" if token_side is ContractSide.YES else "buy",
                quantity=shares,
                limit_price=Decimal("0.55"),
                reduce_only=True,
            )
        )
        assert sell_attempt.success is False
        assert sell_attempt.decline_reason is OrderDeclineReason.HOLDINGS_UNRECONCILED
        client.post_order.assert_not_called()
    finally:
        gen.close()


def test_runtime_discovery_flat_wallet_activates_and_trades_normally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = {_MARKET: _discovered_spec()}
    gen = _make_adapter(monkeypatch, specs, lambda *_a, **_kw: [])
    adapter, client = next(gen)
    try:
        engine = _engine(initial_position=Decimal("0"))
        assert adapter.reconcile_registered_instrument(engine, _MARKET) is True
        assert adapter._holdings[_MARKET] == VenueHolding.flat()
        assert engine._tracker.get_position_quantity(_MARKET) == Decimal("0")

        submission = adapter.submit_order(
            Order(
                order_id="buy-flat",
                instrument_id=_MARKET,
                order_type=SignalOrderType.LIMIT,
                side="buy",
                quantity=Decimal("10"),
                limit_price=Decimal("0.50"),
            )
        )
        assert submission.success is True
        client.create_order.assert_called_once()
        client.post_order.assert_called_once()
    finally:
        gen.close()


@pytest.mark.parametrize(
    ("asset_id", "shares", "recorded", "expected_holding"),
    [
        (_YES_TOKEN, Decimal("40"), Decimal("40"), VenueHolding(Decimal("40"), Decimal("0"))),
        (_NO_TOKEN, Decimal("40"), Decimal("-40"), VenueHolding(Decimal("0"), Decimal("40"))),
    ],
    ids=["bot-owned-yes", "bot-owned-no"],
)
def test_runtime_discovery_keeps_bot_owned_position(
    monkeypatch: pytest.MonkeyPatch,
    asset_id: str,
    shares: Decimal,
    recorded: Decimal,
    expected_holding: VenueHolding,
) -> None:
    specs = {_MARKET: _discovered_spec()}
    gen = _make_adapter(
        monkeypatch,
        specs,
        lambda *_a, **_kw: [{"asset": asset_id, "size": str(shares), "avgPrice": "0.50"}],
    )
    adapter, _client = next(gen)
    try:
        engine = _engine(initial_position=recorded)
        assert adapter.reconcile_registered_instrument(engine, _MARKET) is True
        assert adapter._holdings[_MARKET] == expected_holding
        assert engine._tracker.get_position_quantity(_MARKET) == recorded
    finally:
        gen.close()


def test_startup_check_still_refuses_manual_shares(monkeypatch: pytest.MonkeyPatch) -> None:
    specs = {_MARKET: _discovered_spec()}
    gen = _make_adapter(
        monkeypatch,
        specs,
        lambda *_a, **_kw: [{"asset": _YES_TOKEN, "size": "50", "avgPrice": "0.50"}],
    )
    adapter, _client = next(gen)
    try:
        engine = _engine(initial_position=Decimal("0"))
        with pytest.raises(FirstStartHoldingError, match="50"):
            adapter.reconcile_at_startup(engine)
    finally:
        gen.close()


def _seed_quiescent(adapter: PolymarketExchangeAdapter, holding: VenueHolding) -> None:
    adapter._holdings[_MARKET] = holding
    adapter._activity_at[_MARKET] = time.monotonic() - (
        adapter_mod.VENUE_DRIFT_QUIESCENCE_SECONDS + 10.0
    )
    adapter._next_drift_read_at = 0.0


def test_drift_partial_manual_sell_caps_yes_sell_and_decrements_on_fill(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    specs = {_MARKET: _discovered_spec()}
    wallet_rows: list[dict[str, str]] = [
        {"asset": _YES_TOKEN, "size": "40.789", "avgPrice": "0.50"}
    ]
    gen = _make_adapter(monkeypatch, specs, lambda *_a, **_kw: wallet_rows)
    adapter, client = next(gen)
    try:
        _seed_quiescent(adapter, VenueHolding(Decimal("100"), Decimal("0")))
        caplog.set_level(logging.WARNING, logger=_MODULE)

        adapter.poll_holdings_drift()
        submission = adapter.submit_order(
            Order(
                order_id="sell-partial",
                instrument_id=_MARKET,
                order_type=SignalOrderType.LIMIT,
                side="sell",
                quantity=Decimal("100"),
                limit_price=Decimal("0.60"),
                reduce_only=True,
            )
        )

        assert submission.success is True
        kwargs = client.create_order.call_args.kwargs
        assert kwargs["side"] == "SELL"
        assert kwargs["token_id"] == _YES_TOKEN
        assert kwargs["size"] == pytest.approx(40.78)
        cap_logs = [
            rec
            for rec in caplog.records
            if rec.message == "polymarket_sell_order_capped_to_wallet_holdings"
        ]
        assert len(cap_logs) == 1
        assert cap_logs[0].__dict__["instrument_id"] == _MARKET
        assert cap_logs[0].__dict__["requested_qty"] == "100.00"
        assert cap_logs[0].__dict__["capped_qty"] == "40.78"

        # Fill the capped 40.78 sell -> remaining cap drops to 0, preventing a repeat oversell.
        client.get_order.return_value = {"status": "MATCHED", "size_matched": "40.78"}
        client.get_trades_paginated.return_value = {"trades": [], "next_cursor": "LTE="}
        client.condition_id.return_value = _CONDITION_ID
        fills = adapter.get_fills("sell-partial")
        assert sum((f.quantity for f in fills), Decimal("0")) == Decimal("40.78")

        client.post_order.reset_mock()
        follow_up = adapter.submit_order(
            Order(
                order_id="sell-after-fill",
                instrument_id=_MARKET,
                order_type=SignalOrderType.LIMIT,
                side="sell",
                quantity=Decimal("59.22"),
                limit_price=Decimal("0.60"),
                reduce_only=True,
            )
        )
        assert follow_up.success is False
        assert follow_up.decline_reason is OrderDeclineReason.EXCEEDS_HELD_TOKEN
        client.post_order.assert_not_called()
    finally:
        gen.close()


def test_drift_full_manual_sell_suppresses_sell_orders(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    specs = {_MARKET: _discovered_spec()}
    gen = _make_adapter(monkeypatch, specs, lambda *_a, **_kw: [])
    adapter, client = next(gen)
    try:
        _seed_quiescent(adapter, VenueHolding(Decimal("100"), Decimal("0")))
        caplog.set_level(logging.WARNING, logger=_MODULE)

        adapter.poll_holdings_drift()
        for idx in range(2):
            result = adapter.submit_order(
                Order(
                    order_id=f"sell-full-{idx}",
                    instrument_id=_MARKET,
                    order_type=SignalOrderType.LIMIT,
                    side="sell",
                    quantity=Decimal("100"),
                    limit_price=Decimal("0.60"),
                    reduce_only=True,
                )
            )
            assert result.success is False
            assert result.decline_reason is OrderDeclineReason.EXCEEDS_HELD_TOKEN

        client.create_order.assert_not_called()
        client.post_order.assert_not_called()
        cap_logs = [
            rec
            for rec in caplog.records
            if rec.message == "polymarket_sell_order_capped_to_wallet_holdings"
        ]
        assert len(cap_logs) >= 1
        assert cap_logs[0].__dict__["instrument_id"] == _MARKET
        assert cap_logs[0].__dict__["capped_qty"] == "0.00"
    finally:
        gen.close()


def test_drift_partial_manual_sell_caps_no_close_and_never_caps_buy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = {_MARKET: _discovered_spec()}
    wallet_rows: list[dict[str, str]] = [{"asset": _NO_TOKEN, "size": "40", "avgPrice": "0.45"}]
    gen = _make_adapter(monkeypatch, specs, lambda *_a, **_kw: wallet_rows)
    adapter, client = next(gen)
    try:
        # Closing NO routes as a venue SELL of the NO token when engine sends side="buy".
        _seed_quiescent(adapter, VenueHolding(Decimal("0"), Decimal("100")))
        adapter.poll_holdings_drift()

        no_close = adapter.submit_order(
            Order(
                order_id="close-no",
                instrument_id=_MARKET,
                order_type=SignalOrderType.LIMIT,
                side="buy",
                quantity=Decimal("100"),
                limit_price=Decimal("0.40"),
                reduce_only=True,
            )
        )
        assert no_close.success is True
        assert client.create_order.call_args.kwargs["side"] == "SELL"
        assert client.create_order.call_args.kwargs["token_id"] == _NO_TOKEN
        assert client.create_order.call_args.kwargs["size"] == pytest.approx(40.0)

        # True venue BUY orders are never capped even if a sell cap exists on the opposite token.
        client.create_order.reset_mock()
        adapter._holdings[_MARKET] = VenueHolding.flat()
        adapter._wallet_sell_caps[(_MARKET, ContractSide.YES)] = Decimal("0")
        buy = adapter.submit_order(
            Order(
                order_id="open-yes",
                instrument_id=_MARKET,
                order_type=SignalOrderType.LIMIT,
                side="buy",
                quantity=Decimal("25"),
                limit_price=Decimal("0.50"),
            )
        )
        assert buy.success is True
        assert client.create_order.call_args.kwargs["side"] == "BUY"
        assert client.create_order.call_args.kwargs["token_id"] == _YES_TOKEN
        assert client.create_order.call_args.kwargs["size"] == pytest.approx(25.0)
    finally:
        gen.close()


def test_drift_failed_wallet_read_fails_closed_without_capping_to_zero(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    specs = {_MARKET: _discovered_spec()}

    def _boom(*_a: object, **_kw: object) -> list[dict[str, str]]:
        raise PolymarketPositionsUnavailableError("positions endpoint unavailable")

    gen = _make_adapter(monkeypatch, specs, _boom)
    adapter, client = next(gen)
    try:
        _seed_quiescent(adapter, VenueHolding(Decimal("100"), Decimal("0")))
        caplog.set_level(logging.ERROR, logger=_MODULE)

        adapter.poll_holdings_drift()

        assert adapter._holdings[_MARKET] == VenueHolding(Decimal("100"), Decimal("0"))
        assert adapter._wallet_sell_caps == {}
        assert any(rec.message == "polymarket_holdings_drift_read_failed" for rec in caplog.records)

        # A failed read never drops the position or substitutes a zero cap.
        submission = adapter.submit_order(
            Order(
                order_id="sell-after-read-fail",
                instrument_id=_MARKET,
                order_type=SignalOrderType.LIMIT,
                side="sell",
                quantity=Decimal("100"),
                limit_price=Decimal("0.60"),
                reduce_only=True,
            )
        )
        assert submission.success is True
        assert client.create_order.call_args.kwargs["size"] == pytest.approx(100.0)
    finally:
        gen.close()


def test_normal_sell_when_wallet_covers_request_submits_exact_size_and_clears_stale_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = {_MARKET: _discovered_spec()}
    wallet_rows: list[dict[str, str]] = [{"asset": _YES_TOKEN, "size": "100", "avgPrice": "0.50"}]
    gen = _make_adapter(monkeypatch, specs, lambda *_a, **_kw: wallet_rows)
    adapter, client = next(gen)
    try:
        _seed_quiescent(adapter, VenueHolding(Decimal("100"), Decimal("0")))
        adapter._wallet_sell_caps[(_MARKET, ContractSide.YES)] = Decimal("40")

        adapter.poll_holdings_drift()
        assert (_MARKET, ContractSide.YES) not in adapter._wallet_sell_caps

        submission = adapter.submit_order(
            Order(
                order_id="sell-full-covered",
                instrument_id=_MARKET,
                order_type=SignalOrderType.LIMIT,
                side="sell",
                quantity=Decimal("100"),
                limit_price=Decimal("0.60"),
                reduce_only=True,
            )
        )
        assert submission.success is True
        assert client.create_order.call_args.kwargs["size"] == pytest.approx(100.0)
        assert cast(Decimal, adapter._orders["sell-full-covered"].size) == Decimal("100.00")
    finally:
        gen.close()


def test_drift_sell_cap_tracks_subsequent_buy_fill_and_clears_on_reconcile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = {_MARKET: _discovered_spec()}
    gen = _make_adapter(
        monkeypatch,
        specs,
        lambda *_a, **_kw: [{"asset": _YES_TOKEN, "size": "120", "avgPrice": "0.50"}],
    )
    adapter, client = next(gen)
    try:
        adapter._holdings[_MARKET] = VenueHolding(Decimal("100"), Decimal("0"))
        adapter._wallet_sell_caps[(_MARKET, ContractSide.YES)] = Decimal("40")

        buy = adapter.submit_order(
            Order(
                order_id="buy-top-up",
                instrument_id=_MARKET,
                order_type=SignalOrderType.LIMIT,
                side="buy",
                quantity=Decimal("20"),
                limit_price=Decimal("0.50"),
            )
        )
        assert buy.success is True
        client.get_order.return_value = {"status": "MATCHED", "size_matched": "20"}
        client.get_trades_paginated.return_value = {"trades": [], "next_cursor": "LTE="}
        client.condition_id.return_value = _CONDITION_ID
        adapter.get_fills("buy-top-up")
        assert adapter._wallet_sell_caps[(_MARKET, ContractSide.YES)] == Decimal("60")

        # Reconcile from a fresh venue read clears the stale cap.
        adapter.reconcile_holdings(specs, lambda _i: Decimal("120"), 5.0)
        assert (_MARKET, ContractSide.YES) not in adapter._wallet_sell_caps
    finally:
        gen.close()


def test_pre_send_recheck_declines_when_wallet_cap_appears_after_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = {_MARKET: _discovered_spec()}
    gen = _make_adapter(monkeypatch, specs, lambda *_a, **_kw: [])
    adapter, client = next(gen)
    try:
        adapter._holdings[_MARKET] = VenueHolding(Decimal("100"), Decimal("0"))
        adapter._min_order_size_by_token.pop(_YES_TOKEN, None)

        def _book_with_concurrent_cap(_token_id: str, _timeout: float) -> dict[str, object]:
            adapter._wallet_sell_caps[(_MARKET, ContractSide.YES)] = Decimal("0")
            return {
                "min_order_size": "5",
                "bids": [{"price": "0.49", "size": "200"}],
                "asks": [{"price": "0.51", "size": "200"}],
            }

        client.order_book.side_effect = _book_with_concurrent_cap
        result = adapter.submit_order(
            Order(
                order_id="sell-race",
                instrument_id=_MARKET,
                order_type=SignalOrderType.LIMIT,
                side="sell",
                quantity=Decimal("100"),
                limit_price=Decimal("0.60"),
                reduce_only=True,
            )
        )
        assert result.success is False
        assert result.decline_reason is OrderDeclineReason.HOLDING_CHANGED_BEFORE_SEND
        client.post_order.assert_not_called()
    finally:
        gen.close()

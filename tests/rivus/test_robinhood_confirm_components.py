"""A Robinhood confirm engine's runtime builds, and its own LiveAdapter can send nothing."""

from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest

from rivus.adapters.robinhood import live_wiring
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.orders.limit_request import LimitFillRequest

BAR = Bar(
    instrument_id="AAPL",
    timestamp=datetime(2026, 11, 3, 15, 0, tzinfo=timezone.utc),
    frequency=Frequency.M_1,
    open=10.0,
    high=10.0,
    low=10.0,
    close=10.0,
    volume=1.0,
    trade_count=1,
    is_sealed=True,
)


def test_confirm_components_build_and_admit_no_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    state_store = SimpleNamespace(
        record_inflight_order=None, name_inflight_order=None, load_inflight_orders=dict
    )
    live_io = SimpleNamespace(
        open_state_store=lambda path: state_store, sleeper=lambda s: None, monotonic=lambda: 0.0
    )
    monkeypatch.setattr(live_wiring, "require_deployed_env_for", lambda what: None)
    monkeypatch.setattr(live_wiring, "require_live_io", lambda: live_io)
    monkeypatch.setattr(
        "rivus.core.trading.realtime.runtime_components.require_live_io", lambda: live_io
    )
    config = SimpleNamespace(
        exchange="ROBINHOOD_EQUITY",
        venue_declaration_policy="declared",
        execution_account_id="acct-1",
        strategy_name="s",
        fill_timeout_seconds=1.0,
    )

    components = live_wiring.robinhood_confirm_components(config, None)

    result = components.execution_adapter.try_fill_limit_order(
        LimitFillRequest(
            instrument_id="AAPL",
            order_id="o-1",
            quantity=Decimal("1"),
            limit_price=Decimal("10"),
            reduce_only=False,
        ),
        BAR,
        datetime(2026, 1, 2, tzinfo=timezone.utc),
    )
    assert result.filled is False
    assert result.declined is OrderDeclineReason.CONFIRM_ENGINE_CANNOT_SEND

"""Two-account Robinhood binding: live bot start, restart, reconciliation and order placement.

Drives the real ``RobinhoodExchangeAdapter``, ``RobinhoodVenue``, ``robinhood_components``,
``RobinhoodMCPAdapter`` and ``VenueProvider`` over an in-memory two-account MCP server
(``httpx.MockTransport``) where another account appears at index 0. Nothing reaches a real broker.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from decimal import Decimal
from functools import partial
from types import SimpleNamespace
from typing import cast

import httpx
import pytest

from rivus.adapters.local.brokers.trading_authorization import TradingAuthorizationStore
from rivus.adapters.robinhood import market_data_exchange
from rivus.adapters.robinhood.descriptor import ROBINHOOD_VENUE_ID
from rivus.adapters.robinhood.live_wiring import robinhood_components
from rivus.adapters.robinhood.market_data_exchange import RobinhoodExchangeAdapter
from rivus.adapters.robinhood.market_data_venue import RobinhoodVenue
from rivus.adapters.trading.connections.venue_provider import VenueProvider
from rivus.core.contracts.constant import VENUE_DECLARATION_POLICY
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import EligibleVenue, OrderDeclineReason
from rivus.core.contracts.venue.types import CredentialOwner, VenueAssetClass
from rivus.core.infra.config.errors import ConfigValidationError
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.trading.brokers.errors import BrokerDataError
from rivus.core.trading.engine.account_comparison import (
    AccountComparisonStatus,
    AccountComparisonTracker,
    InstrumentAccountState,
)
from rivus.core.trading.engine.portfolio.tracker import PortfolioTracker
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.engine.venue.registry import VenueRegistry
from rivus.core.trading.exchange import Order
from rivus.core.trading.live.io import StateStore
from rivus.core.trading.realtime.live_runner import LiveRunner

INSTRUMENT = "alpaca_equity:AAPL"
OTHER_ACCOUNT = "RH-OTHER-0"
BOUND_ACCOUNT = "RH-BOUND-1"


def _data(value: JsonValue) -> JsonValue:
    return {"result": {"data": value}}


class _TwoAccountMcpServer:
    """In-memory Robinhood MCP server serving distinct state per account id."""

    def __init__(self, account_rows: list[dict[str, JsonValue]]) -> None:
        self.account_rows = account_rows
        self.portfolios: dict[str, dict[str, JsonValue]] = {
            OTHER_ACCOUNT: {
                "account_number": OTHER_ACCOUNT,
                "equity": "50000",
                "cash": "25000",
                "buying_power": "25000",
            },
            BOUND_ACCOUNT: {
                "account_number": BOUND_ACCOUNT,
                "equity": "5000",
                "cash": "4800",
                "buying_power": "4800",
            },
        }
        self.positions: dict[str, list[dict[str, JsonValue]]] = {
            OTHER_ACCOUNT: [
                {
                    "symbol": "AAPL",
                    "quantity": "50",
                    "average_buy_price": "180.00",
                    "current_price": "190.00",
                }
            ],
            BOUND_ACCOUNT: [
                {
                    "symbol": "AAPL",
                    "quantity": "2",
                    "average_buy_price": "185.00",
                    "current_price": "190.00",
                }
            ],
        }
        self.orders: dict[str, list[dict[str, JsonValue]]] = {
            # An open BUY on AAPL rests on OTHER_ACCOUNT (index 0): it must never block or
            # leak into BOUND_ACCOUNT.
            OTHER_ACCOUNT: [
                {
                    "id": "rh-other-open-buy",
                    "symbol": "AAPL",
                    "side": "buy",
                    "quantity": "10",
                    "type": "limit",
                    "price": "185.00",
                    "state": "queued",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
            ],
            BOUND_ACCOUNT: [],
        }
        self.calls: list[tuple[str, dict[str, JsonValue]]] = []
        self._order_seq = 0

    def handle(self, request: httpx.Request) -> httpx.Response:
        params = json.loads(request.content)["params"]
        tool = str(params["name"])
        arguments = dict(params["arguments"])
        self.calls.append((tool, arguments))
        if tool == "get_accounts":
            return httpx.Response(200, json=_data(list(self.account_rows)))
        if tool == "get_portfolio":
            account_id = str(arguments["account_id"])
            return httpx.Response(200, json=_data(self.portfolios[account_id]))
        if tool == "get_equity_positions":
            account_id = str(arguments["account_id"])
            return httpx.Response(200, json=_data(list(self.positions[account_id])))
        if tool == "get_equity_orders":
            account_id = str(arguments["account_id"])
            return httpx.Response(200, json=_data(list(self.orders[account_id])))
        if tool == "place_equity_order":
            account_id = str(arguments.get("account_id") or "")
            assert account_id, "place_equity_order must specify account_id"
            self._order_seq += 1
            order_id = f"rh-ord-{account_id}-{self._order_seq}"
            row: dict[str, JsonValue] = {
                "id": order_id,
                "symbol": arguments["symbol"],
                "side": arguments["side"],
                "quantity": str(arguments["quantity"]),
                "type": arguments["order_type"],
                "price": arguments.get("limit_price"),
                "state": "queued",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self.orders[account_id].append(row)
            return httpx.Response(200, json=_data({"id": order_id, "state": "queued"}))
        raise AssertionError(f"unexpected MCP tool {tool}")

    def calls_for(self, tool: str) -> list[dict[str, JsonValue]]:
        return [arguments for name, arguments in self.calls if name == tool]


def _install_server(monkeypatch: pytest.MonkeyPatch, server: _TwoAccountMcpServer) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(market_data_exchange, "require_trading_authorization", lambda *_: None)
    transport = httpx.MockTransport(server.handle)
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))


def _startup_engine(book: dict[str, Decimal] | None = None) -> TradingEngine:
    tracker = PortfolioTracker(Decimal("5000"))
    for instrument_id, quantity in (book or {}).items():
        tracker.seed_position(instrument_id, quantity, Decimal("100"), Decimal("100"))
    comparisons = AccountComparisonTracker()

    def record_sample(
        state: InstrumentAccountState,
        now: datetime | None = None,
        *,
        force_confirm: bool = False,
    ) -> object:
        at = datetime.now(timezone.utc) if now is None else now
        return comparisons.record_sample(state, at, force_confirm=force_confirm)

    return cast(
        TradingEngine,
        SimpleNamespace(
            _tracker=tracker,
            _record_trade=lambda _trade: None,
            _trades=[],
            adopted_order_ids=frozenset(),
            recovered_working=SimpleNamespace(instruments=frozenset()),
            had_prior_record=bool(book),
            customer_orders=(),
            known_customer_orders=None,
            is_settled_unclaimed=lambda _i, _q, _s: False,
            record_account_comparison_sample=record_sample,
            account_comparison=comparisons.comparison,
        ),
    )


def _venue() -> RobinhoodVenue:
    return RobinhoodVenue(
        token_for_user=lambda _user: "fake-token",
        authorization_store=TradingAuthorizationStore(lambda _user: None),
    )


def test_start_with_two_accounts_binds_declared_account_even_when_other_is_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _TwoAccountMcpServer(
        [
            {"account_number": OTHER_ACCOUNT, "account_type": "individual"},
            {"account_number": BOUND_ACCOUNT, "account_type": "ira"},
        ]
    )
    _install_server(monkeypatch, server)

    adapter = _venue().owner_account_execution(
        user_id="owner-1",
        instrument_ids=[INSTRUMENT],
        declared_account_id=BOUND_ACCOUNT,
    )
    assert isinstance(adapter, RobinhoodExchangeAdapter)
    assert adapter._account_id == BOUND_ACCOUNT

    engine = _startup_engine({INSTRUMENT: Decimal("2")})
    adapter.reconcile_at_startup(engine)
    assert engine._tracker.get_position_quantity(INSTRUMENT) == Decimal("2")
    assert engine.account_comparison(INSTRUMENT).status is AccountComparisonStatus.MATCHED

    positions = adapter.get_positions()
    assert positions[INSTRUMENT].quantity == Decimal("2")

    submission = adapter.submit_order(
        Order(
            "eng-ord-1",
            INSTRUMENT,
            SignalOrderType.LIMIT,
            "buy",
            Decimal("3"),
            limit_price=Decimal("189.50"),
        )
    )
    assert submission.success is True
    assert submission.exchange_order_id == f"rh-ord-{BOUND_ACCOUNT}-1"

    assert server.calls_for("place_equity_order") == [
        {
            "symbol": "AAPL",
            "side": "buy",
            "quantity": 3,
            "order_type": "limit",
            "limit_price": "189.50",
            "account_id": BOUND_ACCOUNT,
        }
    ]
    for tool in ("get_portfolio", "get_equity_positions", "get_equity_orders"):
        sent_accounts = {call["account_id"] for call in server.calls_for(tool)}
        assert sent_accounts == {BOUND_ACCOUNT}
    assert len(server.orders[OTHER_ACCOUNT]) == 1
    assert len(server.orders[BOUND_ACCOUNT]) == 1


def test_restart_preserves_and_rebinds_exact_account_across_reordered_broker_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _TwoAccountMcpServer(
        [
            {"account_number": OTHER_ACCOUNT, "account_type": "individual"},
            {"account_number": BOUND_ACCOUNT, "account_type": "ira"},
        ]
    )
    _install_server(monkeypatch, server)

    config = RivusConfig(
        mode="live",
        exchange="robinhood",
        instruments=[INSTRUMENT],
        user_id="owner-1",
        execution_venue="robinhood",
        execution_account_id=BOUND_ACCOUNT,
        broker_account_id=BOUND_ACCOUNT,
        selected_execution_venue="robinhood_equity",
        venue_declaration_policy=VENUE_DECLARATION_POLICY,
    )
    state_store = cast(
        StateStore,
        SimpleNamespace(
            record_inflight_order=None,
            load_inflight_orders=dict,
            name_inflight_order=lambda *_a: None,
        ),
    )
    live_io = SimpleNamespace(
        open_state_store=lambda _path: state_store,
        sleeper=lambda _s: None,
        monotonic=lambda: 0.0,
    )
    monkeypatch.setattr(
        "rivus.core.trading.realtime.runtime_components.require_live_io", lambda: live_io
    )
    runner = cast(LiveRunner, SimpleNamespace(venues=VenueRegistry((_venue(),))))

    first_boot = robinhood_components(config, runner, None, state_store)
    assert first_boot.execution_engine is not None
    first_adapter = cast(RobinhoodExchangeAdapter, first_boot.execution_engine.exchange_adapter)
    first_adapter.submit_order(
        Order(
            "eng-ord-1",
            INSTRUMENT,
            SignalOrderType.LIMIT,
            "buy",
            Decimal("1"),
            limit_price=Decimal("188.00"),
        )
    )

    # Simulate a restart after a third account appears and shifts list order.
    server.account_rows = [
        {"account_number": "RH-NEW-0", "account_type": "joint"},
        {"account_number": OTHER_ACCOUNT, "account_type": "individual"},
        {"account_number": BOUND_ACCOUNT, "account_type": "ira"},
    ]
    restarted = robinhood_components(config, runner, None, state_store)
    assert restarted.execution_engine is not None
    restarted_adapter = cast(RobinhoodExchangeAdapter, restarted.execution_engine.exchange_adapter)
    assert restarted_adapter._account_id == BOUND_ACCOUNT

    restarted_adapter.submit_order(
        Order(
            "eng-ord-2",
            INSTRUMENT,
            SignalOrderType.LIMIT,
            "sell",
            Decimal("1"),
            limit_price=Decimal("191.00"),
        )
    )
    placed_accounts = [call["account_id"] for call in server.calls_for("place_equity_order")]
    assert placed_accounts == [BOUND_ACCOUNT, BOUND_ACCOUNT]


def test_missing_or_duplicated_bound_account_fails_closed_without_picking_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _TwoAccountMcpServer(
        [
            {"account_number": OTHER_ACCOUNT, "account_type": "individual"},
            {"account_number": "RH-ANOTHER-1", "account_type": "ira"},
        ]
    )
    _install_server(monkeypatch, server)

    with pytest.raises(RuntimeError, match=BOUND_ACCOUNT):
        _venue().owner_account_execution(
            user_id="owner-1",
            instrument_ids=[INSTRUMENT],
            declared_account_id=BOUND_ACCOUNT,
        )

    server.account_rows = [
        {"account_number": BOUND_ACCOUNT, "account_type": "individual"},
        {"account_number": BOUND_ACCOUNT, "account_type": "ira"},
    ]
    with pytest.raises(RuntimeError, match="ambiguous"):
        _venue().owner_account_execution(
            user_id="owner-1",
            instrument_ids=[INSTRUMENT],
            declared_account_id=BOUND_ACCOUNT,
        )

    server.account_rows = [
        {"account_number": OTHER_ACCOUNT, "account_type": "individual"},
        {"account_number": BOUND_ACCOUNT, "account_type": "ira"},
    ]
    with pytest.raises(RuntimeError, match="exactly one connected account"):
        _venue().owner_account_execution(
            user_id="owner-1",
            instrument_ids=[INSTRUMENT],
            declared_account_id=None,
        )

    with pytest.raises(ValueError, match="account_id"):
        _venue().owner_account_execution(
            user_id="owner-1",
            instrument_ids=[INSTRUMENT],
            declared_account_id="   ",
        )
    assert server.calls_for("place_equity_order") == []


def test_misrouted_portfolio_response_for_other_account_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _TwoAccountMcpServer(
        [
            {"account_number": OTHER_ACCOUNT, "account_type": "individual"},
            {"account_number": BOUND_ACCOUNT, "account_type": "ira"},
        ]
    )
    server.portfolios[BOUND_ACCOUNT] = {
        "account_number": OTHER_ACCOUNT,
        "equity": "50000",
        "cash": "25000",
        "buying_power": "25000",
    }
    _install_server(monkeypatch, server)

    adapter = _venue().owner_account_execution(
        user_id="owner-1",
        instrument_ids=[INSTRUMENT],
        declared_account_id=BOUND_ACCOUNT,
    )
    assert isinstance(adapter, RobinhoodExchangeAdapter)

    with pytest.raises(BrokerDataError, match=BOUND_ACCOUNT):
        adapter.reconcile_at_startup(_startup_engine())
    with pytest.raises(BrokerDataError, match=BOUND_ACCOUNT):
        adapter.get_positions()

    submission = adapter.submit_order(
        Order(
            "eng-ord-1",
            INSTRUMENT,
            SignalOrderType.LIMIT,
            "buy",
            Decimal("1"),
            limit_price=Decimal("189.00"),
        )
    )
    assert submission.success is False
    assert submission.decline_reason is OrderDeclineReason.HOLDINGS_UNRECONCILED
    assert server.calls_for("place_equity_order") == []


def test_venue_provider_exposes_both_accounts_and_config_rejects_blank_account_id() -> None:
    provider = VenueProvider(
        ROBINHOOD_VENUE_ID,
        CredentialOwner.USER,
        lambda _user: (OTHER_ACCOUNT, BOUND_ACCOUNT),
    )
    assert provider.eligible("owner-1", frozenset({VenueAssetClass.EQUITY})) == (
        EligibleVenue(ROBINHOOD_VENUE_ID, OTHER_ACCOUNT),
        EligibleVenue(ROBINHOOD_VENUE_ID, BOUND_ACCOUNT),
    )

    bad_config = RivusConfig(
        mode="live",
        exchange="robinhood",
        instruments=[INSTRUMENT],
        user_id="owner-1",
        execution_venue="robinhood",
        execution_account_id="   ",
        broker_account_id="   ",
        selected_execution_venue="robinhood_equity",
        venue_declaration_policy=VENUE_DECLARATION_POLICY,
    )
    with pytest.raises(ConfigValidationError, match="execution_account_id"):
        bad_config.validate()

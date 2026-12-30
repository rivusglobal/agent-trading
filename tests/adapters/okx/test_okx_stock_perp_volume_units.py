"""Offline unit tests for OKX stock-perp volume units, runtime ctVal*ctMult resolution,
and live exchange instrument-info handling."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, cast
from urllib.parse import parse_qsl, urlsplit

import pytest
import requests

from rivus.adapters.okx.client import OKXClient
from rivus.adapters.okx.market_data.exchange import (
    OKX_BASE_URL,
    OKXApiError,
    OKXExchangeAdapter,
)
from rivus.adapters.okx.normalizer import OkxFrame, OKXNormalizer
from rivus.adapters.okx.types import OkxConnection
from rivus.adapters.okx.volume_units import (
    OKX_CONTRACT_SIZE_BY_SYMBOL,
    OkxVolumeUnitError,
    okx_swap_contract_size_from_instrument,
    okx_trade_base_size,
)
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.trading.exchange import Order


def _json_response(body: Mapping[str, object], status: int = 200) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body).encode("utf-8")
    return response


@pytest.mark.parametrize(
    ("symbol", "contracts", "expected_base"),
    [
        ("INTC", Decimal("12.5"), Decimal("12.5")),
        ("AAPL", Decimal("3.25"), Decimal("3.25")),
        ("TSLA", Decimal("0.5"), Decimal("0.5")),
        ("SPY", Decimal("2"), Decimal("2")),
        ("QQQ", Decimal("0.1"), Decimal("0.1")),
        ("AMD", Decimal("7.75"), Decimal("7.75")),
    ],
)
def test_stock_perp_okx_trade_base_size_uses_measured_static_ctval(
    symbol: str, contracts: Decimal, expected_base: Decimal
) -> None:
    assert OKX_CONTRACT_SIZE_BY_SYMBOL[symbol] == 1.0
    assert okx_trade_base_size(f"okx_perp:{symbol}-USDT-SWAP", contracts) == expected_base


def test_okx_normalizer_normalizes_intc_trade_and_book_frames_offline() -> None:
    normalizer = OKXNormalizer()
    normalizer.update_prefix_map({"INTC-USDT-SWAP": "okx_perp"})

    trade_frame: OkxFrame = {
        "arg": {"channel": "trades", "instId": "INTC-USDT-SWAP"},
        "data": [
            {
                "ts": "1798603200000",
                "px": "24.85",
                "sz": "14.5",
                "side": "buy",
                "tradeId": "9001",
            }
        ],
    }
    trade_events = normalizer.normalize_batch(trade_frame)
    assert len(trade_events) == 1
    assert trade_events[0].instrument_id == "okx_perp:INTC-USDT-SWAP"
    assert trade_events[0].payload["price"] == 24.85
    assert trade_events[0].payload["size"] == 14.5

    book_frame: OkxFrame = {
        "arg": {"channel": "books5", "instId": "INTC-USDT-SWAP"},
        "data": [
            {
                "ts": "1798603201000",
                "seqId": 42,
                "bids": [["24.84", "3.2"], ["24.83", "10.0"]],
                "asks": [["24.86", "4.5"], ["24.87", "8.1"]],
            }
        ],
    }
    book_events = normalizer.normalize_batch(book_frame)
    assert len(book_events) == 1
    assert book_events[0].instrument_id == "okx_perp:INTC-USDT-SWAP"
    assert book_events[0].payload["bids"] == [[24.84, 3.2], [24.83, 10.0]]
    assert book_events[0].payload["asks"] == [[24.86, 4.5], [24.87, 8.1]]


@pytest.mark.parametrize(
    ("contract_size", "raw_sz", "expected_base"),
    [
        (Decimal("0.01"), Decimal("25"), 0.25),
        (Decimal("0.2"), Decimal("15"), 3.0),
        (Decimal("10"), Decimal("2.5"), 25.0),
    ],
)
def test_okx_normalizer_applies_runtime_fractional_and_multi_unit_contract_sizes(
    contract_size: Decimal, raw_sz: Decimal, expected_base: float
) -> None:
    normalizer = OKXNormalizer()
    normalizer.update_prefix_map({"FUTUREEQ-USDT-SWAP": "okx_perp"})
    normalizer.update_contract_sizes({"FUTUREEQ-USDT-SWAP": contract_size})

    trade_events = normalizer.normalize_batch(
        {
            "arg": {"channel": "trades", "instId": "FUTUREEQ-USDT-SWAP"},
            "data": [
                {
                    "ts": "1798603200000",
                    "px": "120.5",
                    "sz": str(raw_sz),
                    "side": "sell",
                    "tradeId": "101",
                }
            ],
        }
    )
    assert len(trade_events) == 1
    assert trade_events[0].payload["size"] == pytest.approx(expected_base)

    book_events = normalizer.normalize_batch(
        {
            "arg": {"channel": "books5", "instId": "FUTUREEQ-USDT-SWAP"},
            "data": [
                {
                    "ts": "1798603201000",
                    "seqId": 7,
                    "bids": [["120.4", str(raw_sz)]],
                    "asks": [["120.6", str(raw_sz)]],
                }
            ],
        }
    )
    assert len(book_events) == 1
    assert book_events[0].payload["bids"][0][1] == pytest.approx(expected_base)
    assert book_events[0].payload["asks"][0][1] == pytest.approx(expected_base)


def test_unknown_symbol_and_non_usdt_remain_fail_closed() -> None:
    with pytest.raises(OkxVolumeUnitError, match="UNKNOWNCO-USDT-SWAP"):
        okx_trade_base_size("okx_perp:UNKNOWNCO-USDT-SWAP", Decimal("5"))

    with pytest.raises(OkxVolumeUnitError, match="BTC-USD-SWAP"):
        okx_trade_base_size("okx_perp:BTC-USD-SWAP", Decimal("5"), contract_size=Decimal("100"))

    for bad_size in (Decimal("0"), Decimal("-1"), Decimal("NaN"), Decimal("Infinity")):
        with pytest.raises(OkxVolumeUnitError):
            okx_trade_base_size("okx_perp:INTC-USDT-SWAP", Decimal("5"), contract_size=bad_size)

    normalizer = OKXNormalizer()
    normalizer.update_prefix_map({"UNKNOWNCO-USDT-SWAP": "okx_perp"})
    with pytest.raises(OkxVolumeUnitError):
        normalizer.normalize_batch(
            {
                "arg": {"channel": "trades", "instId": "UNKNOWNCO-USDT-SWAP"},
                "data": [
                    {
                        "ts": "1798603200000",
                        "px": "10",
                        "sz": "2",
                        "side": "buy",
                        "tradeId": "1",
                    }
                ],
            }
        )


def test_okx_swap_contract_size_from_instrument_multiplies_ctval_and_ctmult_and_fails_closed() -> (
    None
):
    assert okx_swap_contract_size_from_instrument(
        {
            "instId": "NEWSTOCK-USDT-SWAP",
            "ctType": "linear",
            "settleCcy": "USDT",
            "ctVal": "0.25",
            "ctMult": "2",
        }
    ) == Decimal("0.50")

    bad_rows: list[dict[str, object]] = [
        {
            "instId": "BTC-USD-SWAP",
            "ctType": "inverse",
            "settleCcy": "BTC",
            "ctVal": "100",
            "ctMult": "1",
        },
        {
            "instId": "BTC-USDC-SWAP",
            "ctType": "linear",
            "settleCcy": "USDC",
            "ctVal": "0.01",
            "ctMult": "1",
        },
        {
            "instId": "BAD-USDT-SWAP",
            "ctType": "linear",
            "settleCcy": "USDT",
            "ctVal": "0",
            "ctMult": "1",
        },
        {
            "instId": "BAD-USDT-SWAP",
            "ctType": "linear",
            "settleCcy": "USDT",
            "ctVal": "1",
            "ctMult": "0",
        },
        {"instId": "BAD-USDT-SWAP", "ctType": "linear", "settleCcy": "USDT", "ctVal": "1"},
        {
            "instId": "BAD-USDT-SWAP",
            "ctType": "linear",
            "settleCcy": "USDT",
            "ctVal": "abc",
            "ctMult": "1",
        },
        {
            "instId": "BAD-USDT-SWAP",
            "ctType": "linear",
            "settleCcy": "USDT",
            "ctVal": "1_000",
            "ctMult": "1",
        },
        {
            "instId": "BAD-USDT-SWAP",
            "ctType": "linear",
            "settleCcy": "USDT",
            "ctVal": "1e-999999999",
            "ctMult": "1e-999999999",
        },
        {
            "instId": "BAD-USDT-SWAP",
            "ctType": "linear",
            "settleCcy": "USDT",
            "ctVal": "1e999999999",
            "ctMult": "1e999999999",
        },
    ]
    for row in bad_rows:
        with pytest.raises(OkxVolumeUnitError):
            okx_swap_contract_size_from_instrument(row)

    for bad_runtime_size in (True, 1.5, "1"):
        with pytest.raises(OkxVolumeUnitError):
            okx_trade_base_size(
                "okx_perp:INTC-USDT-SWAP",
                Decimal("5"),
                contract_size=cast(Any, bad_runtime_size),
            )
        normalizer = OKXNormalizer()
        with pytest.raises(OkxVolumeUnitError):
            normalizer.update_contract_sizes({"INTC-USDT-SWAP": cast(Any, bad_runtime_size)})


def test_okx_client_resolves_unmapped_swap_contract_size_and_skips_rest_for_static_symbols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, str]]] = []

    def fake_rest_get(url: str, *, params: dict[str, str], timeout: float) -> requests.Response:
        calls.append((url, dict(params)))
        if url.endswith("/api/v5/public/instruments"):
            inst_id = params["instId"]
            if inst_id == "FUTUREEQ-USDT-SWAP":
                return _json_response(
                    {
                        "code": "0",
                        "msg": "",
                        "data": [
                            {
                                "instId": "FUTUREEQ-USDT-SWAP",
                                "instType": "SWAP",
                                "ctType": "linear",
                                "settleCcy": "USDT",
                                "ctVal": "0.25",
                                "ctMult": "2",
                            }
                        ],
                    }
                )
            return _json_response({"code": "0", "msg": "", "data": []})
        if url.endswith("/api/v5/market/history-trades"):
            if params.get("type") == "2":
                return _json_response(
                    {
                        "code": "0",
                        "msg": "",
                        "data": [
                            {
                                "tradeId": "5001",
                                "side": "buy",
                                "sz": "10",
                                "px": "55.5",
                                "ts": "1798603200000",
                            }
                        ],
                    }
                )
            return _json_response({"code": "0", "msg": "", "data": []})
        raise AssertionError(f"unexpected URL {url}")

    client = OKXClient()
    monkeypatch.setattr(client, "_rest_get", fake_rest_get)
    monkeypatch.setattr(client, "_open_connection", lambda: None)

    client.connect(["okx_perp:INTC-USDT-SWAP"])
    assert calls == []

    client.add_subscriptions(["okx_perp:FUTUREEQ-USDT-SWAP"])
    assert len(calls) == 1
    assert calls[0][1] == {"instType": "SWAP", "instId": "FUTUREEQ-USDT-SWAP"}

    ws_events = client._normalizer.normalize_batch(
        {
            "arg": {"channel": "trades", "instId": "FUTUREEQ-USDT-SWAP"},
            "data": [
                {
                    "ts": "1798603200000",
                    "px": "55.5",
                    "sz": "10",
                    "side": "buy",
                    "tradeId": "5001",
                }
            ],
        }
    )
    assert len(ws_events) == 1
    assert ws_events[0].payload["size"] == pytest.approx(5.0)

    # Cached runtime size is reused without a second /public/instruments call.
    trades = client.get_historical_trades(
        "okx_perp:FUTUREEQ-USDT-SWAP",
        datetime(2026, 12, 30, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 30, 6, 0, tzinfo=timezone.utc),
    )
    assert len(trades) == 1
    assert trades[0].size == Decimal("5.00")
    instrument_calls = [c for c in calls if c[0].endswith("/api/v5/public/instruments")]
    assert len(instrument_calls) == 1

    # Genuinely unknown symbol fails closed without mutating subscriptions.
    before_ids = list(client._inst_ids)
    with pytest.raises(OkxVolumeUnitError, match="NOPE-USDT-SWAP"):
        client.add_subscriptions(["okx_perp:NOPE-USDT-SWAP"])
    assert client._inst_ids == before_ids


class _StubExchangeSession(requests.Session):
    def __init__(self, instrument_row: Mapping[str, object]) -> None:
        super().__init__()
        self._instrument_row = instrument_row

    def get(self, url, **kwargs):
        parts = urlsplit(url)
        assert parts.path == "/api/v5/public/instruments"
        _ = dict(parse_qsl(parts.query))
        return _json_response({"code": "0", "msg": "", "data": [self._instrument_row]})


def test_exchange_adapter_applies_ctmult_and_fractional_stock_perp_lot_tick_precision() -> None:
    session = _StubExchangeSession(
        {
            "instId": "INTC-USDT-SWAP",
            "ctType": "linear",
            "ctVal": "0.5",
            "ctMult": "2",
            "lotSz": "0.1",
            "minSz": "0.1",
            "tickSz": "0.01",
        }
    )
    adapter = OKXExchangeAdapter(
        api_key="k",
        api_secret="s",
        passphrase="p",
        connection=OkxConnection(OKX_BASE_URL, 1000),
        http_client=session,
    )

    info = adapter._get_instrument_info("INTC-USDT-SWAP", "SWAP")
    assert info["ctVal"] == Decimal("1.0")

    order = Order(
        order_id="ord-intc-1",
        instrument_id="okx_perp:INTC-USDT-SWAP",
        side="buy",
        order_type=SignalOrderType.LIMIT,
        quantity=Decimal("0.39"),
        limit_price=Decimal("24.857"),
    )
    payload = adapter._build_order_payload(order, "INTC-USDT-SWAP")
    assert payload["sz"] == "0.3"
    assert payload["px"] == "24.85"

    bad_mult_adapter = OKXExchangeAdapter(
        api_key="k",
        api_secret="s",
        passphrase="p",
        connection=OkxConnection(OKX_BASE_URL, 1000),
        http_client=_StubExchangeSession(
            {
                "instId": "BAD-USDT-SWAP",
                "ctType": "linear",
                "ctVal": "1",
                "ctMult": "0",
                "lotSz": "0.1",
                "minSz": "0.1",
                "tickSz": "0.01",
            }
        ),
    )
    with pytest.raises(OKXApiError, match="ctMult"):
        bad_mult_adapter._get_instrument_info("BAD-USDT-SWAP", "SWAP")


@pytest.mark.parametrize(
    "bad_row",
    [
        {
            "instId": "BAD-USDT-SWAP",
            "ctType": "linear",
            "ctVal": "1",
            "lotSz": "0.1",
            "minSz": "0.1",
            "tickSz": "0.01",
        },
        {
            "instId": "BAD-USDT-SWAP",
            "ctType": "linear",
            "ctVal": "1",
            "ctMult": None,
            "lotSz": "0.1",
            "minSz": "0.1",
            "tickSz": "0.01",
        },
        {
            "instId": "BAD-USDT-SWAP",
            "ctType": "linear",
            "ctVal": True,
            "ctMult": "1",
            "lotSz": "0.1",
            "minSz": "0.1",
            "tickSz": "0.01",
        },
        {
            "instId": "BAD-USDT-SWAP",
            "ctType": "linear",
            "ctVal": "1",
            "ctMult": True,
            "lotSz": "0.1",
            "minSz": "0.1",
            "tickSz": "0.01",
        },
        {
            "instId": "BAD-USDT-SWAP",
            "ctType": "linear",
            "ctVal": "1",
            "ctMult": 1.5,
            "lotSz": "0.1",
            "minSz": "0.1",
            "tickSz": "0.01",
        },
        {
            "instId": "BAD-USDT-SWAP",
            "ctType": "linear",
            "ctVal": "1_000",
            "ctMult": "1",
            "lotSz": "0.1",
            "minSz": "0.1",
            "tickSz": "0.01",
        },
        {
            "instId": "BAD-USDT-SWAP",
            "ctType": "linear",
            "ctVal": "1e-999999999",
            "ctMult": "1e-999999999",
            "lotSz": "0.1",
            "minSz": "0.1",
            "tickSz": "0.01",
        },
        {
            "instId": "BAD-USDT-SWAP",
            "ctType": "linear",
            "ctVal": "1e999999999",
            "ctMult": "1e999999999",
            "lotSz": "0.1",
            "minSz": "0.1",
            "tickSz": "0.01",
        },
    ],
)
def test_exchange_adapter_rejects_malformed_ctval_ctmult_without_caching(
    bad_row: Mapping[str, object],
) -> None:
    adapter = OKXExchangeAdapter(
        api_key="k",
        api_secret="s",
        passphrase="p",
        connection=OkxConnection(OKX_BASE_URL, 1000),
        http_client=_StubExchangeSession(bad_row),
    )

    with pytest.raises(OKXApiError):
        adapter._get_instrument_info("BAD-USDT-SWAP", "SWAP")

    assert "BAD-USDT-SWAP" not in adapter._instrument_info_cache


def test_exchange_adapter_to_contracts_rejects_non_finite_bool_and_never_rounds_up() -> None:
    session = _StubExchangeSession(
        {
            "instId": "INTC-USDT-SWAP",
            "ctType": "linear",
            "ctVal": "1",
            "ctMult": "1",
            "lotSz": "0.1",
            "minSz": "0.1",
            "tickSz": "0.01",
        }
    )
    adapter = OKXExchangeAdapter(
        api_key="k",
        api_secret="s",
        passphrase="p",
        connection=OkxConnection(OKX_BASE_URL, 1000),
        http_client=session,
    )

    for bad_qty in (
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("NaN"),
        Decimal("-1"),
    ):
        with pytest.raises(ValueError):
            adapter._to_contracts(bad_qty, Decimal("1"), Decimal("0.1"))

    for bad_type_qty in (cast(Any, True), cast(Any, 1.5)):
        with pytest.raises(TypeError):
            adapter._to_contracts(bad_type_qty, Decimal("1"), Decimal("0.1"))

    with pytest.raises(ValueError):
        adapter._build_order_payload(
            Order(
                order_id="ord-inf",
                instrument_id="okx_perp:INTC-USDT-SWAP",
                side="buy",
                order_type=SignalOrderType.MARKET,
                quantity=Decimal("Infinity"),
            ),
            "INTC-USDT-SWAP",
        )

    assert adapter._to_contracts(
        Decimal("0.99999999999999999999999999999"), Decimal("1"), Decimal("1")
    ) == Decimal("0")
    assert adapter._to_contracts(
        Decimal("2"), Decimal("3"), Decimal("0.6666666666666666666666666667")
    ) == Decimal("0")
    exact_below = Decimal("0.6666666666666666666666666666")
    assert adapter._to_contracts(Decimal("2"), Decimal("3"), exact_below) == exact_below


@pytest.mark.parametrize("malformed_body", [b"[]", b'{"code": "0", "msg": "", "data": null}'])
def test_okx_client_rejects_malformed_public_instruments_json_shape(
    monkeypatch: pytest.MonkeyPatch, malformed_body: bytes
) -> None:
    def fake_rest_get(url: str, *, params: dict[str, str], timeout: float) -> requests.Response:
        response = requests.Response()
        response.status_code = 200
        response._content = malformed_body
        return response

    client = OKXClient()
    monkeypatch.setattr(client, "_rest_get", fake_rest_get)
    monkeypatch.setattr(client, "_open_connection", lambda: None)

    with pytest.raises(OkxVolumeUnitError):
        client.connect(["okx_perp:FUTUREEQ-USDT-SWAP"])

"""A run holds one currency: the engine keeps one cash number and converts nothing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import pytest

from rivus.core.trading.execution.market_rule_policy_resolution import (
    apply_market_rule_policy_resolution,
    resolve_market_rule_policy,
)
from rivus.core.trading.execution.settlement_currency import (
    UnknownSettlementCurrencyError,
    mixed_currency_reason,
    require_one_currency,
    settlement_currency,
)
from rivus.core.trading.realtime.runtime_components import realtime_market_rule_policy


@dataclass(frozen=True)
class _RealtimeConfigStub:
    mode: str
    instruments: tuple[str, ...]
    market_rule_policy: str = "none"


@pytest.mark.parametrize(
    ("instrument_id", "expected"),
    [
        ("ashare_equity:600519.SH", "CNY"),
        ("ASHARE_EQUITY:600519", "CNY"),
        ("600519.SH", "CNY"),
        ("000001.SZ", "CNY"),
        ("430047.BJ", "CNY"),
        ("0700.HK", "HKD"),
        ("hk_equity:0700.HK", "HKD"),
        ("HK_EQUITY:0700", "HKD"),
        ("us_equity:AAPL", "USD"),
        ("US_EQUITY:AAPL", "USD"),
        ("AAPL", "USD"),
        ("BRK-B", "USD"),
        ("us_equity:BRK-B", "USD"),
        ("yfinance_equity:SPY", "USD"),
        ("yfinance_equity:AAPL", "USD"),
        ("twelve_data_equity:AAPL", "USD"),
        ("twelve_data_equity:BRK-B", "USD"),
        ("databento_equity:AAPL", "USD"),
        ("yfinance_equity:0700.HK", "HKD"),
        ("twelve_data_equity:7203.T", "JPY"),
        ("yfinance_equity:600519.SH", "CNY"),
        ("okx_perp:BTC-USDT-SWAP", "USD"),
        ("binance:BTCUSDT", "USD"),
        ("binance_spot:BTCUSDT", "USD"),
        ("binance:ETHUSDC", "USD"),
        ("bybit:BTCUSDT", "USD"),
        ("coinbase:BTC-USD", "USD"),
        ("coinbase_spot:BTC-USD", "USD"),
        ("gate_perp:BTC_USDT", "USD"),
        ("hyperliquid_perp:BTC", "USD"),
        ("hyperliquid_perp:io:OAI", "USD"),
        ("lighter_perp:OPENAI", "USD"),
        ("polymarket_nba:game-1", "USD"),
        ("binance:ETHBTC", "BTC"),
        ("BINANCE:ETHBTC", "BTC"),
        ("binance_spot:BTCEUR", "EUR"),
        ("bybit:ETHBTC", "BTC"),
        ("okx_spot:ETH-BTC", "BTC"),
        ("OKX_SPOT:ETH-BTC", "BTC"),
        ("coinbase_spot:ETH-BTC", "BTC"),
        ("coinbase_spot:BTC-EUR", "EUR"),
        ("gate_perp:ETH_BTC", "BTC"),
    ],
)
def test_settlement_currency_classifies_equities_and_crypto_quotes(
    instrument_id: str, expected: str
) -> None:
    assert settlement_currency(instrument_id) == expected


@pytest.mark.parametrize(
    "instrument_id",
    [
        "binance_spot:ETH",
        "binance_spot:BTCXYZ",
        "bybit:ETH",
        "okx_spot:BTC",
        "coinbase_spot:BTC",
        "gate_perp:BTC",
        "eu_equity:SAP",
        "unknown_venue:FOO",
        "",
    ],
)
def test_settlement_currency_fails_closed_on_unknown_or_ambiguous_instruments(
    instrument_id: str,
) -> None:
    with pytest.raises(UnknownSettlementCurrencyError):
        settlement_currency(instrument_id)
    reason = mixed_currency_reason([instrument_id, "us_equity:AAPL"])
    assert reason is not None
    assert "settlement currency" in reason


@pytest.mark.parametrize(
    "universe",
    [
        ["ashare_equity:600519.SH", "us_equity:AAPL"],
        ["ASHARE_EQUITY:600519", "us_equity:AAPL"],
        ["600519.SH", "AAPL"],
        ["us_equity:AAPL", "0700.HK"],
        ["us_equity:AAPL", "hk_equity:0700.HK"],
        ["binance:BTCUSDT", "binance:ETHBTC"],
        ["BINANCE:ETHBTC", "binance:BTCUSDT"],
        ["binance_spot:BTCUSDT", "binance_spot:BTCEUR"],
        ["bybit:BTCUSDT", "bybit:ETHBTC"],
        ["okx_spot:BTC-USDT", "okx_spot:ETH-BTC"],
        ["OKX_SPOT:ETH-BTC", "okx_spot:BTC-USDT"],
        ["coinbase_spot:BTC-USD", "coinbase_spot:ETH-BTC"],
        ["coinbase_spot:BTC-USD", "coinbase_spot:BTC-EUR"],
        ["gate_perp:BTC_USDT", "gate_perp:ETH_BTC"],
    ],
)
@pytest.mark.parametrize("declared", [None, "none", "a_share"])
def test_two_currencies_are_refused_whatever_policy_is_declared(
    universe: list[str], declared: str | None
) -> None:
    with pytest.raises(ValueError, match="different currencies") as exc:
        resolve_market_rule_policy(declared, universe)
    assert universe[0] in str(exc.value)
    assert universe[1] in str(exc.value)


def test_apply_market_rule_policy_resolution_refuses_mixed_currencies() -> None:
    config: dict[str, object] = {
        "instruments": ["ashare_equity:600519.SH", "us_equity:AAPL"],
        "market_rule_policy": "none",
    }
    with pytest.raises(ValueError, match="different currencies"):
        apply_market_rule_policy_resolution(config)


def test_dollars_and_dollar_stablecoins_are_one_currency() -> None:
    universe = [
        "us_equity:AAPL",
        "yfinance_equity:SPY",
        "twelve_data_equity:MSFT",
        "okx_perp:BTC-USDT-SWAP",
        "binance:ETHUSDC",
        "coinbase_spot:BTC-USD",
        "gate_perp:BTC_USDT",
        "hyperliquid_perp:BTC",
        "lighter_perp:OPENAI",
        "BRK-B",
    ]

    assert mixed_currency_reason(universe) is None
    require_one_currency(universe)
    assert resolve_market_rule_policy(None, universe).policy == "none"


@pytest.mark.parametrize("mode", ["paper", "live"])
def test_realtime_market_rule_policy_refuses_mixed_currencies_for_paper_and_live(
    mode: str,
) -> None:
    cfg = _RealtimeConfigStub(
        mode=mode,
        instruments=("ashare_equity:600519.SH", "us_equity:AAPL"),
    )
    with pytest.raises(ValueError, match="different currencies"):
        realtime_market_rule_policy(cast(Any, cfg))

"""The public examples that turn another agent's answers into a decision log."""

from __future__ import annotations

import json
import runpy
import threading
from collections.abc import Iterator
from datetime import datetime, timezone
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from rivus.adapters.yfinance.adapter import YFinanceEquityBarFetchSource
from rivus.core.market_data.clients.models.bar import Bar as ClientBar
from rivus.core.market_data.trading_calendar import (
    MarketCalendar,
    expected_session_dates,
    is_trading_session,
)
from rivus.core.strategies.validation.ast_validator import validate_strategy_ast
from rivus_sdk.local import AppendOnlyDecisionLog, hash_prompt

_ROOT = Path(__file__).resolve().parents[2]
_EXAMPLES = _ROOT / "examples"


class _FakeModel(HTTPServer):
    reply = "0.5"

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.requests: list[tuple[str, str, str]] = []


class _Handler(BaseHTTPRequestHandler):
    server: _FakeModel

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(
            (self.path, self.headers["Authorization"], body["messages"][0]["content"])
        )
        self.send_response(200)
        self.end_headers()
        answer = {"choices": [{"message": {"content": self.server.reply}}]}
        self.wfile.write(json.dumps(answer).encode())

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[_FakeModel]:
    server = _FakeModel()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setenv("LLM_API_KEY", "fake")
    yield server
    server.shutdown()
    server.server_close()


def test_model_answers_are_recorded_with_the_prompt_that_was_sent(model: _FakeModel) -> None:
    example = runpy.run_path(str(_EXAMPLES / "08_ask_a_model.py"))
    example["main"]()
    example["main"]()

    past = AppendOnlyDecisionLog(Path("model_past.jsonl")).read().entries
    live = AppendOnlyDecisionLog(Path("model_live.jsonl")).read().entries
    assert (len(past), len(live)) == (7, 2)
    assert {entry.target_weight for entry in (*past, *live)} == {Decimal("0.5")}
    assert {entry.prompt_hash for entry in (*past, *live)} == {hash_prompt(example["PROMPT"])}
    path, authorization, message = model.requests[0]
    assert (path, authorization) == ("/v1/chat/completions", "Bearer fake")
    assert message.startswith(example["PROMPT"])


@pytest.mark.parametrize("reply", ["buy", "2", "NaN"])
def test_an_unusable_model_answer_records_nothing(model: _FakeModel, reply: str) -> None:
    model.reply = reply
    with pytest.raises(SystemExit, match=reply):
        runpy.run_path(str(_EXAMPLES / "08_ask_a_model.py"))["main"]()

    assert not list(Path().iterdir())


def test_a_holding_dropped_from_the_targets_is_recorded_as_sold(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    targets = [{"AAPL": 0.5, "MSFT": 0.25}, {"MSFT": 0.25}, {"MSFT": 0.25}]
    for day, weights in enumerate(targets, start=1):
        decision = {"as_of": f"2026-09-0{day}", "fund": "f", "spec": {}, "final_weights": weights}
        Path(f"2026-09-0{day}.json").write_text(json.dumps({"decision": decision}))

    runpy.run_path(str(_EXAMPLES / "05_from_ai_hedge_fund.py"))["main"](Path())

    entries = AppendOnlyDecisionLog(Path("ai_hedge_fund_decisions.jsonl")).read().entries
    apple = [entry.target_weight for entry in entries if entry.instrument_id == "us_equity:AAPL"]
    assert apple == [Decimal("0.5"), Decimal("0")]


def test_tradingagents_converter_maps_stocks_and_crypto_and_skips_hold(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    saved = tmp_path / "decisions.jsonl"
    rows = [
        {
            "kind": "decision",
            "instrument": "XNAS:AAPL",
            "rating": "Buy",
            "model": "gpt-test",
            "thesis": "bull",
            "decidedAt": "2026-09-04T21:00:00+00:00",
        },
        {
            "kind": "decision",
            "instrument": "CRYPTO:BTC-USDT",
            "rating": "Overweight",
            "model": "gpt-test",
            "thesis": "btc",
            "decidedAt": "2026-09-05T12:00:00+00:00",
        },
        {
            "kind": "decision",
            "instrument": "XNAS:MSFT",
            "rating": "Hold",
            "model": "gpt-test",
            "thesis": "hold",
            "decidedAt": "2026-09-05T13:00:00+00:00",
        },
        {
            "kind": "decision",
            "instrument": "XHKG:0700",
            "rating": "Buy",
            "model": "gpt-test",
            "thesis": "hk",
            "decidedAt": "2026-09-05T14:00:00+00:00",
        },
        {"kind": "outcome", "instrument": "XNAS:AAPL"},
    ]
    saved.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    runpy.run_path(str(_EXAMPLES / "06_from_tradingagents.py"))["main"](saved)

    entries = AppendOnlyDecisionLog(Path("tradingagents_decisions.jsonl")).read().entries
    assert [(e.instrument_id, e.target_weight) for e in entries] == [
        ("us_equity:AAPL", Decimal("1")),
        ("binance_spot:BTCUSDT", Decimal("0.5")),
    ]


def test_submitted_strategy_code_cannot_import_rivus_sdk_local() -> None:
    assert validate_strategy_ast("from rivus_sdk.local import compose_local\n") is not None


def test_rivus_sdk_local_exports_decision_action() -> None:
    import rivus_sdk.local as local_sdk
    from rivus_sdk.local import AgentDecision, DecisionAction

    assert "DecisionAction" in local_sdk.__all__
    decision = AgentDecision(
        "binance_spot:BTCUSDT",
        "my-model",
        hash_prompt("prompt"),
        "run-1",
        action=DecisionAction.BUY,
    )
    assert decision.action is DecisionAction.BUY


def test_us_equity_example_executes_on_xnys_sessions_and_computes_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions = expected_session_dates(
        datetime(2026, 1, 2, tzinfo=timezone.utc),
        datetime(2026, 4, 15, tzinfo=timezone.utc),
        MarketCalendar.XNYS,
    )
    # Ramp down, then break above the 20-day SMA, then break back below it.
    prices = [100.0 - 0.5 * i for i in range(25)]
    prices += [90.0 + 1.5 * i for i in range(20)]
    prices += [118.0 - 2.0 * i for i in range(len(sessions) - len(prices))]
    synthetic_bars = [
        ClientBar(
            instrument_id="yfinance_equity:SPY",
            timestamp=day,
            open=price,
            high=price + 1.0,
            low=price - 1.0,
            close=price,
            volume=1_000_000.0,
            split_factor=1.0,
        )
        for day, price in zip(sessions, prices, strict=True)
    ]

    def _fake_fetch(
        self: YFinanceEquityBarFetchSource,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> list[ClientBar]:
        del self, start, end
        assert instrument_id == "yfinance_equity:SPY"
        assert frequency == "1d"
        return synthetic_bars

    monkeypatch.setattr(YFinanceEquityBarFetchSource, "fetch_window", _fake_fetch)
    example = runpy.run_path(str(_EXAMPLES / "09_backtest_us_equity.py"))
    summary = example["main"](["--symbol", "spy"])

    assert summary.instrument == "us_equity:SPY"
    assert summary.calendar is MarketCalendar.XNYS
    assert len(summary.bars) == len(synthetic_bars)
    assert len(summary.trades) >= 2
    assert summary.fees > Decimal("0")
    assert all(is_trading_session("us_equity:SPY", ts) for ts, _, _, _ in summary.trades)
    expected_strat_return = float(summary.final_equity) / float(example["CAPITAL"]) - 1.0
    expected_bh_return = synthetic_bars[-1].close / synthetic_bars[0].open - 1.0
    assert summary.strategy_return == pytest.approx(expected_strat_return)
    assert summary.buy_and_hold_return == pytest.approx(expected_bh_return)


def test_us_equity_example_fails_loudly_when_bars_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _empty_fetch(
        self: YFinanceEquityBarFetchSource,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> list[ClientBar]:
        del self, instrument_id, start, end, frequency
        return []

    monkeypatch.setattr(YFinanceEquityBarFetchSource, "fetch_window", _empty_fetch)
    example = runpy.run_path(str(_EXAMPLES / "09_backtest_us_equity.py"))
    with pytest.raises(SystemExit, match="No daily bars returned"):
        example["main"](["--symbol", "SPY"])

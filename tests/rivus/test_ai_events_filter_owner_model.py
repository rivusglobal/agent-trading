"""The described-events filter sends, budget-checks and charges the owner port's model."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from anthropic.types import TextBlock, ThinkingBlock

import rivus.adapters.polymarket.discovery.ai_events_filter as filter_module
from rivus.adapters.polymarket.discovery.ai_events_filter import AiEventsFilter
from rivus.core.infra.token_usage import TokenUsage
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec

_START = datetime(2026, 1, 1, tzinfo=timezone.utc)
_EVENT = "polymarket:event:a"
_THINKING = ThinkingBlock(type="thinking", thinking="hm", signature="s")
_ANSWER = TextBlock(type="text", text=f'[{{"instrument_id": "{_EVENT}", "score": 0.9}}]')


class _Port:
    def __init__(self, content: list[object]) -> None:
        self.content = content
        self.sent: list[tuple[object, object]] = []
        self.checked: list[tuple[str, str]] = []
        self.charged: list[TokenUsage] = []

    def model_client(self, user_id: str | None) -> SimpleNamespace:
        return SimpleNamespace(
            client=SimpleNamespace(messages=self), model="m-owner", extra_body={"k": "v"}
        )

    def create(self, **request: object) -> object:
        self.sent.append((request["model"], request["extra_body"]))
        usage = SimpleNamespace(
            input_tokens=120,
            output_tokens=30,
            cache_read_input_tokens=None,
            cache_creation_input_tokens=7,
        )
        return SimpleNamespace(content=self.content, usage=usage)

    def admits(self, user_id: str, model: str, now: datetime) -> bool:
        self.checked.append((user_id, model))
        return True

    def charge(self, usage: TokenUsage) -> None:
        self.charged.append(usage)


def _score(port: _Port) -> list[str]:
    spec = PredictionContractSpec(
        instrument_id=_EVENT,
        venue="polymarket",
        condition_id="0xabc",
        yes_token_id="1",
        no_token_id="2",
        underlying="",
        strike_usd=None,
        expiry=datetime(2026, 6, 1, tzinfo=timezone.utc),
        contract_subtype="generic_event",
        question="Will it happen?",
        volume_usd=Decimal("10"),
    )
    events = AiEventsFilter.from_dict({"asset_class": "described_events", "criteria": "elections"})
    return events.score_contracts([spec], _START, port, user_id="u-1")


@pytest.fixture(autouse=True)
def _cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(filter_module, "_cache_dir", lambda: tmp_path)


def test_the_port_model_is_checked_sent_and_charged() -> None:
    port = _Port([_THINKING, _ANSWER])

    assert _score(port) == [_EVENT]

    assert port.checked == [("u-1", "m-owner")]
    assert port.sent == [("m-owner", {"k": "v"})]
    [usage] = port.charged
    assert (usage.user_id, usage.model) == ("u-1", "m-owner")
    assert (usage.input_tokens, usage.output_tokens, usage.cache_creation_tokens) == (120, 30, 7)


def test_a_paid_reply_without_text_is_still_charged() -> None:
    port = _Port([_THINKING])

    with pytest.raises(TypeError):
        _score(port)

    [usage] = port.charged
    assert (usage.input_tokens, usage.output_tokens) == (120, 30)

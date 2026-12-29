"""The check before the plan is sealed: real prompt, every model, nothing written."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest

from scoreboard.ask import http_post
from scoreboard.plan import Plan, PlanError
from scoreboard.preflight import PreflightServices, preflight
from scoreboard.tests.conftest import START, World, make_bars, make_plan
from scoreboard.tests.fake_endpoint import FakeEndpoint, made_up_reply


def run(world: World, plan: Plan | None = None) -> list[str]:
    plan = plan or world.plan
    return preflight(
        plan,
        "key",
        3,
        START + timedelta(days=2),
        PreflightServices(post=world._post, fetch_bars=make_bars),
    )


def test_it_asks_every_model_about_each_slot_prints_the_facts_and_writes_nothing(
    world: World,
) -> None:
    lines = run(world)
    assert len(world.calls) == 7 * 3 and not world.data.exists()
    row = next(line for line in lines if line.startswith("grok-4.7 as of"))
    assert (
        "read " in row
        and "out 3 tokens" in row
        and "finish stop" in row
        and "reason: Made up" in row
    )
    assert any("Projected, one call per slot: $" in line for line in lines)
    assert any(line.startswith("Defaults fit under $80") for line in lines)


def test_it_says_when_the_defaults_do_not_fit_and_when_an_answer_cannot_be_read(
    world: World,
) -> None:
    def pricey(model: str, prompt: str, call_number: int) -> tuple[int, bytes]:
        reply = json.loads(made_up_reply(model, prompt, "Probably up"))
        reply["usage"]["cost"] = 1.0
        reply["usage"]["completion_tokens"] = 15000
        reply["choices"][0]["finish_reason"] = "length"
        return 200, json.dumps(reply).encode()

    world.answer = pricey
    lines = run(world)
    assert any("NOT READ" in line for line in lines)
    assert any("cut off at max_tokens" in line for line in lines)
    assert any("over half of max_tokens" in line for line in lines)
    assert any(
        line.startswith("Defaults do not fit under $80") and '"effort": "low"' in line
        for line in lines
    )


def test_a_chosen_reasoning_setting_is_sent(world: World) -> None:
    run(world, make_plan(reasoning={"effort": "low"}))
    assert {json.dumps(r["reasoning"]) for r in world.requests} == {'{"effort": "low"}'}


def test_preflight_runs_against_the_fake_endpoint_and_rejects_missing_key() -> None:
    svc = PreflightServices(post=http_post, fetch_bars=make_bars)
    with FakeEndpoint() as endpoint:
        plan = make_plan(endpoint=endpoint.url)
        lines = preflight(plan, "fake-key", 2, START + timedelta(days=2), svc)
    assert len(endpoint.calls) == 7 * 2
    assert any(line.startswith("Defaults fit under $80") for line in lines)
    with pytest.raises(PlanError, match="OPENROUTER_API_KEY"):
        preflight(make_plan(), None, 2, START + timedelta(days=2), svc)
    with pytest.raises(PlanError, match="at least 1"):
        preflight(make_plan(), "key", 0, START + timedelta(days=2), svc)

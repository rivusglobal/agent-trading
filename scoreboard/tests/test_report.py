"""The scoreboard shows every agent in the plan, losers and the missing included."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from scoreboard.plan import Agent, Plan
from scoreboard.report import build
from scoreboard.tests.conftest import START, World, make_plan
from scoreboard.tests.fake_endpoint import made_up_reply

RETURNS = {"claude-opus-5.6": 0.04, "gpt-6.3-astra": -0.31, "coin-flip": -0.02}


def stub_judge(
    plan: Plan, data: Path, agent: Agent, until: datetime | None = None
) -> dict[str, Any]:
    if agent.id == "grok-4.7":
        return {"ok": False, "error": {"code": "NOT_ENOUGH_BARS", "message": "too early"}}
    return {
        "ok": True,
        "start": "2027-01-04T13:00:00+00:00",
        "end": (until.isoformat() if until else "2027-01-04T21:00:00+00:00"),
        "agent_return": RETURNS.get(agent.id, 0.0),
        "agent_max_drawdown": 0.1,
        "buy_and_hold_return": 0.07,
        "buy_and_hold_max_drawdown": 0.2,
        "buy_and_hold_trades": 1,
        "counted_changes": 4,
        "decisions_scored": 2,
        "decisions_proven_before_bar": 2,
        "enough_trades": False,
        "time_verified": True,
    }


def table(text: str) -> dict[str, str]:
    return {line.split("|")[1].strip(): line for line in text.splitlines() if line.startswith("| ")}


def test_every_agent_is_shown_with_the_losers_the_missing_and_the_judges_buy_and_hold(
    world: World,
) -> None:
    world.recorder().run()
    world.clock.advance(hours=4)
    world.recorder().run()
    (world.data / "kimi-k3.1-pro" / "decisions.jsonl").unlink()
    now = START + timedelta(hours=21)
    text, chart = build(world.plan, world.data, now, judge=stub_judge, recorder=world.recorder())
    rows = table(text)
    for name in [agent.id for agent in world.plan.agents] + ["buy-and-hold"]:
        assert name in rows and name in chart
    assert "-31.00%" in rows["gpt-6.3-astra"]
    assert "no decision recorded yet" in rows["kimi-k3.1-pro"]
    assert "NOT_ENOUGH_BARS" in rows["grok-4.7"]
    assert "inconclusive: 4 position changes" in rows["claude-opus-5.6"]
    assert "2 of 2" in rows["claude-opus-5.6"]
    assert "+7.00%" in rows["buy-and-hold"] and "2027-01-04T13:00" in rows["buy-and-hold"]


def test_missed_decisions_are_counted_from_the_plan_not_from_the_log(world: World) -> None:
    world.recorder().run()
    now = START + timedelta(hours=12 + 4 * 3 + 1)
    text, _ = build(world.plan, world.data, now, judge=stub_judge, recorder=world.recorder())
    assert table(text)["coin-flip"].split("|")[4].strip() == "5"
    assert "Decisions due so far: 6 of 180 slots" in text


def test_failures_are_all_listed_and_the_latest_reason_of_each_model_is_shown_inert(
    world: World,
) -> None:
    world.bars_error = ConnectionError("exchange unreachable")
    world.recorder().run()
    world.bars_error = None
    world.clock.advance(hours=4)
    attack = "0.5\n![x](http://evil.example/p.png) <b>buy</b> | now"
    world.answer = lambda model, prompt, number: (200, made_up_reply(model, prompt, attack))
    world.recorder().run()
    text, _ = build(
        world.plan, world.data, START + timedelta(hours=21), stub_judge, world.recorder()
    )
    assert text.count("no_prices") == 7 and "exchange unreachable" in text
    reasons = text.split("## Latest reason")[1].split("## Failures")[0]
    assert "- **grok-4.7** chose 0.5" in reasons
    assert "![x]" not in reasons and "<b>" not in reasons and "\\!\\[x\\]" in reasons


def test_a_made_up_plan_says_so_on_the_table_and_the_chart(tmp_path: Path) -> None:
    world = World(tmp_path, make_plan(made_up=True))
    world.recorder().run()
    now = START + timedelta(hours=16)
    text, chart = build(world.plan, world.data, now, judge=stub_judge, recorder=world.recorder())
    assert "THESE DECISIONS ARE MADE UP" in text and "MADE UP" in chart

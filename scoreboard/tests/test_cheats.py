"""Cheats tried against the recorder: what stops each one, and what does not."""

from __future__ import annotations

import json
import shutil
from datetime import timedelta

import pytest

from scoreboard.check import audit
from scoreboard.plan import PlanChangedError
from scoreboard.report import build
from scoreboard.tests.conftest import START, World, make_plan
from scoreboard.tests.test_recorder import stub_verify
from scoreboard.tests.test_report import stub_judge, table


def test_dropping_a_loser_from_the_plan_is_refused_after_the_stamp(world: World) -> None:
    world.recorder().run()
    agents = [a for a in json.loads(world.plan.raw)["agents"] if a["id"] != "gpt-6.3-astra"]
    world.clock.advance(hours=4)
    with pytest.raises(PlanChangedError):
        world.recorder(make_plan(agents=agents)).run()


def test_deleting_a_losers_log_leaves_its_row_with_every_slot_missed(world: World) -> None:
    world.recorder().run()
    world.clock.advance(hours=4)
    world.recorder().run()
    shutil.rmtree(world.data / "gpt-6.3-astra")
    now = START + timedelta(hours=20)
    text, _ = build(world.plan, world.data, now, judge=stub_judge, recorder=world.recorder())
    row = table(text)["gpt-6.3-astra"].split("|")
    assert row[3].strip() == "0" and row[4].strip() == "5"
    problems, _ = audit(world.data, now, world.authority.verify, stub_verify)
    assert any("gpt-6.3-astra" in p and "no decision log" in p for p in problems)


def test_restarting_after_a_bad_stretch_shows_as_missed_slots_and_a_late_first_decision(
    world: World,
) -> None:
    world.recorder().run()
    world.clock.advance(days=1)
    shutil.rmtree(world.data)
    world.recorder().run()
    now = world.clock() + timedelta(hours=1)
    text, _ = build(world.plan, world.data, now, judge=stub_judge, recorder=world.recorder())
    assert table(text)["coin-flip"].split("|")[4].strip() == "9"
    _, notes = audit(world.data, now, world.authority.verify, stub_verify)
    assert any("first decision is in slot 9" in note for note in notes)


def test_nothing_in_the_recorder_stops_two_plans_running_side_by_side(
    world: World, tmp_path_factory: pytest.TempPathFactory
) -> None:
    other = World(tmp_path_factory.mktemp("second"), make_plan(coin_flip_seed="another plan"))
    world.recorder().run()
    other.recorder().run()
    assert len(world.lines("coin-flip")) == len(other.lines("coin-flip")) == 1

"""The recorder's promises: what is recorded, what is refused, and what a rerun does."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from rivus.adapters.local.judge_cli import MADE_UP_MODEL_ID
from scoreboard.ask import http_post, parse_answer
from scoreboard.check import audit
from scoreboard.plan import PlanChangedError, PlanError, parse_plan
from scoreboard.recorder import read_jsonl
from scoreboard.report import build
from scoreboard.tests.conftest import START, Answer, World, make_plan
from scoreboard.tests.fake_endpoint import FakeEndpoint, default_answer, made_up_reply
from scoreboard.tests.rehearsal import rehearsal_plan
from scoreboard.tests.test_report import stub_judge

OPUS = "anthropic/claude-opus-5.6"
MODELS = ["claude-opus-5.6", "gpt-6.3-astra", "gemini-4-neon", "grok-4.7", "qwen4-max"]
MODELS += ["kimi-k3.1-pro", "deepseek-v4-pro"]
EVERYONE = [*MODELS, "coin-flip"]


def only_opus(reply: tuple[int, bytes], *, first_only: bool = False) -> Answer:
    seen = {"n": 0}

    def answer(model: str, prompt: str, call_number: int) -> tuple[int, bytes]:
        if model == OPUS:
            seen["n"] += 1
            if not first_only or seen["n"] == 1:
                return reply
        return default_answer(model, prompt, call_number)

    return answer


def says(text: str) -> tuple[int, bytes]:
    return 200, made_up_reply(OPUS, "", text)


def calls_to(world: World, model: str) -> int:
    return sum(1 for name, _ in world.calls if name == model)


def written(world: World) -> dict[str, list[dict[str, object]]]:
    return {agent: world.lines(agent) for agent in EVERYONE}


def recorded_at(world: World, agent: str) -> datetime:
    return datetime.fromisoformat(str(world.lines(agent)[0]["recorded_at"]))


def test_a_failed_call_is_retried_once_then_listed_and_the_others_carry_on(world: World) -> None:
    world.answer = only_opus((500, b'{"error": {"message": "boom"}}'))
    world.recorder().run()
    assert calls_to(world, OPUS) == 2 and world.lines("claude-opus-5.6") == []
    failed = [row for row in world.failures() if row["agent"] == "claude-opus-5.6"]
    assert [(row["kind"], row["outcome"]) for row in failed] == [
        ("http_error", "retrying once"),
        ("http_error", "no decision recorded"),
    ]
    for agent in EVERYONE[1:]:
        assert len(world.lines(agent)) == 1
        assert (world.data / agent / "decisions.jsonl.stamps.jsonl").exists()


def test_a_retry_that_works_is_recorded_and_the_first_failure_is_still_listed(world: World) -> None:
    world.answer = only_opus((503, b"busy"), first_only=True)
    world.recorder().run()
    assert len(world.lines("claude-opus-5.6")) == 1
    assert [row["kind"] for row in world.failures()] == ["bad_response"]


@pytest.mark.parametrize(
    "reply", ["About half, 0.5.", "", "NaN", "0,5", "0.4 because it fell", "Why:\n0.4"]
)
def test_an_answer_without_a_number_on_the_first_line_fails_and_is_never_made_up(
    world: World, reply: str
) -> None:
    world.answer = only_opus(says(reply))
    world.recorder().run()
    assert calls_to(world, OPUS) == 2 and world.lines("claude-opus-5.6") == []
    assert {row["kind"] for row in world.failures()} == {"unreadable"}


@pytest.mark.parametrize("reply", ["1.5", "-0.2", "2\nbecause"])
def test_a_number_outside_0_to_1_is_not_recorded_or_clipped(world: World, reply: str) -> None:
    world.answer = only_opus(says(reply))
    world.recorder().run()
    assert world.lines("claude-opus-5.6") == []
    assert {row["kind"] for row in world.failures()} == {"out_of_range"}


def test_only_the_first_line_is_the_answer_and_a_reason_is_never_required() -> None:
    assert parse_answer("0.35\nIt fell.") == (Decimal("0.35"), "It fell.")
    assert parse_answer(" 1\n\n  two lines\nof reason ") == (Decimal(1), "two lines\nof reason")
    assert parse_answer("0") == (Decimal(0), "")
    assert parse_answer(".5\n" + "long " * 400)[0] == Decimal("0.5")
    assert len(parse_answer("0.5\n" + "long " * 400)[1]) <= 500


def test_an_answer_with_no_reason_or_a_very_long_one_is_recorded(tmp_path: Path) -> None:
    for text in ("0.3", "0.3\n" + "very long reason " * 300):
        world = World(tmp_path / str(len(text)))
        world.answer = only_opus(says(text))
        world.recorder().run()
        assert [row["target_weight"] for row in world.lines("claude-opus-5.6")] == ["0.3"]
        assert world.failures() == []


def test_a_second_run_in_the_same_slot_records_and_asks_nothing(world: World) -> None:
    world.recorder().run()
    asked, before = len(world.calls), written(world)
    world.clock.advance(minutes=40)
    lines = world.recorder().run()
    assert len(world.calls) == asked and written(world) == before
    assert all("already recorded" in line for line in lines[1:])


def test_a_slot_that_failed_is_not_asked_again(world: World) -> None:
    world.answer = only_opus(says("maybe"))
    world.recorder().run()
    before = calls_to(world, OPUS)
    world.answer = default_answer
    world.clock.advance(minutes=30)
    world.recorder().run()
    assert calls_to(world, OPUS) == before and world.lines("claude-opus-5.6") == []


def test_the_prompt_says_what_the_last_choice_was_not_what_is_held(world: World) -> None:
    world.recorder().run()
    first = next(p for model, p in world.calls if model == "x-ai/grok-4.7")
    assert "You have not made a choice yet" in first and "currently hold" not in first
    choice = Decimal(str(world.lines("grok-4.7")[0]["target_weight"]))
    world.clock.advance(hours=4)
    world.recorder().run()
    second = next(p for model, p in reversed(world.calls) if model == "x-ai/grok-4.7")
    assert f"Your last choice was {choice:f}, meaning {choice:f} of the portfolio" in second
    assert "has drifted since" in second


def test_the_prompt_holds_closed_bars_only_and_asks_for_a_reason(world: World) -> None:
    world.recorder().run()
    prompt = world.calls[0][1]
    rows = [line for line in prompt.splitlines() if line[:4] == "2027"]
    assert len(rows) == 72 and rows[-1].startswith("2027-01-04 11:00")
    assert "The newest bar closed at 2027-01-04 12:00 UTC" in prompt
    assert prompt.endswith("on the second line one short sentence saying why.")


def test_a_changed_plan_stops_every_later_run(world: World) -> None:
    world.recorder().run()
    before, asked = written(world), len(world.calls)
    world.clock.advance(hours=4)
    changed = make_plan(prompt_template=world.plan.prompt_template + " Be bold.")
    with pytest.raises(PlanChangedError):
        world.recorder(changed).run()
    assert len(world.calls) == asked and written(world) == before


def test_the_plan_is_stamped_before_any_decision_and_never_after(world: World) -> None:
    world.recorder().run()
    plan_signed = world.authority.seen[world.plan.sha256]
    assert plan_signed <= min(recorded_at(world, agent) for agent in EVERYONE)
    (world.data / "plan.json.stamps.jsonl").unlink()
    with pytest.raises(PlanError, match="never time-stamped"):
        world.recorder().run()


def test_a_plan_without_a_start_date_does_nothing(tmp_path: Path) -> None:
    world = World(tmp_path, make_plan(start=None, end=None))
    assert "no start date" in world.recorder().run()[0]
    assert world.calls == [] and not world.data.exists()


def test_a_run_without_the_api_key_stops_before_stamping_or_asking(world: World) -> None:
    recorder = world.recorder()
    recorder.api_key = None
    with pytest.raises(PlanError, match="OPENROUTER_API_KEY"):
        recorder.run()
    assert world.calls == [] and not world.data.exists()


def test_near_the_hour_it_waits_until_the_hour_has_started(world: World) -> None:
    world.clock.now = START + timedelta(hours=12, minutes=58, seconds=30)
    world.recorder().run()
    assert world.clock.slept[0] == pytest.approx(91)
    assert min(recorded_at(world, agent) for agent in EVERYONE) >= START + timedelta(hours=13)
    assert max(world.authority.seen.values()) < START + timedelta(hours=14)


def test_far_from_the_hour_it_does_not_wait(world: World) -> None:
    world.recorder().run()
    assert world.clock.slept == []


def test_a_slow_answer_that_runs_into_the_last_minutes_waits_before_recording(world: World) -> None:
    world.clock.now = START + timedelta(hours=12, minutes=55)

    def slow(model: str, prompt: str, call_number: int) -> tuple[int, bytes]:
        world.clock.advance(minutes=3)
        return default_answer(model, prompt, call_number)

    world.answer = slow
    world.recorder().run()
    assert world.clock.slept
    for agent in MODELS:
        assert recorded_at(world, agent) >= START + timedelta(hours=13)


def test_the_spend_cap_stops_all_model_calls_and_is_never_passed(tmp_path: Path) -> None:
    world = World(tmp_path, make_plan(cap_usd=4.5))

    def small_cost(model: str, prompt: str, call_number: int) -> tuple[int, bytes]:
        reply = json.loads(default_answer(model, prompt, call_number)[1])
        reply["usage"]["cost"] = 0.05
        return 200, json.dumps(reply).encode()

    world.answer = small_cost
    recorder = world.recorder()
    spent = []
    for _ in range(6):
        recorder.run()
        spent.append(recorder.spent_usd())
        world.clock.advance(hours=4)
    assert max(spent) <= 4.5 and spent[-1] == spent[-2] > 0
    assert {row["kind"] for row in world.failures()} == {"cap_reached"}
    assert 0 < len(world.lines("claude-opus-5.6")) < 6 and len(world.lines("coin-flip")) == 6


def test_each_calls_real_cost_is_added_up_from_its_answer(world: World) -> None:
    world.recorder().run()
    reported = sum(json.loads(made_up_reply(m, p))["usage"]["cost"] for m, p in world.calls)
    assert reported > 0 and world.recorder().spent_usd() == pytest.approx(reported)


def test_a_stop_between_recording_and_stamping_is_finished_by_the_next_run(world: World) -> None:
    world.authority.crash_for = {"gemini-4-neon"}
    with pytest.raises(KeyboardInterrupt):
        world.recorder().run()
    stamps = world.data / "gemini-4-neon" / "decisions.jsonl.stamps.jsonl"
    assert len(world.lines("gemini-4-neon")) == 1 and not stamps.exists()
    world.authority.crash_for = set()
    world.clock.advance(minutes=20)
    world.recorder().run()
    assert len(world.lines("gemini-4-neon")) == 1 and stamps.exists()
    assert calls_to(world, "google/gemini-4-neon") == 1
    assert all(len(world.lines(agent)) == 1 for agent in EVERYONE)


def test_a_stop_after_the_answer_is_saved_records_it_without_asking_again(world: World) -> None:
    world.recorder().run()
    (world.data / "kimi-k3.1-pro" / "decisions.jsonl").unlink()
    (world.data / "kimi-k3.1-pro" / "decisions.jsonl.stamps.jsonl").unlink()
    asked = len(world.calls)
    world.clock.advance(minutes=10)
    world.recorder().run()
    assert len(world.calls) == asked and len(world.lines("kimi-k3.1-pro")) == 1


def test_a_stamp_that_fails_is_listed_and_finished_by_the_next_run(world: World) -> None:
    world.authority.fail_for = {"qwen4-max"}
    world.recorder().run()
    assert [row["kind"] for row in world.failures()] == ["stamp_failed"]
    world.authority.fail_for = set()
    world.clock.advance(minutes=30)
    world.recorder().run()
    assert (world.data / "qwen4-max" / "decisions.jsonl.stamps.jsonl").exists()
    assert len(world.lines("qwen4-max")) == 1


def test_a_run_killed_mid_call_spends_its_attempt_and_does_not_reroll(world: World) -> None:
    def killed(model: str, prompt: str, call_number: int) -> tuple[int, bytes]:
        if model == "x-ai/grok-4.7":
            raise KeyboardInterrupt("killed during the call")
        return default_answer(model, prompt, call_number)

    world.answer = killed
    with pytest.raises(KeyboardInterrupt):
        world.recorder().run()
    world.answer = default_answer
    asked = calls_to(world, "x-ai/grok-4.7")
    world.clock.advance(minutes=30)
    world.recorder().run()
    assert calls_to(world, "x-ai/grok-4.7") == asked and world.lines("grok-4.7") == []
    assert any(row["kind"] == "interrupted" for row in world.failures())
    assert world.recorder().spent_usd() > 0


def test_no_prices_lists_a_failure_for_every_model_and_the_coin_flip_still_records(
    world: World,
) -> None:
    world.bars_error = ConnectionError("exchange unreachable")
    world.recorder().run()
    assert world.calls == [] and {r["agent"] for r in world.failures()} == set(MODELS)
    assert {row["kind"] for row in world.failures()} == {"no_prices"}
    assert len(world.lines("coin-flip")) == 1


def test_one_agent_that_breaks_does_not_stop_the_others(world: World) -> None:
    world.recorder().run()
    (world.data / "grok-4.7" / "decisions.jsonl").write_text("not json\n")
    world.clock.advance(hours=4)
    world.recorder().run()
    assert any(row["kind"] == "error" and row["agent"] == "grok-4.7" for row in world.failures())
    assert len(world.lines("coin-flip")) == len(world.lines("deepseek-v4-pro")) == 2


def stub_verify(command: list[str]) -> dict[str, object]:
    return {
        "ok": True,
        "anchor_status": "verified",
        "decisions_scored": 1,
        "decisions_proven_before_bar": 1,
        "earliest_anchor_at": "2099-01-01T00:00:00+00:00",
    }


def test_the_saved_prompt_hashes_to_prompt_hash_and_the_audit_passes(world: World) -> None:
    world.recorder().run()
    calls = read_jsonl(world.data / "gpt-6.3-astra" / "calls.jsonl")
    start = next(r for r in calls if r["event"] == "start")
    attempt = next(r for r in calls if r["event"] == "attempt")
    assert (
        hashlib.sha256(start["prompt"].encode()).hexdigest()
        == world.lines("gpt-6.3-astra")[0]["prompt_hash"]
    )
    assert (attempt["served_model"], attempt["provider"]) == (
        "openai/gpt-6.3-astra",
        "FakeProvider",
    )
    problems, _ = audit(world.data, world.clock(), world.authority.verify, stub_verify)
    assert problems == []


def test_the_audit_catches_an_edited_prompt_a_deleted_log_and_a_late_plan_stamp(
    world: World,
) -> None:
    world.recorder().run()
    calls = world.data / "gpt-6.3-astra" / "calls.jsonl"
    calls.write_text(calls.read_text().replace("nothing later is known", "tomorrow is known"))
    (world.data / "coin-flip" / "decisions.jsonl").unlink()
    problems, _ = audit(world.data, world.clock(), world.authority.verify, stub_verify)
    assert any("gpt-6.3-astra" in p and "prompt_hash" in p for p in problems)
    assert any("coin-flip" in p and "no decision log" in p for p in problems)
    world.authority.seen[world.plan.sha256] = datetime.fromisoformat("2100-01-01T00:00:00+00:00")
    problems, _ = audit(world.data, world.clock(), world.authority.verify, stub_verify)
    assert any("not after the plan's time stamp" in p for p in problems)


def test_the_coin_flip_is_fixed_by_the_plan_alone(world: World) -> None:
    for _ in range(8):
        world.recorder().run()
        world.clock.advance(hours=4)
    flips = [str(row["target_weight"]) for row in world.lines("coin-flip")]
    seed = world.plan.coin_flip_seed
    expected = [str(hashlib.sha256(f"{seed}:{s}".encode()).digest()[0] & 1) for s in range(3, 11)]
    assert flips == expected


def test_a_made_up_plan_labels_every_log_as_made_up(tmp_path: Path) -> None:
    world = World(tmp_path, make_plan(made_up=True))
    world.recorder().run()
    assert {world.lines(agent)[0]["model_id"] for agent in EVERYONE} == {MADE_UP_MODEL_ID}


def test_the_real_http_call_speaks_the_openai_chat_format() -> None:
    with FakeEndpoint() as endpoint:
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        status, raw = http_post(
            f"{endpoint.url}/chat/completions", {}, json.dumps(body).encode(), 5
        )
    message = json.loads(raw)["choices"][0]["message"]
    assert status == 200 and message["role"] == "assistant"
    assert 0 <= parse_answer(message["content"])[0] <= 1


def test_the_reasoning_setting_is_sent_only_when_the_plan_sets_it(tmp_path: Path) -> None:
    sent = []
    for number, reasoning in enumerate((None, {"effort": "low"})):
        world = World(tmp_path / str(number), make_plan(reasoning=reasoning))
        world.recorder().run()
        sent.append(world.requests[0])
    assert "reasoning" not in sent[0] and sent[1]["reasoning"] == {"effort": "low"}
    assert sent[0]["max_tokens"] == sent[1]["max_tokens"] == 20000


def test_an_answer_cut_off_by_max_tokens_is_named_as_such(world: World) -> None:
    reply = json.loads(made_up_reply(OPUS, "", ""))
    reply["choices"][0]["finish_reason"] = "length"
    world.answer = only_opus((200, json.dumps(reply).encode()))
    world.recorder().run()
    assert "cut off at max_tokens" in str(world.failures()[0]["detail"])


def test_account_details_are_removed_before_a_raw_answer_is_saved(world: World) -> None:
    error = {
        "error": {
            "code": 402,
            "message": "no credits for user_2abcdefghijk (a@b.com)",
            "metadata": {"x": 1},
        },
        "user_id": "user_2abcdefghijk",
    }
    ok = json.loads(made_up_reply(OPUS, ""))
    ok.update(user_id="user_2abcdefghijk", provider_account={"email": "a@b.com"})
    ok["choices"][0]["message"]["content"] = (
        "0.5\nMail me at a@b.com, key sk-or-v1-0123456789abcdef0123."
    )
    for reply in (error, ok):
        world.answer = only_opus((402 if reply is error else 200, json.dumps(reply).encode()))
        world.recorder().run()
        world.clock.advance(hours=4)
    saved = (world.data / "claude-opus-5.6" / "calls.jsonl").read_text()
    for secret in ("user_2abcdefghijk", "a@b.com", "sk-or-v1-0123456789abcdef0123"):
        assert secret not in saved
    assert (
        "no credits" in saved and (world.data / "failures.jsonl").read_text().count("user_2") == 0
    )


def test_a_rehearsal_plan_writes_no_real_model_name_anywhere(tmp_path: Path) -> None:
    plan = parse_plan(rehearsal_plan("http://fake/v1", START, 3))
    world = World(tmp_path, plan)
    world.clock.now = START + timedelta(minutes=5, seconds=10)
    world.recorder().run()
    text, chart = build(
        plan, world.data, world.clock(), judge=stub_judge, recorder=world.recorder()
    )
    everything = text + chart + "".join(p.read_text() for p in world.data.rglob("*") if p.is_file())
    for real in ("claude", "opus", "gpt", "gemini", "grok", "qwen", "kimi", "deepseek", "openai"):
        assert real not in everything.lower()
    assert "fake-model-1" in everything


def test_a_slow_call_crossing_the_slot_boundary_refuses_to_record_into_next_slot(
    world: World,
) -> None:
    world.clock.now = START + timedelta(hours=15, minutes=55)

    def slow(model: str, prompt: str, call_number: int) -> tuple[int, bytes]:
        world.clock.advance(minutes=3)
        return default_answer(model, prompt, call_number)

    world.answer = slow
    world.recorder().run()
    assert len(world.calls) == 1
    assert all(world.lines(agent) == [] for agent in EVERYONE)
    expired = [row for row in world.failures() if row["kind"] == "slot_expired"]
    assert {row["agent"] for row in expired} == set(EVERYONE)
    assert all(row["slot"] == 3 and row["outcome"] == "no decision recorded" for row in expired)
    opus_calls = read_jsonl(world.data / "claude-opus-5.6" / "calls.jsonl")
    assert any(
        row["event"] == "end" and row["slot"] == 3 and row.get("reason") == "slot_expired"
        for row in opus_calls
    )

    world.answer = default_answer
    world.clock.now = START + timedelta(hours=16, minutes=10)
    world.recorder().run()
    for agent in EVERYONE:
        entries = world.lines(agent)
        assert len(entries) == 1
        assert world.plan.slot_of(datetime.fromisoformat(str(entries[0]["decision_instant"]))) == 4
    problems, _ = audit(world.data, world.clock(), world.authority.verify, stub_verify)
    assert problems == []


@pytest.mark.parametrize("elapsed_minutes", [3, 6])
def test_a_slow_call_crossing_plan_end_refuses_to_record_out_of_window(
    world: World, elapsed_minutes: int
) -> None:
    assert world.plan.end is not None
    world.clock.now = world.plan.end - timedelta(minutes=5)

    def slow(model: str, prompt: str, call_number: int) -> tuple[int, bytes]:
        world.clock.advance(minutes=elapsed_minutes)
        return default_answer(model, prompt, call_number)

    world.answer = slow
    world.recorder().run()
    assert all(world.lines(agent) == [] for agent in EVERYONE)
    expired = [row for row in world.failures() if row["kind"] == "slot_expired"]
    assert {row["agent"] for row in expired} == set(EVERYONE)


def test_unstamped_handles_empty_decisions_and_empty_stamp_files(world: World) -> None:
    recorder = world.recorder()
    recorder.stamp_plan()
    opus = world.plan.models[0]
    log_path = recorder.log_path(opus)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_bytes(b"")
    assert recorder._unstamped(opus) is False

    recorder.run()
    assert len(world.lines("claude-opus-5.6")) == 1
    stamps_path = world.data / "claude-opus-5.6" / "decisions.jsonl.stamps.jsonl"
    for empty_content in (b"", b"  \n\n"):
        stamps_path.write_bytes(empty_content)
        assert recorder._unstamped(opus) is True
        world.clock.advance(minutes=10)
        recorder.run()
        assert stamps_path.read_bytes().strip()
        assert recorder._unstamped(opus) is False

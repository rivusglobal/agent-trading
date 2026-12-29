"""Regression tests for the 8 adversarial scoreboard review findings."""

from __future__ import annotations

import http.client
import json
import math
import re
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml

from rivus.core.contracts.decision_log import (
    AgentDecision,
    DecisionProvenance,
    stamp_retrospective_decision,
)
from rivus_sdk.local import AppendOnlyDecisionLog
from scoreboard.__main__ import main as cli_main
from scoreboard.ask import ask, scrub
from scoreboard.check import AuditOptions, audit
from scoreboard.plan import Agent, Plan, PlanError, parse_plan
from scoreboard.recorder import Recorder
from scoreboard.report import build, run_judge
from scoreboard.tests.conftest import World, make_plan
from scoreboard.tests.fake_endpoint import made_up_reply
from scoreboard.tests.test_recorder import OPUS, only_opus
from scoreboard.tests.test_report import stub_judge


def _verified(_cmd: list[str]) -> dict[str, object]:
    return {
        "ok": True,
        "anchor_status": "verified",
        "decisions_scored": 1,
        "decisions_proven_before_bar": 1,
        "earliest_anchor_at": "2099-01-01T00:00:00+00:00",
    }


def test_f1_audit_rejects_swapped_model_id_run_id_and_symlinks(world: World) -> None:
    world.recorder().run()
    # Swap grok-4.7's directory with a copy of coin-flip's log (wrong model_id and run_id).
    coin_log = (world.data / "coin-flip" / "decisions.jsonl").read_bytes()
    (world.data / "grok-4.7" / "decisions.jsonl").write_bytes(coin_log)
    problems, _ = audit(world.data, world.clock(), world.authority.verify, _verified)
    assert any("grok-4.7" in p and ("model_id" in p or "run_id" in p) for p in problems)

    # Also reject any symlink inside data/.
    link = world.data / "sneaky-link"
    link.symlink_to(world.data / "plan.json")
    problems, _ = audit(world.data, world.clock(), world.authority.verify, _verified)
    assert any("symlink" in p.lower() for p in problems)


def test_f1_audit_rejects_calls_weight_or_model_mismatch_and_malformed_rows(world: World) -> None:
    world.recorder().run()
    calls_path = world.data / "gpt-6.3-astra" / "calls.jsonl"
    rows = [json.loads(line) for line in calls_path.read_text().splitlines()]
    # Alter requested_model and saved attempt weight, plus append a row without "event".
    for row in rows:
        if row.get("event") == "start":
            row["requested_model"] = "openai/other-model"
        if row.get("event") == "attempt" and row.get("weight") is not None:
            row["weight"] = "0.99" if row["weight"] != "0.99" else "0.01"
    rows.append({"bad": "row-without-event"})
    calls_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    problems, _ = audit(world.data, world.clock(), world.authority.verify, _verified)
    assert any("gpt-6.3-astra" in p and "requested_model" in p for p in problems)
    assert any("gpt-6.3-astra" in p and "weight" in p for p in problems)
    assert any("gpt-6.3-astra" in p and "malformed" in p.lower() for p in problems)


def test_f1_audit_rejects_rigged_coin_flip(world: World) -> None:
    world.recorder().run()
    coin_path = world.data / "coin-flip" / "decisions.jsonl"
    entry = AppendOnlyDecisionLog(coin_path).read().entries[0]
    flipped = Decimal(0) if entry.target_weight == Decimal(1) else Decimal(1)
    coin_path.unlink()
    rebuilt = AppendOnlyDecisionLog(coin_path, clock=lambda: entry.decision_instant)
    rebuilt.record_forward(
        AgentDecision(
            entry.instrument_id, entry.model_id, entry.prompt_hash, entry.run_id, None, flipped
        )
    )
    problems, _ = audit(world.data, world.clock(), world.authority.verify, _verified)
    assert any("coin-flip" in p and "coin-flip" in p.lower() for p in problems)


def test_f1_cli_check_enforces_plan_and_rejects_made_up_by_default(tmp_path: Path) -> None:
    world = World(tmp_path / "madeup", make_plan(made_up=True))
    world.recorder().run()
    problems, _ = audit(world.data, world.clock(), world.authority.verify, _verified)
    assert any("made_up" in p for p in problems)
    ok_problems, _ = audit(
        world.data,
        world.clock(),
        world.authority.verify,
        _verified,
        options=AuditOptions(allow_made_up=True),
    )
    assert ok_problems == []

    other_plan = tmp_path / "other_plan.json"
    other_plan.write_bytes(make_plan(cap_usd=50).raw)
    exit_code = cli_main(["check", "--data", str(world.data), "--plan", str(other_plan)])
    assert exit_code == 1


def test_f2_audit_rejects_unscored_unverified_out_of_order_and_duplicate_slots(
    world: World,
) -> None:
    world.recorder().run()

    def unscored(_cmd: list[str]) -> dict[str, object]:
        return {
            "ok": True,
            "anchor_status": "unscored",
            "decisions_scored": 0,
            "decisions_proven_before_bar": 0,
            "earliest_anchor_at": "2099-01-01T00:00:00+00:00",
        }

    problems, _ = audit(world.data, world.clock(), world.authority.verify, unscored)
    assert any("unscored" in p or "not fully verified" in p for p in problems)

    # Record a second decision in the same slot for coin-flip (duplicate slot).
    coin_path = world.data / "coin-flip" / "decisions.jsonl"
    first = AppendOnlyDecisionLog(coin_path).read().entries[0]
    AppendOnlyDecisionLog(
        coin_path, clock=lambda: first.decision_instant + timedelta(minutes=5)
    ).record_forward(
        AgentDecision(
            first.instrument_id,
            first.model_id,
            first.prompt_hash,
            first.run_id,
            None,
            first.target_weight,
        )
    )
    problems, _ = audit(world.data, world.clock(), world.authority.verify, _verified)
    assert any("coin-flip" in p and "same slot" in p for p in problems)

    # Replace grok-4.7 log with unverified provenance and out-of-order timestamps.
    grok_path = world.data / "grok-4.7" / "decisions.jsonl"
    orig = AppendOnlyDecisionLog(grok_path).read().entries[0]
    grok_path.unlink()
    from rivus.core.contracts.decision_log import serialize_decision_record

    dec = AgentDecision(
        orig.instrument_id, orig.model_id, orig.prompt_hash, orig.run_id, None, orig.target_weight
    )
    r1 = stamp_retrospective_decision(
        dec, decision_instant=orig.decision_instant + timedelta(hours=4)
    )
    r2 = stamp_retrospective_decision(dec, decision_instant=orig.decision_instant)
    assert r1.provenance is DecisionProvenance.UNVERIFIED
    grok_path.write_text(
        serialize_decision_record(r1) + "\n" + serialize_decision_record(r2) + "\n"
    )
    problems, _ = audit(world.data, world.clock(), world.authority.verify, _verified)
    assert any("grok-4.7" in p and "forward_recorded" in p for p in problems)
    assert any("grok-4.7" in p and "time order" in p for p in problems)


@pytest.mark.parametrize(
    "bad_cost", [True, False, -50.0, float("nan"), float("inf"), float("-inf")]
)
def test_f3_spend_cap_rejects_invalid_reported_costs_and_200_non_json(
    world: World, bad_cost: object
) -> None:
    reply = json.loads(made_up_reply(OPUS, "hello"))
    reply["usage"]["cost"] = bad_cost
    # json.dumps with allow_nan=True produces NaN/Infinity; test via custom raw JSON or valid JSON.
    raw = json.dumps(reply).encode()
    attempt = ask(
        world.plan,
        world.plan.models[0],
        "hello",
        "key",
        lambda _u, _h, _b, _t: (200, raw),
    )
    assert math.isfinite(attempt.cost_usd) and attempt.cost_usd > 0

    non_json = ask(
        world.plan,
        world.plan.models[0],
        "hello",
        "key",
        lambda _u, _h, _b, _t: (200, b"<html>proxy error</html>"),
    )
    assert math.isfinite(non_json.cost_usd) and non_json.cost_usd > 0


def test_f3_plan_rejects_non_positive_model_pricing_and_bad_stored_costs_close_cap(
    world: World,
) -> None:
    raw = json.loads(world.plan.raw)
    raw["agents"][0]["usd_per_mtok_out"] = 0.0
    with pytest.raises(PlanError):
        parse_plan(json.dumps(raw).encode())

    raw = json.loads(world.plan.raw)
    raw["agents"][0]["usd_per_mtok_in"] = -1.0
    with pytest.raises(PlanError):
        parse_plan(json.dumps(raw).encode())

    # Negative or NaN stored cost_usd in calls.jsonl must fail closed on the spend cap.
    world.recorder().run()
    calls_path = world.data / "claude-opus-5.6" / "calls.jsonl"
    calls_path.write_text(
        calls_path.read_text()
        + json.dumps({"event": "attempt", "slot": 99, "cost_usd": -1000.0})
        + "\n"
    )
    world.clock.advance(hours=4)
    before = len(world.calls)
    world.recorder().run()
    assert len(world.calls) == before
    assert any(row["kind"] == "cap_reached" for row in world.failures())


def test_f4_scrubs_exceptions_http_exception_case_urls_nested_json_and_unicode_escapes(
    world: World,
) -> None:
    def boom(_u: str, _h: dict[str, str], _b: bytes, _t: float) -> tuple[int, bytes]:
        raise http.client.RemoteDisconnected(
            "failed at https://alice:s3cr3t@openrouter.ai/api?api_key=abc123&token=xyz "
            "bearer\u0020tok999 SK-ABCDEF0123456789ABCD USER_ABCDEFGH12"
        )

    attempt = ask(world.plan, world.plan.models[0], "hi", "key", boom)
    assert attempt.status == "network"
    for leaked in ("s3cr3t", "abc123", "xyz", "tok999", "SK-ABCDEF", "USER_ABCDEFGH12"):
        assert leaked not in attempt.detail

    nested = {
        "error": {
            "message": "bearer\\u0020mysecret123",
            "metadata": {
                "raw": json.dumps(
                    {
                        "user_id": "user_9999888877",
                        "nested_msg": "https://bob:pw99@x.example/?key=secret99",
                    }
                )
            },
        }
    }
    cleaned = json.dumps(scrub(nested))
    for leaked in ("mysecret123", "user_9999888877", "pw99", "secret99"):
        assert leaked not in cleaned

    # Also scrub _stamp() failures.
    def bad_stamp(_log: Path) -> datetime:
        raise RuntimeError("tsa failed with bearer SECRET_TOKEN_12345")

    rec = world.recorder()
    rec.svc.stamp_log = bad_stamp
    rec.run()
    failures_text = (world.data / "failures.jsonl").read_text()
    assert "SECRET_TOKEN_12345" not in failures_text


def test_f5_report_passes_until_and_flags_mismatched_agent_windows(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.recorder().run()
    seen_commands: list[list[str]] = []

    def fake_run_judge_json(cmd: list[str]) -> dict[str, Any]:
        seen_commands.append(cmd)
        return {"ok": False, "error": {"code": "NO_OUTPUT", "message": "stub"}}

    monkeypatch.setattr("scoreboard.report.run_judge_json", fake_run_judge_json)
    assert world.plan.end is not None
    after_end = world.plan.end + timedelta(days=5)
    run_judge(world.plan, world.data, world.plan.models[0], until=world.plan.end)
    assert "--until" in seen_commands[0]
    assert world.plan.end.isoformat() in seen_commands[0]

    # build() passes min(now, plan.end) as until and flags mismatched start windows.
    seen_until: list[datetime] = []

    def window_judge(plan: Plan, data: Path, agent: Agent, until: datetime) -> dict[str, Any]:
        seen_until.append(until)
        result = stub_judge(plan, data, agent)
        result["end"] = until.isoformat()
        if agent.id == "coin-flip":
            result["start"] = "2027-01-04T09:00:00+00:00"
        return result

    text, _ = build(
        world.plan, world.data, after_end, judge=window_judge, recorder=world.recorder()
    )
    assert all(u == world.plan.end for u in seen_until)
    assert "different window" in text.lower()
    assert "2027-01-04T13:00" in text


def test_f6_report_strips_ansi_bidi_neutralizes_urls_truncates_before_escape_and_quotes_verdict(
    world: World,
) -> None:
    world.recorder().run()
    # Failure detail with many pipes so escaping expands >120 chars; truncating after escape
    # would leave a trailing backslash before the table delimiter `|`.
    world.answer = only_opus(
        (
            200,
            made_up_reply(
                OPUS,
                "",
                "0.5\n\x1b[31mred\x1b[0m \u202eevil\u202c https://evil.example/x www.bad.example",
            ),
        )
    )
    world.clock.advance(hours=4)
    world.recorder().run()
    rec = world.recorder()
    rec._fail(99, world.plan.models[0], "err", "|" * 119 + "X")

    def verdict_judge(
        plan: Plan, data: Path, agent: Agent, until: datetime | None = None
    ) -> dict[str, Any]:
        if agent.id == "grok-4.7":
            return {
                "ok": False,
                "error": {
                    "code": "BAD",
                    "message": "boom | [click](https://evil.example) \x1b[31mred\x1b[0m",
                },
            }
        return stub_judge(plan, data, agent)

    text, _ = build(world.plan, world.data, world.clock(), judge=verdict_judge, recorder=rec)
    assert "\x1b[" not in text
    assert "\u202e" not in text
    assert "https://evil.example" not in text
    assert "www.bad.example" not in text
    # Every failure table line must not end a cell with an unescaped dangling backslash before ` |`.
    for line in text.splitlines():
        if line.startswith("| ") and "| err |" in line:
            # Removing escaped `\|` must leave exactly 7 table delimiters (6 columns).
            assert re.sub(r"\\\|", "", line).count("|") == 7
            assert not line.rstrip().endswith("\\|")
    grok_row = next(line for line in text.splitlines() if line.startswith("| grok-4.7 |"))
    assert "[click](" not in grok_row and "boom \\|" in grok_row


def test_f7_workflow_and_commit_plan_hardening(tmp_path: Path) -> None:
    workflow = (
        Path(__file__).resolve().parents[2] / ".github" / "workflows" / "scoreboard.yml"
    ).read_text()
    assert "ls-remote --exit-code --heads origin scoreboard-data" in workflow
    assert "plan.json.stamps.jsonl" in workflow

    parsed = yaml.safe_load(workflow)
    assert isinstance(parsed, dict)
    triggers = parsed.get(True) if True in parsed else parsed.get("on")
    assert isinstance(triggers, dict)
    assert "workflow_dispatch" in triggers
    assert "schedule" not in triggers
    assert parsed.get("permissions") == {"contents": "read"}
    record_job = parsed["jobs"]["record"]
    assert record_job["if"] == "github.repository == 'rivusglobal/agent-trading'"
    assert record_job["environment"] == "scoreboard"
    assert record_job["permissions"] == {"contents": "write"}

    # If stamping the plan fails, commit_plan must not leave an unstamped plan.json behind.
    world = World(tmp_path, make_plan())

    def fail_stamp(_digest: str, _stamps: Path) -> datetime:
        raise ConnectionError("tsa unreachable")

    rec: Recorder = world.recorder()
    rec.svc.stamp_digest = fail_stamp
    with pytest.raises(ConnectionError):
        rec.commit_plan()
    assert not (world.data / "plan.json").exists()


@pytest.mark.parametrize(
    "payload",
    [
        {"choices": []},
        {"choices": "not-a-list"},
        {"choices": [None]},
        {"choices": [{"message": "not-a-dict"}]},
        {"choices": [{"message": None}]},
    ],
)
def test_f8_malformed_choices_returns_retryable_attempt_and_plan_validates_id_and_margin(
    world: World, payload: dict[str, Any]
) -> None:
    raw = json.dumps(payload).encode()
    attempt = ask(world.plan, world.plan.models[0], "hi", "key", lambda _u, _h, _b, _t: (200, raw))
    assert attempt.status in ("bad_response", "unreadable")
    assert attempt.weight is None

    for bad_id in ("../escape", "a/b", "a..b", "Bad Caps", "has space"):
        data = json.loads(world.plan.raw)
        data["agents"][0]["id"] = bad_id
        with pytest.raises(PlanError):
            parse_plan(json.dumps(data).encode())

    for bad_margin in (-1, 3600, 7200):
        data = json.loads(world.plan.raw)
        data["wait_margin_seconds"] = bad_margin
        with pytest.raises(PlanError):
            parse_plan(json.dumps(data).encode())

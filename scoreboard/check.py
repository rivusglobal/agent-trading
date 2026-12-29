"""A stranger's audit of a data folder. ``rivus-judge verify`` does the chain, the signatures and
the check that each decision was stamped before its bar; this adds what only the plan knows."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from rivus.adapters.local.judge_cli import MADE_UP_MODEL_ID
from rivus.adapters.local.rfc3161 import default_stamp_path, verify_timestamp
from rivus.core.contracts.decision_log import DecisionProvenance, DecisionRecord
from rivus.core.contracts.decision_log_anchor import AnchorError, parse_anchor_file_bytes
from rivus_sdk.local import AppendOnlyDecisionLog, hash_prompt
from scoreboard.plan import Agent, Plan, PlanError, parse_plan
from scoreboard.report import judge_command, run_judge_json

JudgeJson = Callable[[list[str]], dict[str, Any]]


@dataclass(frozen=True)
class AuditOptions:
    expected_plan: Path | None = None
    allow_made_up: bool = False


def _symlinks(data: Path) -> list[str]:
    found: list[str] = []
    if data.is_symlink():
        found.append(str(data))
        return found
    for root, dirs, files in os.walk(data, followlinks=False):
        for name in (*dirs, *files):
            path = Path(root, name)
            if path.is_symlink():
                found.append(str(path.relative_to(data)))
    return found


def audit(
    data: Path,
    now: datetime,
    verify: Callable[[str, bytes], datetime] = verify_timestamp,
    judge: JudgeJson = run_judge_json,
    *,
    options: AuditOptions | None = None,
) -> tuple[list[str], list[str]]:
    """``(problems, notes)``. A problem means the record cannot be trusted as it stands."""
    opts = options or AuditOptions()
    if not data.exists():
        return [f"data folder does not exist: {data}"], []
    links = _symlinks(data)
    if links:
        return [f"symlinks are not allowed in the data folder: {', '.join(links)}"], []
    copy = data / "plan.json"
    if not copy.exists() or not default_stamp_path(copy).exists():
        return ["plan.json or its time stamp is missing"], []
    raw_plan = copy.read_bytes()
    if opts.expected_plan is not None:
        if not opts.expected_plan.exists() or opts.expected_plan.read_bytes() != raw_plan:
            return ["data/plan.json does not match the expected plan"], []
    try:
        plan = parse_plan(raw_plan)
        stamps = parse_anchor_file_bytes(default_stamp_path(copy).read_bytes())
    except (PlanError, AnchorError, OSError) as exc:
        return [f"plan or plan stamp is unreadable: {exc}"], []
    if len(stamps) != 1 or stamps[0].digest != hashlib.sha256(plan.raw).hexdigest():
        return ["the plan was changed after its hash was time-stamped"], []
    try:
        signed = verify(stamps[0].digest, stamps[0].token)
    except AnchorError as exc:
        return [f"plan stamp failed verification: {exc}"], []
    notes = [f"plan {plan.sha256} was signed by the time authority at {signed.isoformat()}"]
    notes.append(
        f"{plan.closed_slots(now)} of {plan.total_slots if plan.start else 0} slots are due"
    )
    problems: list[str] = []
    if plan.made_up:
        if opts.allow_made_up:
            notes.append("plan is marked made_up (rehearsal)")
        else:
            problems.append("plan is marked made_up (pass --allow-made-up to audit a rehearsal)")
    for agent in plan.agents:
        found, late = _agent(plan, data, agent, signed, judge)
        problems += found
        notes += late
    return problems, notes


def _check_entries(
    plan: Plan, agent: Agent, entries: Sequence[DecisionRecord]
) -> tuple[list[str], list[str]]:
    problems, notes = [], []
    expected_model = MADE_UP_MODEL_ID if plan.made_up else (agent.model or agent.kind)
    if any(e.model_id != expected_model or e.run_id != agent.id for e in entries):
        problems.append(f"{agent.id}: decisions do not match the agent's model_id or run_id")
    if any(e.provenance is not DecisionProvenance.FORWARD_RECORDED for e in entries):
        problems.append(f"{agent.id}: contains decisions without forward_recorded provenance")
    if any(
        a.decision_instant > b.decision_instant
        or (
            a.recorded_at is not None
            and b.recorded_at is not None
            and a.recorded_at > b.recorded_at
        )
        for a, b in zip(entries, entries[1:], strict=False)
    ):
        problems.append(f"{agent.id}: decision log entries are not in time order")
    slots = [plan.slot_of(e.decision_instant) for e in entries]
    if any(
        e.instrument_id != plan.instrument or s is None for e, s in zip(entries, slots, strict=True)
    ):
        problems.append(f"{agent.id}: decisions do not match the plan's instrument or window")
    if len(set(slots)) != len(slots):
        problems.append(f"{agent.id}: multiple decisions recorded in the same slot")
    first_slot = slots[0]
    if first_slot:
        notes.append(
            f"{agent.id}: first decision is in slot {first_slot}, so {first_slot} slots were missed"
        )
    return problems, notes


def _check_judge(
    plan: Plan, log: Path, agent: Agent, plan_signed: datetime, judge: JudgeJson
) -> list[str]:
    checked = judge(judge_command(plan, log, verify=True))
    if not checked["ok"]:
        return [f"{agent.id}: {checked['error']['code']}: {checked['error']['message']}"]
    problems: list[str] = []
    status = checked.get("anchor_status")
    if status != "verified" or checked["decisions_scored"] <= 0:
        problems.append(
            f"{agent.id}: time stamps are not fully verified "
            f"(status={status}, scored={checked['decisions_scored']})"
        )
    elif checked["decisions_proven_before_bar"] < checked["decisions_scored"]:
        problems.append(f"{agent.id}: some decisions were not stamped before their bar")
    first_stamp = checked["earliest_anchor_at"]
    if first_stamp is None or datetime.fromisoformat(first_stamp) <= plan_signed:
        problems.append(f"{agent.id}: its first time stamp is not after the plan's time stamp")
    return problems


def _agent(
    plan: Plan, data: Path, agent: Agent, plan_signed: datetime, judge: JudgeJson
) -> tuple[list[str], list[str]]:
    log = data / agent.id / "decisions.jsonl"
    if not log.exists():
        return [f"{agent.id}: listed in the plan but has no decision log"], []
    try:
        entries = AppendOnlyDecisionLog(log).read().entries
    except ValueError as exc:
        return [f"{agent.id}: the hash chain is broken or unreadable: {exc}"], []
    if not entries:
        return [f"{agent.id}: decision log is empty"], []
    problems, notes = _check_entries(plan, agent, entries)
    problems += _check_judge(plan, log, agent, plan_signed, judge)
    if agent.kind == "model":
        problems += _prompts(plan, data, agent, entries)
    elif agent.kind == "coin-flip":
        problems += _coin_flip(plan, agent, entries)
    return problems, notes


def _coin_flip(plan: Plan, agent: Agent, entries: Sequence[DecisionRecord]) -> list[str]:
    problems = []
    expected_hash = hash_prompt(f"coin-flip|{plan.coin_flip_seed}")
    for index, entry in enumerate(entries):
        slot = plan.slot_of(entry.decision_instant)
        if slot is None:
            continue
        flip = hashlib.sha256(f"{plan.coin_flip_seed}:{slot}".encode()).digest()[0] & 1
        if entry.target_weight != Decimal(flip) or entry.prompt_hash != expected_hash:
            problems.append(
                f"{agent.id}: decision {index} does not match the seeded coin-flip for slot {slot}"
            )
    return problems


def _read_calls(path: Path, agent: Agent) -> tuple[list[dict[str, Any]], list[str]]:
    if not path.exists():
        return [], [f"{agent.id}: calls.jsonl is missing"]
    rows, problems = [], []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"{agent.id}: malformed calls.jsonl line {lineno}: {exc}")
            continue
        if not isinstance(parsed, dict) or "event" not in parsed or "slot" not in parsed:
            problems.append(f"{agent.id}: malformed calls.jsonl line {lineno}: missing event/slot")
            continue
        rows.append(parsed)
    return rows, problems


def _prompts(plan: Plan, data: Path, agent: Agent, entries: Sequence[DecisionRecord]) -> list[str]:
    calls, problems = _read_calls(data / agent.id / "calls.jsonl", agent)
    starts: dict[int, dict[str, Any]] = {}
    weights: dict[int, Decimal] = {}
    for row in calls:
        slot = row["slot"]
        if isinstance(slot, bool) or not isinstance(slot, int):
            problems.append(f"{agent.id}: malformed calls.jsonl slot {slot!r}")
            continue
        if row["event"] == "start":
            if slot in starts:
                problems.append(f"{agent.id}: duplicate start event in calls.jsonl for slot {slot}")
            starts.setdefault(slot, row)
        elif row["event"] == "attempt" and row.get("weight") is not None:
            if slot in weights:
                problems.append(f"{agent.id}: duplicate answer in calls.jsonl for slot {slot}")
            try:
                weights.setdefault(slot, Decimal(str(row["weight"])))
            except InvalidOperation:
                problems.append(f"{agent.id}: malformed attempt weight in slot {slot}")
    for index, entry in enumerate(entries):
        slot = plan.slot_of(entry.decision_instant)
        start = starts.get(slot) if slot is not None else None
        prompt = start.get("prompt") if start is not None else None
        if (
            start is None
            or not isinstance(prompt, str)
            or start.get("prompt_hash") != entry.prompt_hash
            or hashlib.sha256(prompt.encode()).hexdigest() != entry.prompt_hash
        ):
            problems.append(
                f"{agent.id}: decision {index} has no saved prompt that matches its prompt_hash"
            )
        elif start.get("requested_model") != agent.model:
            problems.append(
                f"{agent.id}: decision {index} requested_model {start.get('requested_model')!r} "
                f"does not match {agent.model!r}"
            )
        saved_weight = weights.get(slot) if slot is not None else None
        if saved_weight is None or saved_weight != entry.target_weight:
            problems.append(
                f"{agent.id}: decision {index} saved attempt weight {saved_weight} "
                f"does not match decision weight {entry.target_weight}"
            )
    return problems

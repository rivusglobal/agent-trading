"""The recorder: one run makes one decision per agent and time-stamps each at once.

Per agent and slot the state lives in two append-only files, so a run that stops anywhere can be
continued and a slot is never asked twice:

- ``<agent>/decisions.jsonl`` and its stamp file: the hash-chained log and its signed stamps.
- ``<agent>/calls.jsonl``: the exact prompt, every raw answer, the names that came back, the cost.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from rivus.adapters.local.judge_cli import MADE_UP_MODEL_ID
from rivus.adapters.local.rfc3161 import (
    default_stamp_path,
    extract_token,
    stamp_decision_log,
    submit_timestamp,
    verify_timestamp,
)
from rivus.core.contracts.decision_log_anchor import (
    AnchorEnvelope,
    parse_anchor_file_bytes,
    serialize_anchor_envelope,
)
from rivus.core.market_data.client import Bar
from rivus_sdk.local import AgentDecision, AppendOnlyDecisionLog, hash_prompt
from scoreboard.ask import (
    Post,
    ask,
    call_ceiling_usd,
    fetch_closed_bars,
    http_post,
    render_prompt,
    scrub,
)
from scoreboard.plan import Agent, Plan, PlanChangedError, PlanError

MAX_ATTEMPTS = 2
STAMP_ATTEMPTS = 3
_BARS_ERRORS = (OSError, RuntimeError, ValueError, http.client.HTTPException)
_STAMP_ERRORS = (OSError, RuntimeError, ValueError, http.client.HTTPException)
_AGENT_ERRORS = (
    ArithmeticError,
    AssertionError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
    http.client.HTTPException,
)


@dataclass(frozen=True)
class _RunSlot:
    slot: int
    bars: list[Bar]
    bars_error: str | None
    gate_open: bool


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def stamp_log(log: Path) -> datetime:
    return stamp_decision_log(log)[1]


def stamp_digest(digest: str, stamps: Path) -> datetime:
    token = extract_token(submit_timestamp(digest))
    signed_at = verify_timestamp(digest, token)
    with stamps.open("ab") as handle:
        handle.write((serialize_anchor_envelope(AnchorEnvelope(digest, token, 0)) + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())
    return signed_at


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        handle.write((json.dumps(row, sort_keys=True) + "\n").encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())


@dataclass
class Services:
    """Everything a run takes from outside: tests replace these, a real run uses the defaults."""

    clock: Callable[[], datetime] = now_utc
    sleep: Callable[[float], None] = time.sleep
    fetch_bars: Callable[[Plan, datetime], list[Bar]] = fetch_closed_bars
    post: Post = http_post
    stamp_log: Callable[[Path], datetime] = stamp_log
    stamp_digest: Callable[[str, Path], datetime] = stamp_digest
    verify: Callable[[str, bytes], datetime] = verify_timestamp


class Recorder:
    def __init__(
        self, plan: Plan, data: Path, services: Services | None = None, api_key: str | None = None
    ) -> None:
        self.plan = plan
        self.data = data
        self.svc = services or Services()
        self.api_key = api_key

    def log_path(self, agent: Agent) -> Path:
        return self.data / agent.id / "decisions.jsonl"

    def calls_path(self, agent: Agent) -> Path:
        return self.data / agent.id / "calls.jsonl"

    @property
    def failures_path(self) -> Path:
        return self.data / "failures.jsonl"

    def spent_usd(self) -> float:
        total = 0.0
        for agent in self.plan.models:
            try:
                calls = read_jsonl(self.calls_path(agent))
            except (OSError, json.JSONDecodeError):
                return math.inf
            for row in calls:
                if not isinstance(row, dict):
                    return math.inf
                raw = row.get("cost_usd", 0.0)
                if (
                    isinstance(raw, bool)
                    or not isinstance(raw, int | float)
                    or not math.isfinite(raw)
                    or raw < 0
                ):
                    return math.inf
                total += float(raw)
        return total

    def wait_until_safe(self) -> None:
        """Never record in the last minutes of a bar: the stamp must land before the next one."""
        bar = self.plan.bar_seconds
        while True:
            remaining = bar - self.svc.clock().timestamp() % bar
            if remaining >= self.plan.wait_margin_seconds:
                return
            self.svc.sleep(remaining + 1)

    def commit_plan(self) -> datetime:
        """Stamp the plan before any decision, and refuse to go on if it has changed since."""
        copy = self.data / "plan.json"
        stamps = default_stamp_path(copy)
        if not stamps.exists():
            if self.plan.start is None:
                raise PlanError("the plan has no start date yet")
            if list(self.data.glob("*/decisions.jsonl")):
                raise PlanError("decisions exist but the plan was never time-stamped")
            self.data.mkdir(parents=True, exist_ok=True)
            signed = self.svc.stamp_digest(self.plan.sha256, stamps)
            copy.write_bytes(self.plan.raw)
            return signed
        stamped = parse_anchor_file_bytes(stamps.read_bytes())
        if (
            len(stamped) != 1
            or stamped[0].digest != self.plan.sha256
            or copy.read_bytes() != self.plan.raw
        ):
            raise PlanChangedError("the plan file is not the one whose hash was time-stamped")
        return self.svc.verify(stamped[0].digest, stamped[0].token)

    def stamp_plan(self) -> list[str]:
        return [self._plan_line(self.commit_plan())]

    def _plan_line(self, signed: datetime) -> str:
        return f"plan {self.plan.sha256} stamped, signed time {signed:%Y-%m-%d %H:%M:%S} UTC"

    def run(self, *, max_run_seconds: float | None = 4500.0) -> list[str]:
        started_wall = time.monotonic()
        self.wait_until_safe()
        now = self.svc.clock()
        slot, reason = self.plan.slot_of(now), self.plan.ready(now)
        if reason is not None or slot is None:
            return [f"nothing to do: {reason}"]
        if self.api_key is None and not self.plan.made_up:
            raise PlanError(f"{self.plan.api_key_env} is not set")
        lines = [self._plan_line(self.commit_plan())]
        bars, bars_error = [], None
        try:
            bars = self.svc.fetch_bars(self.plan, now)
        except _BARS_ERRORS as exc:  # any price failure ends in a listed failure per model
            bars_error = scrub(f"{type(exc).__name__}: {exc}")
        run_slot = _RunSlot(slot, bars, bars_error, self._cap_allows(bars))
        for agent in self.plan.agents:
            if max_run_seconds is not None and time.monotonic() - started_wall >= max_run_seconds:
                lines.append(f"{agent.id}: deferred, run time budget reached")
                continue
            try:
                outcome = self._agent(agent, run_slot)
            except _AGENT_ERRORS as exc:  # one agent's failure must not stop the others
                detail = scrub(f"{type(exc).__name__}: {exc}")
                self._fail(slot, agent, "error", detail)
                outcome = f"FAILED, {detail}"
            lines.append(f"{agent.id}: {outcome}")
        return lines

    def _cap_allows(self, bars: list[Bar]) -> bool:
        """True only if every model could use all its attempts without passing the cap."""
        spent = self.spent_usd()
        if not math.isfinite(spent) or spent < 0:
            return False
        if not bars:
            return spent <= self.plan.cap_usd
        sample = render_prompt(self.plan, bars, None)
        worst = sum(MAX_ATTEMPTS * call_ceiling_usd(self.plan, a, sample) for a in self.plan.models)
        return math.isfinite(worst) and worst > 0 and spent + worst <= self.plan.cap_usd

    def _fail(self, slot: int, agent: Agent, kind: str, detail: str, **extra: object) -> None:
        row = {"at": self.svc.clock().isoformat(), "slot": slot, "agent": agent.id, "kind": kind}
        safe_extra = scrub(extra)
        append_jsonl(self.failures_path, {**row, "detail": scrub(detail)[:300], **safe_extra})

    def _ensure_in_slot(self, slot: int) -> bool:
        """Confirm the clock is in ``slot`` with safe bar margin, waiting only inside ``slot``."""
        now = self.svc.clock()
        if self.plan.slot_of(now) != slot:
            return False
        remaining = self.plan.bar_seconds - now.timestamp() % self.plan.bar_seconds
        if remaining < self.plan.wait_margin_seconds:
            next_safe = now + timedelta(seconds=remaining + 1)
            if self.plan.slot_of(next_safe) != slot:
                return False
            self.wait_until_safe()
            return self.plan.slot_of(self.svc.clock()) == slot
        return True

    def _agent(self, agent: Agent, run: _RunSlot) -> str:
        notes: list[str] = []
        if self._unstamped(agent):
            notes.append("finished an earlier stamp: " + self._stamp(agent, run.slot))
        log = AppendOnlyDecisionLog(self.log_path(agent), clock=self.svc.clock)
        entries = log.read().entries
        if any(self.plan.slot_of(entry.decision_instant) == run.slot for entry in entries):
            return "; ".join([*notes, f"slot {run.slot} already recorded"])
        if not self._ensure_in_slot(run.slot):
            detail = f"slot {run.slot} ended before asking (now {self.svc.clock().isoformat()})"
            self._fail(run.slot, agent, "slot_expired", detail, outcome="no decision recorded")
            return "; ".join([*notes, f"slot {run.slot} expired before asking"])
        last_choice = entries[-1].target_weight if entries else None
        if agent.kind == "model":
            asked = self._ask(agent, run, last_choice)
        else:
            flip = hashlib.sha256(f"{self.plan.coin_flip_seed}:{run.slot}".encode()).digest()[0] & 1
            asked = Decimal(flip), hash_prompt(f"coin-flip|{self.plan.coin_flip_seed}")
        if asked is None:
            return "; ".join([*notes, f"slot {run.slot} missed (listed in failures.jsonl)"])
        weight, prompt_hash = asked
        if not self._ensure_in_slot(run.slot):
            detail = f"slot {run.slot} ended before recording (now {self.svc.clock().isoformat()})"
            if agent.kind == "model":
                self._end(agent, run.slot, "slot_expired", detail, cost=0.0)
            else:
                self._fail(run.slot, agent, "slot_expired", detail, outcome="no decision recorded")
            return "; ".join(
                [*notes, f"slot {run.slot} expired before recording (listed in failures.jsonl)"]
            )
        model_id = MADE_UP_MODEL_ID if self.plan.made_up else (agent.model or agent.kind)
        decision = AgentDecision(
            self.plan.instrument, model_id, prompt_hash, agent.id, None, weight
        )
        record = log.record_forward(decision)
        notes += [
            f"recorded {weight} at {record.recorded_at:%H:%M:%S}",
            self._stamp(agent, run.slot),
        ]
        return "; ".join(notes)

    def _unstamped(self, agent: Agent) -> bool:
        path = self.log_path(agent)
        if not path.exists():
            return False
        entries = AppendOnlyDecisionLog(path).read().entries
        if not entries:
            return False
        head = entries[-1]
        stamps = default_stamp_path(path)
        if not stamps.exists():
            return True
        raw_stamps = stamps.read_bytes()
        if not raw_stamps.strip():
            return True
        anchors = parse_anchor_file_bytes(raw_stamps)
        return max((item.seq for item in anchors), default=-1) < (head.seq or 0)

    def _stamp(self, agent: Agent, slot: int) -> str:
        last = ""
        for attempt in range(STAMP_ATTEMPTS):
            try:
                return f"stamped, signed time {self.svc.stamp_log(self.log_path(agent)):%H:%M:%S}"
            except _STAMP_ERRORS as exc:  # the stamp is a network call; the next run finishes it
                last = scrub(f"{type(exc).__name__}: {exc}")
                if attempt + 1 < STAMP_ATTEMPTS:
                    self.svc.sleep(3)
        self._fail(slot, agent, "stamp_failed", last)
        return "NOT stamped yet (the next run stamps it)"

    def _ask(
        self,
        agent: Agent,
        run: _RunSlot,
        last_choice: Decimal | None,
    ) -> tuple[Decimal, str] | None:
        """The answer to record for this slot, asking the model only if the slot is untried."""
        calls = self.calls_path(agent)
        mine = [row for row in read_jsonl(calls) if row["slot"] == run.slot]
        started = next((row for row in mine if row["event"] == "start"), None)
        saved = next(
            (row for row in mine if row["event"] == "attempt" and row["weight"] is not None), None
        )
        if any(row["event"] == "end" for row in mine):
            return None
        if saved is not None and started is not None:
            return Decimal(saved["weight"]), started["prompt_hash"]
        if started is not None:
            cost = call_ceiling_usd(self.plan, agent, started["prompt"])
            self._end(
                agent, run.slot, "interrupted", "a run stopped before the answer was saved", cost
            )
        elif run.bars_error is not None:
            self._fail(run.slot, agent, "no_prices", run.bars_error, outcome="no decision recorded")
        elif not run.gate_open:
            cap = f"spend would pass ${self.plan.cap_usd:g}"
            self._fail(run.slot, agent, "cap_reached", cap, outcome="no decision recorded")
        else:
            return self._call_twice(
                agent, run.slot, render_prompt(self.plan, run.bars, last_choice)
            )
        return None

    def _call_twice(self, agent: Agent, slot: int, prompt: str) -> tuple[Decimal, str] | None:
        calls, prompt_hash = self.calls_path(agent), hash_prompt(prompt)
        start = {"event": "start", "slot": slot, "at": self.svc.clock().isoformat()}
        append_jsonl(
            calls,
            {**start, "requested_model": agent.model, "prompt": prompt, "prompt_hash": prompt_hash},
        )
        for number in range(1, MAX_ATTEMPTS + 1):
            attempt = ask(self.plan, agent, prompt, self.api_key, self.svc.post)
            row = {
                "event": "attempt",
                "slot": slot,
                "n": number,
                "at": self.svc.clock().isoformat(),
            }
            weight = None if attempt.weight is None else str(attempt.weight)
            append_jsonl(
                calls,
                {
                    **row,
                    "status": attempt.status,
                    "detail": attempt.detail,
                    "weight": weight,
                    "reason": attempt.reason,
                    "cost_usd": attempt.cost_usd,
                    **attempt.event,
                },
            )
            if attempt.weight is not None:
                return attempt.weight, prompt_hash
            last = number == MAX_ATTEMPTS
            outcome = "no decision recorded" if last else "retrying once"
            self._fail(slot, agent, attempt.status, attempt.detail, attempt=number, outcome=outcome)
            if not last:
                self.svc.sleep(2)
        append_jsonl(calls, {"event": "end", "slot": slot, "outcome": "failed"})
        return None

    def _end(
        self, agent: Agent, slot: int, kind: str, detail: str, cost: float = 0.0, **extra: object
    ) -> None:
        """Close an untried or interrupted slot as missed: it is never asked again."""
        end = {"event": "end", "slot": slot, "outcome": "failed", "reason": kind, "cost_usd": cost}
        append_jsonl(self.calls_path(agent), end)
        self._fail(slot, agent, kind, detail, outcome="no decision recorded", **extra)

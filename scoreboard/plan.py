"""The plan: one file, fixed before the start, whose SHA-256 is time-stamped before any decision.

Standard library only, so the schedule's first step can read it without installing anything.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PLAN_FILE = Path(__file__).with_name("plan.json")
BAR_SECONDS = {"5m": 300, "15m": 900, "1h": 3600}
_AGENT_ID = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class PlanError(Exception):
    """The plan is unusable, or is not the plan that was stamped."""


class PlanChangedError(PlanError):
    """The plan file differs from the one whose hash was time-stamped."""


@dataclass(frozen=True)
class Agent:
    id: str
    kind: str
    model: str | None = None
    usd_per_mtok_in: float = 0.0
    usd_per_mtok_out: float = 0.0


@dataclass(frozen=True)
class Plan:
    raw: bytes
    sha256: str
    agents: tuple[Agent, ...]
    start: datetime | None
    end: datetime | None
    title: str
    made_up: bool
    instrument: str
    slot_seconds: int
    bar: str
    history_bars: int
    fee_bps: float
    slippage_bps: float
    capital: str
    wait_margin_seconds: int
    endpoint: str
    api_key_env: str
    call_timeout_seconds: float
    reasoning: dict[str, Any] | None
    request: dict[str, Any]
    cap_usd: float
    coin_flip_seed: str
    prompt_template: str
    last_choice_none: str
    last_choice_some: str

    @property
    def bar_seconds(self) -> int:
        return BAR_SECONDS[self.bar]

    @property
    def models(self) -> tuple[Agent, ...]:
        return tuple(agent for agent in self.agents if agent.kind == "model")

    @property
    def total_slots(self) -> int:
        if self.start is None or self.end is None:
            raise PlanError("the plan has no start and end yet")
        return int((self.end - self.start).total_seconds()) // self.slot_seconds

    def slot_of(self, when: datetime) -> int | None:
        """The slot ``when`` falls in, or ``None`` outside the test."""
        if self.start is None or self.end is None or not self.start <= when < self.end:
            return None
        return int((when - self.start).total_seconds()) // self.slot_seconds

    def closed_slots(self, now: datetime) -> int:
        """How many slots have ended by ``now``: the ones a decision was due in."""
        if self.start is None or now <= self.start:
            return 0
        return min(self.total_slots, int((now - self.start).total_seconds()) // self.slot_seconds)

    def ready(self, now: datetime) -> str | None:
        """``None`` when a run may go ahead now, else the reason it may not."""
        if self.start is None or self.end is None:
            return "the plan has no start date yet"
        if not self.start <= now < self.end:
            return f"the test runs from {self.start.isoformat()} to {self.end.isoformat()}"
        return None


def _instant(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"{value!r} needs a time zone")
    return parsed.astimezone(timezone.utc)


def _positive_finite(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )


def parse_plan(raw: bytes) -> Plan:
    try:
        data = json.loads(raw)
        data.update(start=_instant(data["start"]), end=_instant(data["end"]))
        data["agents"] = tuple(Agent(**row) for row in data["agents"])
        names = [f.name for f in fields(Plan) if f.name not in ("raw", "sha256")]
        plan = Plan(raw, hashlib.sha256(raw).hexdigest(), **{name: data[name] for name in names})
    except (KeyError, TypeError, ValueError) as exc:
        raise PlanError(f"the plan is malformed: {type(exc).__name__}: {exc}") from exc
    ids = [agent.id for agent in plan.agents]
    if (
        plan.bar not in BAR_SECONDS
        or isinstance(plan.slot_seconds, bool)
        or plan.slot_seconds <= 0
        or plan.slot_seconds % plan.bar_seconds
    ):
        raise PlanError("bar must be 5m, 15m or 1h and a slot a positive whole number of bars")
    if (
        isinstance(plan.wait_margin_seconds, bool)
        or not isinstance(plan.wait_margin_seconds, int)
        or not 0 <= plan.wait_margin_seconds < plan.bar_seconds
    ):
        raise PlanError("wait_margin_seconds must be at least 0 and less than bar_seconds")
    if (
        len(set(ids)) != len(ids)
        or not plan.models
        or {a.kind for a in plan.agents} - {"model", "coin-flip"}
    ):
        raise PlanError("agent ids must be unique, kinds model or coin-flip, with one model")
    if any(not _AGENT_ID.fullmatch(aid) or ".." in aid for aid in ids):
        raise PlanError("agent ids must match ^[a-z0-9][a-z0-9._-]*$ without '..'")
    if any(
        not a.model
        or not _positive_finite(a.usd_per_mtok_in)
        or not _positive_finite(a.usd_per_mtok_out)
        for a in plan.models
    ):
        raise PlanError("each model agent needs a model name and positive finite token pricing")
    max_tokens = plan.request.get("max_tokens") if isinstance(plan.request, dict) else None
    if (
        not _positive_finite(plan.cap_usd)
        or isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or max_tokens <= 0
    ):
        raise PlanError("cap_usd must be positive finite and request.max_tokens a positive integer")
    if (plan.start is None) != (plan.end is None):
        raise PlanError("start and end are both set or both null")
    if plan.start and plan.end:
        span = (plan.end - plan.start).total_seconds()
        if plan.start.timestamp() % plan.slot_seconds or span <= 0 or span % plan.slot_seconds:
            raise PlanError("start must sit on a slot boundary and end a whole number of slots on")
    return plan


def load_plan(path: Path = PLAN_FILE) -> Plan:
    return parse_plan(path.read_bytes())

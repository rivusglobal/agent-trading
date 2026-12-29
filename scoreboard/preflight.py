"""Run before the plan is sealed: ask every model about a few recent slots with the real prompt.

Prints each answer, whether it could be read, the tokens and the cost, and projects the whole test.
It writes nothing into the data folder, makes one call per model and slot, and needs the key.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from rivus.core.market_data.client import Bar
from scoreboard.ask import Post, ask, fetch_closed_bars, http_post, render_prompt
from scoreboard.plan import Plan, PlanError

BUDGET_FOR_DEFAULTS_USD = 80.0
THIRTY_DAYS_SECONDS = 30 * 86400


@dataclass(frozen=True)
class PreflightServices:
    post: Post = http_post
    fetch_bars: Callable[[Plan, datetime], list[Bar]] = fetch_closed_bars


def preflight(
    plan: Plan,
    api_key: str | None,
    slots: int,
    now: datetime,
    services: PreflightServices | None = None,
) -> list[str]:
    svc = services or PreflightServices()
    if slots < 1:
        raise PlanError("slots must be at least 1")
    if api_key is None and not plan.made_up:
        raise PlanError(f"{plan.api_key_env} is not set")
    step = timedelta(seconds=plan.slot_seconds)
    stamp = int(now.timestamp()) // plan.slot_seconds * plan.slot_seconds
    as_of = [
        datetime.fromtimestamp(stamp, timezone.utc) - step * k for k in range(slots - 1, -1, -1)
    ]
    bars = {when: svc.fetch_bars(plan, when) for when in as_of}
    total = plan.total_slots if plan.start else THIRTY_DAYS_SECONDS // plan.slot_seconds
    setting = "the model's default" if plan.reasoning is None else f"reasoning {plan.reasoning}"
    lines = [f"{slots} recent slots, {setting}, max_tokens {plan.request['max_tokens']}", ""]
    projected, problems = 0.0, []
    for agent in plan.models:
        costs, peak = [], 0
        last_choice: Decimal | None = None
        for when in as_of:
            attempt = ask(
                plan, agent, render_prompt(plan, bars[when], last_choice), api_key, svc.post
            )
            usage = attempt.event.get("usage") or {}
            tokens_out = int(usage.get("completion_tokens") or 0)
            peak = max(peak, tokens_out)
            costs.append(attempt.cost_usd)
            cut = attempt.event.get("finish_reason") == "length"
            said = (
                f"read {attempt.weight}"
                if attempt.weight is not None
                else f"NOT READ ({attempt.detail})"
            )
            finish = attempt.event.get("finish_reason")
            lines.append(
                f"{agent.id} as of {when:%Y-%m-%d %H:%M}: {said}; in {usage.get('prompt_tokens')} "
                f"out {tokens_out} tokens; ${attempt.cost_usd:.4f}; finish {finish}; "
                f"reason: {attempt.reason or '-'}"
            )
            if attempt.weight is None or cut:
                problems.append(f"{agent.id} as of {when:%H:%M}: {attempt.detail or 'cut off'}")
            last_choice = attempt.weight if attempt.weight is not None else last_choice
        mean = sum(costs) / len(costs)
        projected += mean * total
        if peak * 2 > plan.request["max_tokens"]:
            problems.append(f"{agent.id}: peak output {peak} tokens is over half of max_tokens")
        lines.append(
            f"  -> {agent.id}: mean ${mean:.4f} per call, ${mean * total:.2f} for {total} slots"
        )
    lines += ["", f"Projected, one call per slot: ${projected:.2f} for {total} slots", *problems]
    if plan.reasoning is None:
        fits = projected <= BUDGET_FOR_DEFAULTS_USD
        lines.append(
            f"Defaults fit under ${BUDGET_FOR_DEFAULTS_USD:g}: keep reasoning null."
            if fits
            else f"Defaults do not fit under ${BUDGET_FOR_DEFAULTS_USD:g}: set reasoning to "
            '{"effort": "low"} for all models.'
        )
    return lines

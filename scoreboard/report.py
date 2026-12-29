"""The scoreboard: every agent in the plan, scored by ``rivus-judge --json``, losers included."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from rivus.adapters.local.rfc3161 import default_stamp_path
from rivus.core.contracts.decision_log_anchor import parse_anchor_file_bytes
from rivus_sdk.local import AppendOnlyDecisionLog
from scoreboard.ask import scrub
from scoreboard.plan import Agent, Plan
from scoreboard.recorder import Recorder, read_jsonl

MIN_CHANGES = 30
Judge = Callable[[Plan, Path, Agent, datetime], dict[str, Any]]
_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_CONTROL_BIDI = re.compile(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def judge_command(plan: Plan, log: Path, *extra: str, verify: bool = False) -> list[str]:
    command = [sys.executable, "-m", "rivus.adapters.local.judge_cli"]
    command += ["verify", str(log)] if verify else [str(log)]
    return [*command, "--bar", plan.bar, *extra, "--json"]


def run_judge_json(command: list[str]) -> dict[str, Any]:
    done = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
    try:
        result: dict[str, Any] = json.loads(done.stdout)
    except json.JSONDecodeError:
        result = {
            "ok": False,
            "error": {"code": "NO_OUTPUT", "message": scrub(done.stderr[-200:])},
        }
    return result


def run_judge(
    plan: Plan, data: Path, agent: Agent, until: datetime | None = None
) -> dict[str, Any]:
    chart = data / "judge" / f"{agent.id}.svg"
    chart.parent.mkdir(parents=True, exist_ok=True)
    costs = ["--fee-bps", str(plan.fee_bps), "--slippage-bps", str(plan.slippage_bps)]
    costs += ["--capital", plan.capital, "--chart", str(chart)]
    if until is not None:
        costs += ["--until", until.isoformat()]
    return run_judge_json(judge_command(plan, data / agent.id / "decisions.jsonl", *costs))


def _verdict(result: dict[str, Any] | None, extra: str = "") -> str:
    if result is None:
        return "no decision recorded yet"
    if not result["ok"]:
        code = re.sub(r"[^A-Za-z0-9_-]", "", str(result["error"]["code"]))[:40] or "ERROR"
        message = _quote(str(result["error"]["message"]), limit=120)
        return f"not scored: {code}, {message}"
    notes = []
    if not result["enough_trades"]:
        changes = result["counted_changes"]
        notes.append(f"inconclusive: {changes} position changes, the judge needs {MIN_CHANGES}")
    if not result["time_verified"]:
        notes.append("not fully time-proven")
    if extra:
        notes.append(extra)
    return "; ".join(notes) or "scored, time-proven"


def _return(result: dict[str, Any] | None) -> float | None:
    return result["agent_return"] if result is not None and result["ok"] else None


def _rank(row: tuple[Agent, int, int, dict[str, Any] | None]) -> float:
    value = _return(row[3])
    return 1e9 if value is None else -value


def _pct(value: float) -> str:
    return f"{value * 100:+.2f}%"


def _quote(text: str, limit: int = 300) -> str:
    """Inert Markdown: strips ANSI/control/bidi, truncates before escaping, neutralizes URLs."""
    cleaned = " ".join(_CONTROL_BIDI.sub(" ", _ANSI.sub("", text)).split())[:limit]
    escaped = re.sub(r"([\\`*_\[\]()<>|!~#&])", r"\\\1", cleaned)
    escaped = re.sub(r"(?i)\b(https?)://", r"\1\\://", escaped)
    return re.sub(r"(?i)\b(www)\.", r"\1\\.", escaped)


def _window(result: dict[str, Any], cutoff: datetime) -> tuple[str, str]:
    return str(result["start"]), str(result.get("end") or cutoff.isoformat())


def _chart(plan: Plan, bars: list[tuple[str, float | None]]) -> str:
    values = [v * 100 for _, v in bars if v is not None]
    low, high = min([0.0, *values]), max([0.0, *values])
    left, width, height = 190, 520, 80 + 28 * len(bars)

    def x(value: float) -> float:
        return left + (value - low) / ((high - low) or 1.0) * width

    banner = "SAMPLE: THESE DECISIONS ARE MADE UP" if plan.made_up else ""
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{left + width + 150}" height="{height}" '
        'font-family="sans-serif" font-size="13"><rect width="100%" height="100%" fill="white"/>',
        f'<text x="10" y="24" font-size="15">{escape(plan.title)}</text>',
        f'<text x="10" y="44" fill="#a00">{escape(banner)}</text>',
        f'<text x="10" y="62">Return after costs, {plan.bar} bars, fee {plan.fee_bps / 100:g}%, '
        f"slippage {plan.slippage_bps / 100:g}%</text>",
        f'<line x1="{x(0.0):.1f}" y1="70" x2="{x(0.0):.1f}" y2="{height - 6}" stroke="#444"/>',
    ]
    for index, (name, value) in enumerate(bars):
        top = 76 + 28 * index
        out.append(f'<text x="10" y="{top + 17}">{escape(name)}</text>')
        if value is None:
            out.append(f'<text x="{left}" y="{top + 17}" fill="#666">not scored</text>')
            continue
        edges = sorted((x(0.0), x(value * 100)))
        out.append(
            f'<rect x="{edges[0]:.1f}" y="{top + 3}" width="{max(edges[1] - edges[0], 1):.1f}" '
            f'height="18" fill="{"#2a7" if value >= 0 else "#c33"}"/>'
            f'<text x="{left + width + 10}" y="{top + 17}">{value * 100:+.2f}%</text>'
        )
    return "\n".join([*out, "</svg>"]) + "\n"


def build(
    plan: Plan,
    data: Path,
    now: datetime,
    judge: Judge = run_judge,
    recorder: Recorder | None = None,
) -> tuple[str, str]:
    """The Markdown table and the SVG chart for everything recorded so far."""
    recorder = recorder or Recorder(plan, data)
    cutoff = min(now, plan.end) if plan.end is not None else now
    scored: list[tuple[Agent, int, int, dict[str, Any] | None]] = []
    for agent in plan.agents:
        entries = AppendOnlyDecisionLog(data / agent.id / "decisions.jsonl").read().entries
        slots = {plan.slot_of(entry.decision_instant) for entry in entries}
        missed = sum(1 for slot in range(plan.closed_slots(now)) if slot not in slots)
        result = judge(plan, data, agent, cutoff) if entries else None
        scored.append((agent, len(entries), missed, result))
    scored.sort(key=_rank)
    results = [(row[0], row[3]) for row in scored if _return(row[3]) is not None]
    ref_window: tuple[str, str] | None = None
    hold: dict[str, Any] | None = None
    if results:
        counts = Counter(_window(r, cutoff) for _, r in results if r is not None)
        ref_window = min(counts, key=lambda w: (-counts[w], w[0], w[1]))
        _, hold = next(
            (a, r) for a, r in results if r is not None and _window(r, cutoff) == ref_window
        )
    table, bars, mismatched = [], [], []
    for agent, decisions, missed, result in scored:
        cells = ["n/a"] * 4
        window_note = ""
        if result is not None and result["ok"]:
            proven = f"{result['decisions_proven_before_bar']} of {result['decisions_scored']}"
            cells = [
                _pct(result["agent_return"]),
                _pct(-result["agent_max_drawdown"]),
                str(result["counted_changes"]),
                proven,
            ]
            win = _window(result, cutoff)
            if ref_window is not None and win != ref_window:
                window_note = f"different window: {win[0][:16]} to {win[1][:16]}"
                mismatched.append(f"{agent.id} ({win[0][:16]} to {win[1][:16]} UTC)")
        table.append(
            f"| {agent.id} | {agent.model or 'baseline: coin flip'} | {decisions} | "
            f"{missed} | {' | '.join(cells)} | {_verdict(result, window_note)} |"
        )
        bars.append((agent.id, _return(result)))
    if hold is not None and ref_window is not None:
        period = f"{ref_window[0][:16]} to {ref_window[1][:16]} UTC"
        table.append(
            f"| buy-and-hold | rivus-judge, {period} | n/a | n/a | "
            f"{_pct(hold['buy_and_hold_return'])} | {_pct(-hold['buy_and_hold_max_drawdown'])} | "
            f"{hold['buy_and_hold_trades']} | n/a | the judge's own buy-and-hold |"
        )
        bars.append(("buy-and-hold", hold["buy_and_hold_return"]))
    signed = "not time-stamped yet."
    if default_stamp_path(data / "plan.json").exists():
        (stamp,) = parse_anchor_file_bytes(default_stamp_path(data / "plan.json").read_bytes())
        at = recorder.svc.verify(stamp.digest, stamp.token)
        signed = f"signed by the time authority at {at:%Y-%m-%d %H:%M:%S} UTC."
    reasons = []
    for agent in plan.models:
        said = [
            r for r in read_jsonl(data / agent.id / "calls.jsonl") if r.get("weight") is not None
        ]
        if said:
            reason = _quote(str(said[-1]["reason"]), limit=300) or "no reason given"
            last = said[-1]
            reasons.append(
                f"- **{agent.id}** chose {last['weight']} at {last['at'][:16]} UTC: {reason}"
            )
    failures = read_jsonl(data / "failures.jsonl")
    fail_rows = [
        f"| {f['at'][:19]} | {f['slot']} | {f['agent']} | {f['kind']} | {f.get('outcome', '')} | "
        f"{_quote(str(f['detail']), limit=120)} |"
        for f in failures
    ]
    banner = ["**SAMPLE: THESE DECISIONS ARE MADE UP. Nothing here was decided by a model.**", ""]
    mismatch_note = (
        [f"Agents scored on a different window from buy-and-hold: {', '.join(mismatched)}.", ""]
        if mismatched
        else []
    )
    text = [
        f"# {plan.title}",
        "",
        *(banner if plan.made_up else []),
        f"Updated {now:%Y-%m-%d %H:%M} UTC (cutoff {cutoff:%Y-%m-%d %H:%M} UTC). Decisions due so "
        f"far: {plan.closed_slots(now)} of {plan.total_slots if plan.start else 0} slots.",
        f"Plan SHA-256 `{plan.sha256}`, {signed}",
        f"Spent on model calls: ${recorder.spent_usd():.4f} of the ${plan.cap_usd:g} cap.",
        "",
        "| Agent | Model | Decisions | Missed | Return after costs | Largest drop | "
        "Position changes | Proven in time | Verdict |",
        "|---|---|---|---|---|---|---|---|---|",
        *table,
        "",
        *mismatch_note,
        f"Return and drop are after a {plan.fee_bps / 100:g}% fee and {plan.slippage_bps / 100:g}% "
        f"slippage on every trade, on {plan.bar} bars, from each agent's own first decision. "
        f"Position changes are moves of 25% of the account or more; fewer than {MIN_CHANGES} is "
        "called inconclusive by the judge. Proven in time counts decisions covered by a signed "
        "time stamp from before the bar that scores them opened, out of those scored so far. "
        "Missed is the number of finished slots with no decision.",
        "",
        "![return after costs](scoreboard.svg)",
        "",
        "## Latest reason from each model",
        "",
        "Words written by the models, shown as plain text.",
        "",
        *(reasons or ["None yet."]),
        "",
        "## Failures (every one, none hidden)",
        "",
        *(
            [
                "| Time (UTC) | Slot | Agent | Kind | Outcome | Detail |",
                "|---|---|---|---|---|---|",
                *fail_rows,
            ]
            if failures
            else ["None so far."]
        ),
        "",
    ]
    return "\n".join(text), _chart(plan, bars)

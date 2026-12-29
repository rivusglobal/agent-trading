"""Run the live scoreboard (see scoreboard/README.md).

ready: exit 0 if a run may go ahead. preflight: before sealing the plan, ask each model about
recent slots and write nothing. stamp-plan: time-stamp the plan. run: one decision per agent.
score: write scoreboard.md and .svg. check: audit a data folder (needs the network).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from scoreboard.plan import PLAN_FILE, PlanError, load_plan

COMMANDS = ("ready", "preflight", "stamp-plan", "run", "score", "check")


def say(lines: Sequence[str]) -> None:
    sys.stdout.write("\n".join(lines) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scoreboard", description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--plan", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--slots", type=int, default=3, help="preflight: recent slots to ask about")
    parser.add_argument(
        "--allow-made-up", action="store_true", help="check: allow plans marked made_up"
    )
    args = parser.parse_args(argv)
    now = datetime.now(timezone.utc)
    try:
        if args.command == "check":
            from scoreboard.check import AuditOptions, audit

            problems, notes = audit(
                args.data,
                now,
                options=AuditOptions(
                    expected_plan=args.plan,
                    allow_made_up=args.allow_made_up,
                ),
            )
            say([*notes, *(f"PROBLEM: {item}" for item in problems)])
            return 1 if problems else 0
        plan = load_plan(args.plan or PLAN_FILE)
        if args.command == "ready":
            reason = plan.ready(now)
            say(["ready" if reason is None else f"not ready: {reason}"])
            return 0 if reason is None else 1
        from scoreboard.recorder import Recorder

        key = os.environ.get(plan.api_key_env)
        if args.command == "preflight":
            from scoreboard.preflight import preflight

            say(preflight(plan, key, args.slots, now))
        elif args.command == "score":
            from scoreboard.report import build

            text, chart = build(plan, args.data, now, recorder=Recorder(plan, args.data))
            (args.data / "scoreboard.md").write_text(text, encoding="utf-8")
            (args.data / "scoreboard.svg").write_text(chart, encoding="utf-8")
            say([text])
        else:
            recorder = Recorder(plan, args.data, api_key=key)
            say(recorder.stamp_plan() if args.command == "stamp-plan" else recorder.run())
    except PlanError as exc:
        say([f"stopped: {exc}"])
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

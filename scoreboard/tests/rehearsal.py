"""A full rehearsal with fake models: real prices, real time authority, no paid call.

    python -m scoreboard.tests.rehearsal --out /tmp/rehearsal

It starts a fake local endpoint, writes a plan with three fake models, a coin flip, 5-minute bars
and 5-minute slots, runs the recorder once per slot, waits for the last scoring bar to close and
scores every log. Every name is made up (``fake-model-1``) and every log is labelled
``made-up-sample``. It needs the network (Binance.US prices, DigiCert time stamps).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from scoreboard.check import AuditOptions, audit
from scoreboard.plan import PLAN_FILE, parse_plan
from scoreboard.recorder import Recorder
from scoreboard.report import build
from scoreboard.tests.fake_endpoint import FakeEndpoint

SLOT_SECONDS = 300
RUN_OFFSET_SECONDS = 10


def say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def sleep_until(when: datetime) -> None:
    pause = (when - datetime.now(timezone.utc)).total_seconds()
    if pause > 0:
        time.sleep(pause)


def rehearsal_plan(url: str, start: datetime, slots: int) -> bytes:
    plan = json.loads(PLAN_FILE.read_text(encoding="utf-8"))
    fakes = [
        {
            "id": f"fake-model-{n}",
            "kind": "model",
            "model": f"fake/fake-model-{n}",
            "usd_per_mtok_in": 1.0,
            "usd_per_mtok_out": 2.0,
        }
        for n in (1, 2, 3)
    ]
    plan.update(
        title="REHEARSAL, MADE UP: three fake models and a coin flip, 5-minute slots",
        made_up=True,
        start=start.isoformat(),
        end=(start + timedelta(seconds=slots * SLOT_SECONDS)).isoformat(),
        slot_seconds=SLOT_SECONDS,
        bar="5m",
        wait_margin_seconds=30,
        endpoint=url,
        call_timeout_seconds=30,
        agents=[*fakes, {"id": "coin-flip", "kind": "coin-flip"}],
    )
    return (json.dumps(plan, indent=2) + "\n").encode()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--slots", type=int, default=2)
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    stamp = (int(now.timestamp()) // SLOT_SECONDS + 1) * SLOT_SECONDS
    first = datetime.fromtimestamp(stamp, timezone.utc)
    if (first - now).total_seconds() < 60:
        first += timedelta(seconds=SLOT_SECONDS)
    with FakeEndpoint() as endpoint:
        plan = parse_plan(rehearsal_plan(endpoint.url, first, args.slots))
        recorder = Recorder(plan, args.out)
        say(f"rehearsal plan: start {first.isoformat()}, {args.slots} slots, fake endpoint")
        for slot in range(args.slots):
            sleep_until(first + timedelta(seconds=slot * SLOT_SECONDS + RUN_OFFSET_SECONDS))
            say(f"--- run {slot + 1} of {args.slots} at {datetime.now(timezone.utc):%H:%M:%S} UTC")
            for line in recorder.run():
                say(line)
        say(f"fake endpoint answered {len(endpoint.calls)} calls")
    sleep_until(first + timedelta(seconds=(args.slots + 1) * SLOT_SECONDS + RUN_OFFSET_SECONDS))
    now = datetime.now(timezone.utc)
    text, chart = build(plan, args.out, now, recorder=recorder)
    (args.out / "scoreboard.md").write_text(text, encoding="utf-8")
    (args.out / "scoreboard.svg").write_text(chart, encoding="utf-8")
    say(text)
    problems, notes = audit(args.out, now, options=AuditOptions(allow_made_up=True))
    for line in [*notes, *(f"PROBLEM: {item}" for item in problems)]:
        say(line)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

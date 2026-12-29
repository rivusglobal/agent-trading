"""Shared test doubles: a clock that only moves when told, a fake time authority, fake prices.

Synthetic prices and a made-up authority are for these tests only. The rehearsal uses real ones.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from rivus.adapters.local.rfc3161 import default_stamp_path
from rivus.core.contracts.decision_log_anchor import (
    AnchorEnvelope,
    AnchorError,
    serialize_anchor_envelope,
)
from rivus.core.market_data.client import Bar
from rivus_sdk.local import AppendOnlyDecisionLog
from scoreboard.plan import PLAN_FILE, Plan, parse_plan
from scoreboard.recorder import Recorder, Services
from scoreboard.tests.fake_endpoint import default_answer

START = datetime(2027, 1, 4, tzinfo=timezone.utc)
END = START + timedelta(days=30)
Answer = Callable[[str, str, int], tuple[int, bytes]]


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now
        self.slept: list[float] = []

    def __call__(self) -> datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += timedelta(seconds=seconds)

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


class Authority:
    """Signs nothing: it remembers the time each digest was shown to it."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.seen: dict[str, datetime] = {}
        self.fail_for: set[str] = set()
        self.crash_for: set[str] = set()

    def _sign(self, digest: str, seq: int, stamps: Path) -> datetime:
        self.seen.setdefault(digest, self.clock())
        signed = self.seen[digest]
        self.clock.advance(seconds=1)
        envelope = AnchorEnvelope(digest=digest, token=b"token", seq=seq)
        with stamps.open("a", encoding="utf-8") as handle:
            handle.write(serialize_anchor_envelope(envelope) + "\n")
        return signed

    def stamp_log(self, log: Path) -> datetime:
        if log.parent.name in self.crash_for:
            raise KeyboardInterrupt("the run was killed")
        if log.parent.name in self.fail_for:
            raise ConnectionError("the time authority is down")
        head = AppendOnlyDecisionLog(log).read().entries[-1]
        assert head.entry_hash is not None and head.seq is not None
        return self._sign(head.entry_hash, head.seq, default_stamp_path(log))

    def stamp_digest(self, digest: str, stamps: Path) -> datetime:
        return self._sign(digest, 0, stamps)

    def verify(self, digest: str, token: bytes) -> datetime:
        if digest not in self.seen:
            raise AnchorError("not signed by this authority")
        return self.seen[digest]


def make_bars(plan: Plan, now: datetime) -> list[Bar]:
    step = timedelta(seconds=plan.bar_seconds)
    boundary = datetime.fromtimestamp(
        int(now.timestamp()) // plan.bar_seconds * plan.bar_seconds, timezone.utc
    )
    return [
        Bar(
            plan.instrument,
            boundary - step * (plan.history_bars - i),
            100.0 + i,
            101.0 + i,
            99.0,
            100.5 + i,
            5.0,
        )
        for i in range(plan.history_bars)
    ]


def make_plan(**changes: object) -> Plan:
    data = json.loads(PLAN_FILE.read_text(encoding="utf-8"))
    data.update(start=START.isoformat(), end=END.isoformat(), endpoint="http://fake/v1")
    data.update(changes)
    return parse_plan(json.dumps(data, indent=2).encode())


class World:
    def __init__(self, tmp_path: Path, plan: Plan | None = None) -> None:
        self.plan = plan or make_plan()
        self.data = tmp_path / "data"
        self.clock = Clock(START + timedelta(hours=12, minutes=17))
        self.authority = Authority(self.clock)
        self.answer: Answer = default_answer
        self.calls: list[tuple[str, str]] = []
        self.requests: list[dict[str, object]] = []
        self.bars_error: Exception | None = None

    def _post(
        self, url: str, headers: dict[str, str], body: bytes, timeout: float
    ) -> tuple[int, bytes]:
        request = json.loads(body)
        self.requests.append(request)
        model, prompt = request["model"], request["messages"][0]["content"]
        self.calls.append((model, prompt))
        return self.answer(model, prompt, len(self.calls))

    def _bars(self, plan: Plan, now: datetime) -> list[Bar]:
        if self.bars_error is not None:
            raise self.bars_error
        return make_bars(plan, now)

    def recorder(self, plan: Plan | None = None) -> Recorder:
        services = Services(
            clock=self.clock,
            sleep=self.clock.sleep,
            fetch_bars=self._bars,
            post=self._post,
            stamp_log=self.authority.stamp_log,
            stamp_digest=self.authority.stamp_digest,
            verify=self.authority.verify,
        )
        return Recorder(plan or self.plan, self.data, services, api_key="test-key")

    def lines(self, agent: str) -> list[dict[str, object]]:
        path = self.data / agent / "decisions.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def failures(self) -> list[dict[str, object]]:
        path = self.data / "failures.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)

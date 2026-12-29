#!/usr/bin/env python3
"""Demo 01: Append-Only DecisionLog + Strict AS_OF Causal Replay.

"Agents propose. Deterministic code judges."
"Don't backtest the oracle. Backtest what it writes."

This offline demo requires zero API keys and zero network access. It proves:
1. Forward-recorded agent decisions serialize to an append-only JSONL file with
   exact Decimal target weights, UTC instants, model_id, prompt_hash, and provenance.
2. Strict AS_OF visibility:
   - A forward-recorded row is visible from its recorded_at, not from its earlier
     decision_instant.
   - Appending strictly future decisions never alters historical scores or intents.
3. Sparse-agent hold semantics (HoldPolicy.HOLD_UNTIL_NEXT_DECISION) allow a daily
   agent to hold positions across hourly bars and replay byte-identically (pinned SHA-256).
4. Fail-loud guardrails:
   - Attempting to forward-record a look-ahead (future-dated) decision fails loudly
     with DecisionLogError.
   - Replaying past max_hold_duration under HoldPolicy.EXPIRE_AFTER_DURATION fails
     loudly with StaleDecisionError.

It prints:

    provenance         : forward_recorded
      2026-01-01T01:00:00+00:00  no decision visible yet
      2026-01-01T02:00:00+00:00  no decision visible yet
      2026-01-01T14:00:00+00:00  long us_equity:AAPL +0.50, short us_equity:MSFT -0.50
      2026-01-02T03:00:00+00:00  long us_equity:NVDA +0.50, short us_equity:AAPL -0.50
    replay_sha256      : 2498b78506fc989d8643888956aa04e2dab89194d35c4aae0b7580e6dce0cbde
    causal_invariance  : PASS (identical SHA-256 after appending T0+50h decision)
    lookahead_blocked  : PASS (forward-recorded decision_instant cannot be ahead of ... clock ...)
    staleness_blocked  : PASS (Decision for daily-agent/us_equity:AAPL is stale at ...)

The call made for 02:00 was written down three seconds later, so the replay at 02:00 does not
see it. The weights in the replayed book come from the portfolio builder, which reads logged
numbers as scores, not as position sizes. The decisions are made up and no prices are used.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import cast

from rivus.adapters.local.storage.decision_log_store import read_decision_log_jsonl
from rivus.core.contracts.decision_log import (
    DecisionAction,
    DecisionLogError,
    DecisionProvenance,
    HoldPolicy,
)
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.strategies.pipeline.cross_sectional_strategy import CrossSectionalStrategy
from rivus.core.strategies.pipeline.decision_log_scores import (
    DecisionLogAlphaFamily,
    DecisionLogScoreSource,
    StaleDecisionError,
)
from rivus.core.strategies.pipeline.forecaster import IdentityForecaster
from rivus.core.strategies.pipeline.portfolio_constructor import TopNConstructor
from rivus_sdk.local import AgentDecision, AppendOnlyDecisionLog, hash_prompt

T0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
UNIVERSE = ("us_equity:AAPL", "us_equity:MSFT", "us_equity:NVDA")
EXPECTED_REPLAY_SHA256 = "2498b78506fc989d8643888956aa04e2dab89194d35c4aae0b7580e6dce0cbde"


def say(line: str) -> None:
    sys.stdout.write(line + "\n")


def make_ctx(ts: datetime) -> DataContext:
    return cast(
        DataContext,
        SimpleNamespace(
            timestamp=ts,
            universe=SimpleNamespace(active=lambda: UNIVERSE),
            bar_grid=SimpleNamespace(bar_frequency=Frequency.H_1),
        ),
    )


def replay_through_strategy(log_path: Path, hours: tuple[int, ...]) -> tuple[str, list[dict]]:
    """Replay an append-only JSONL log through CrossSectionalStrategy and hash the result."""
    log = read_decision_log_jsonl(log_path)
    source = DecisionLogScoreSource(
        log=log,
        hold_policy=HoldPolicy.HOLD_UNTIL_NEXT_DECISION,
    )
    family = DecisionLogAlphaFamily(source)
    strategy = CrossSectionalStrategy(
        family=family,
        feature_name=DecisionLogAlphaFamily.FEATURE_NAME,
        forecaster=IdentityForecaster(),
        constructor=TopNConstructor(n_long=1, n_short=1, gross_exposure=Decimal("1.0")),
    )

    timeline: list[dict] = []
    for hour in hours:
        ts = T0 + timedelta(hours=hour)
        ctx = make_ctx(ts)
        panel = family.compute(ctx)
        intents = strategy.target_intents(ctx, Portfolio(timestamp=ts, cash=Decimal("100000")))
        timeline.append(
            {
                "timestamp": ts.isoformat(),
                "provenance": log.provenance.value,
                "panel": panel,
                "intents": [
                    {
                        "instrument_id": intent.instrument_id,
                        "side": intent.side.value,
                        "target_weight": str(intent.target_weight),
                    }
                    for intent in intents
                ],
            }
        )

    canonical = json.dumps(timeline, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest(), timeline


def main() -> None:
    prompt_digest = hash_prompt("daily-cross-sectional-agent-v1: rank AAPL, MSFT, NVDA")
    checkpoint_hours = (1, 2, 14, 27)

    with tempfile.TemporaryDirectory(prefix="agent_trading_demo01_") as tmp:
        log_path = Path(tmp) / "agent_decisions.jsonl"

        # 1. Forward-record Day-1 agent decisions at T0 + 2h (recorder clock lags by 3 seconds).
        clock_now = T0 + timedelta(hours=2, seconds=3)
        recorder = AppendOnlyDecisionLog(
            path=log_path,
            clock=lambda: clock_now,
            max_recording_lag=timedelta(minutes=5),
        )
        recorder.record_forward(
            AgentDecision(
                instrument_id="us_equity:AAPL",
                model_id="demo-llm-v1",
                prompt_hash=prompt_digest,
                run_id="daily-agent",
                action=DecisionAction.BUY,
            ),
            decision_instant=T0 + timedelta(hours=2),
        )
        recorder.record_forward(
            AgentDecision(
                instrument_id="us_equity:MSFT",
                model_id="demo-llm-v1",
                prompt_hash=prompt_digest,
                run_id="daily-agent",
                target_weight=Decimal("-0.40"),
            ),
            decision_instant=T0 + timedelta(hours=2),
        )
        recorder.record_forward(
            AgentDecision(
                instrument_id="us_equity:NVDA",
                model_id="demo-llm-v1",
                prompt_hash=prompt_digest,
                run_id="daily-agent",
                target_weight=Decimal("0.25"),
            ),
            decision_instant=T0 + timedelta(hours=2),
        )

        # Day-2 refresh at T0 + 26h: rotate long NVDA, short AAPL, exit MSFT.
        clock_now = T0 + timedelta(hours=26, seconds=2)
        recorder.record_forward(
            AgentDecision(
                instrument_id="us_equity:AAPL",
                model_id="demo-llm-v1",
                prompt_hash=prompt_digest,
                run_id="daily-agent",
                action=DecisionAction.SELL,
            ),
            decision_instant=T0 + timedelta(hours=26),
        )
        recorder.record_forward(
            AgentDecision(
                instrument_id="us_equity:MSFT",
                model_id="demo-llm-v1",
                prompt_hash=prompt_digest,
                run_id="daily-agent",
                action=DecisionAction.EXIT,
            ),
            decision_instant=T0 + timedelta(hours=26),
        )
        recorder.record_forward(
            AgentDecision(
                instrument_id="us_equity:NVDA",
                model_id="demo-llm-v1",
                prompt_hash=prompt_digest,
                run_id="daily-agent",
                action=DecisionAction.BUY,
            ),
            decision_instant=T0 + timedelta(hours=26),
        )

        # 2. Run deterministic AS_OF replay twice and verify identical pinned SHA-256.
        digest_run_1, timeline = replay_through_strategy(log_path, checkpoint_hours)
        digest_run_2, _ = replay_through_strategy(log_path, checkpoint_hours)
        assert digest_run_1 == digest_run_2 == EXPECTED_REPLAY_SHA256
        assert timeline[0]["provenance"] == DecisionProvenance.FORWARD_RECORDED.value
        assert timeline[0]["panel"] == {}  # the first records land at T0+2h plus 3 seconds

        # 3. Causal invariance: append a strictly future Day-3 decision (T0 + 50h)
        # and prove that every historical checkpoint through T0 + 27h has the EXACT same SHA-256.
        clock_now = T0 + timedelta(hours=50, seconds=1)
        recorder.record_forward(
            AgentDecision(
                instrument_id="us_equity:AAPL",
                model_id="demo-llm-v1",
                prompt_hash=prompt_digest,
                run_id="daily-agent",
                action=DecisionAction.BUY,
            ),
            decision_instant=T0 + timedelta(hours=50),
        )
        digest_after_future_append, _ = replay_through_strategy(log_path, checkpoint_hours)
        assert digest_after_future_append == digest_run_1

        # 4. Fail-loud look-ahead rejection: future-dated decision_instant > recorder clock.
        lookahead_error: str | None = None
        try:
            recorder.record_forward(
                AgentDecision(
                    instrument_id="us_equity:AAPL",
                    model_id="demo-llm-v1",
                    prompt_hash=prompt_digest,
                    run_id="daily-agent",
                    action=DecisionAction.BUY,
                ),
                decision_instant=T0 + timedelta(hours=60),
            )
        except DecisionLogError as exc:
            lookahead_error = str(exc)
        assert lookahead_error is not None

        # 5. Fail-loud staleness guard under HoldPolicy.EXPIRE_AFTER_DURATION.
        bounded_source = DecisionLogScoreSource(
            log=read_decision_log_jsonl(log_path),
            hold_policy=HoldPolicy.EXPIRE_AFTER_DURATION,
            max_hold_duration=timedelta(hours=12),
        )
        stale_error: str | None = None
        try:
            # T0 + 15h is 13 hours after the T0 + 2h decision -> exceeds 12h TTL.
            bounded_source.scores_at(make_ctx(T0 + timedelta(hours=15)))
        except StaleDecisionError as exc:
            stale_error = str(exc)
        assert stale_error is not None

        say("=== Demo 01: Causal Decision-Log Replay ===")
        say(f"provenance         : {timeline[0]['provenance']}")
        for row in timeline:
            book = ", ".join(
                f"{i['side']} {i['instrument_id']} {float(i['target_weight']):+.2f}"
                for i in row["intents"]
            )
            say(f"  {row['timestamp']}  {book or 'no decision visible yet'}")
        say(f"replay_sha256      : {digest_run_1}")
        say("causal_invariance  : PASS (identical SHA-256 after appending T0+50h decision)")
        say(f"lookahead_blocked  : PASS ({lookahead_error})")
        say(f"staleness_blocked  : PASS ({stale_error})")


if __name__ == "__main__":
    main()

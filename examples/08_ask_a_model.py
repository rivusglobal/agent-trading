#!/usr/bin/env python3
"""Ask a model for a position and record what it says.

    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=llama3.2  # a model on your computer
    python examples/08_ask_a_model.py
    rivus-judge model_past.jsonl

LLM_BASE_URL is any OpenAI-compatible address; ``/chat/completions`` is added to it. Set
LLM_API_KEY if the address needs a key. A hosted address may charge for each call.

The first run asks about each of the last seven days and writes ``model_past.jsonl``. Those lines
are marked as written afterwards: the model may already know what happened. Delete that file to
ask again. Seven daily calls are far too few to conclude anything.

Every run adds one call to ``model_live.jsonl`` as it is made. Stamp it right away with
``rivus-judge stamp model_live.jsonl`` so the live decision is time-proven before the next bar
opens. To build a live record, run this on a schedule and score that file later. It is too short
to score until a whole 1-hour bar has passed after the first call (``NOT_ENOUGH_BARS``);
``--bar 5m`` shortens the wait.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

from rivus_sdk.local import AgentDecision, AppendOnlyDecisionLog, hash_prompt

# Add what your agent knows to the message in decide(), and nothing newer than `when`.
PROMPT = "Reply with one number from 0 (hold no BTC) to 1 (all in), and nothing else."


def decide(when: datetime) -> Decimal:
    key = os.environ.get("LLM_API_KEY")
    message = f"{PROMPT}\nThe time is {when:%Y-%m-%d %H:%M} UTC."
    request = urllib.request.Request(
        os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions",
        data=json.dumps(
            {"model": os.environ["LLM_MODEL"], "messages": [{"role": "user", "content": message}]}
        ).encode(),
        headers={"Content-Type": "application/json"}
        | ({"Authorization": f"Bearer {key}"} if key else {}),
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        reply = json.load(response)["choices"][0]["message"]["content"]
    try:
        weight = Decimal(reply.strip())
    except InvalidOperation:
        sys.exit(f"the model did not reply with a number: {reply!r}")
    if not (weight.is_finite() and 0 <= weight <= 1):
        sys.exit(f"the model replied outside 0 to 1: {reply!r}")
    return weight


def call(when: datetime) -> AgentDecision:
    model = os.environ["LLM_MODEL"]
    return AgentDecision(
        "binance_spot:BTCUSDT", model, hash_prompt(PROMPT), "demo", target_weight=decide(when)
    )


def main() -> None:
    if not (os.environ.get("LLM_BASE_URL") and os.environ.get("LLM_MODEL")):
        sys.exit(__doc__)
    now = datetime.now(timezone.utc)
    past = Path("model_past.jsonl")
    if not past.exists():
        # Ask everything first, so a failed call leaves no partial file.
        times = [now - timedelta(days=days_ago) for days_ago in range(7, 0, -1)]
        answers = [(when, call(when)) for when in times]
        log = AppendOnlyDecisionLog(past)
        for when, decision in answers:
            log.append_retrospective(decision, decision_instant=when)
    AppendOnlyDecisionLog(Path("model_live.jsonl")).record_forward(call(now))
    sys.stdout.write(
        "written: model_past.jsonl (afterwards), model_live.jsonl (as made)\n"
        "stamp now: rivus-judge stamp model_live.jsonl\n"
    )


if __name__ == "__main__":
    main()

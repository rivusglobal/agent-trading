#!/usr/bin/env python3
"""Turn an ai-hedge-fund paper ledger into a Rivus decision log.

    python examples/05_from_ai_hedge_fund.py ~/.hedge-fund/paper/<name>/ledger

Reads the files that https://github.com/virattt/ai-hedge-fund (MIT, an independent project) saves,
one per session of a daily fund, as of commit 4b9a91e472. Every line is labelled as written
afterwards, because it is converted after the fact. Stocks are written as ``us_equity:<TICKER>``.

Then score one ticker with daily prices you are allowed to use (see ``rivus-judge --help``):

    rivus-judge ai_hedge_fund_decisions.jsonl --instrument us_equity:AAPL --bars aapl.csv

A fund that goes short also needs ``--allow-short``.
"""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, time, timezone
from decimal import Decimal
from pathlib import Path

from rivus_sdk.local import AgentDecision, AppendOnlyDecisionLog, hash_prompt

OUTPUT = Path("ai_hedge_fund_decisions.jsonl")


def main(ledger: Path) -> None:
    if OUTPUT.exists():
        sys.exit(f"{OUTPUT} exists; move it away first, so no decision is written twice")
    sessions = sorted(ledger.glob("????-??-??.json"))
    if not sessions:
        sys.exit(f"no YYYY-MM-DD.json session files in {ledger}")
    log = AppendOnlyDecisionLog(path=OUTPUT)
    held: set[str] = set()
    for path in sessions:
        decision = json.loads(path.read_text(), parse_float=Decimal)["decision"]
        if decision is None:  # no rebalance that day
            continue
        prompt = hash_prompt(json.dumps(decision["spec"], sort_keys=True, default=str))
        # Upstream: a held name that is absent from the targets has a target of zero.
        weights = {**dict.fromkeys(sorted(held), 0), **decision["final_weights"]}
        held = {ticker for ticker, weight in weights.items() if Decimal(str(weight))}
        for ticker, weight in weights.items():
            log.append_retrospective(
                AgentDecision(
                    instrument_id=f"us_equity:{ticker}",
                    model_id="ai-hedge-fund",
                    prompt_hash=prompt,
                    run_id=decision["fund"],
                    target_weight=Decimal(str(weight)),
                ),
                # 21:00 UTC is never earlier than the New York close the decision was made at.
                decision_instant=datetime.combine(
                    date.fromisoformat(decision["as_of"]), time(21), timezone.utc
                ),
            )
    sys.stdout.write(f"{len(log.read().entries)} decisions written to {OUTPUT}\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).expanduser())

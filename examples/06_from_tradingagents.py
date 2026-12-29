#!/usr/bin/env python3
"""Turn the ratings TradingAgents recorded into a Rivus decision log.

    python examples/06_from_tradingagents.py [decisions.jsonl]

Reads ``~/.tauric/tradingagents/memory/decisions.jsonl``, which
https://github.com/TauricResearch/TradingAgents (Apache-2.0, an independent project) writes when
you ask it for a rating, as of commit 1d94c9c3a8. TradingAgents records a rating, not a position
size: the sizes below are this script's choice, so edit them. Hold keeps the position, so it
writes nothing. Every line is labelled as written
afterwards, because it is converted after the fact.

Crypto pairs become ``binance_spot:<PAIR>``; US stocks become ``us_equity:<TICKER>``. Anything
else is skipped and named.

Then score one instrument. A US stock needs daily prices you are allowed to use:

    rivus-judge tradingagents_decisions.jsonl --instrument us_equity:AAPL --bars aapl.csv
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from rivus_sdk.local import AgentDecision, AppendOnlyDecisionLog, hash_prompt

WEIGHTS = {
    "Buy": Decimal("1"),
    "Overweight": Decimal("0.5"),
    "Hold": None,
    "Underweight": Decimal("0.25"),
    "Sell": Decimal("0"),
}
US_EXCHANGES = {"SECURITY", "XNAS", "XNYS", "ARCX", "XASE", "BATS"}
SAVED = Path.home() / ".tauric/tradingagents/memory/decisions.jsonl"
OUTPUT = Path("tradingagents_decisions.jsonl")


def instrument_id(key: str) -> str | None:
    """Map a TradingAgents instrument key, or None when it has no Rivus equivalent."""
    prefix, separator, name = key.upper().partition(":")
    if not separator:
        return f"us_equity:{prefix}"
    if prefix == "CRYPTO":
        return f"binance_spot:{name.replace('-', '')}"
    return f"us_equity:{name}" if prefix in US_EXCHANGES else None


def main(saved: Path) -> None:
    if OUTPUT.exists():
        sys.exit(f"{OUTPUT} exists; move it away first, so no decision is written twice")
    if not saved.is_file():
        sys.exit(f"no TradingAgents decisions file at {saved}")
    log = AppendOnlyDecisionLog(path=OUTPUT)
    for line in saved.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry["kind"] != "decision":  # outcomes and lessons share the file
            continue
        instrument = instrument_id(entry["instrument"])
        if instrument is None:
            sys.stdout.write(f"skipped {entry['instrument']}: not a US stock or a crypto pair\n")
            continue
        weight = WEIGHTS[entry["rating"]]
        if weight is None:
            continue
        log.append_retrospective(
            AgentDecision(
                instrument_id=instrument,
                model_id=entry["model"],
                # The saved record has no prompt, so this identifies the stated reasoning.
                prompt_hash=hash_prompt(entry["thesis"]),
                run_id="tradingagents",
                target_weight=weight,
            ),
            decision_instant=datetime.fromisoformat(entry["decidedAt"]),
        )
    entries = log.read().entries
    sys.stdout.write(f"{len(entries)} decisions written to {OUTPUT}\n")
    for instrument in sorted({e.instrument_id for e in entries}):
        sys.stdout.write(f"  {instrument}\n")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit(__doc__)
    if len(sys.argv) == 1 and not SAVED.is_file():
        sys.exit(__doc__)
    main(Path(sys.argv[1]).expanduser() if len(sys.argv) == 2 else SAVED)

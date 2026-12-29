---
name: rivus-prove
description: Record forward agent trading decisions in an append-only hash-chained log, time-stamp them immediately with an RFC 3161 authority via rivus-judge stamp, and verify them with rivus-judge verify and openssl.
---

# Rivus Prove (Tamper-Evident Decision Verification)

Use this workflow to build and verify a cryptographically time-stamped record of an agent's live or paper decisions.

## 1. Record each decision at decision time

Call `AppendOnlyDecisionLog.record_forward(...)` at the moment the decision is made, strictly before the bar that scores it opens:

```python
from decimal import Decimal
from pathlib import Path

from rivus_sdk.local import (
    AgentDecision,
    AppendOnlyDecisionLog,
    hash_prompt,
    stamp_decision_log,
)

log = AppendOnlyDecisionLog(Path("my_agent.jsonl"))
record = log.record_forward(
    AgentDecision(
        instrument_id="binance_spot:BTCUSDT",
        model_id="my-model",
        prompt_hash=hash_prompt("my prompt"),
        run_id="run-1",
        target_weight=Decimal("0.5"),
    )
)
# Stamp immediately so a public RFC 3161 authority signs record.entry_hash:
# envelope, signed_at = stamp_decision_log(log.path)
```

Rules:

- `target_weight` is in `[-1, 1]` (`0` is flat; negative weights require `--allow-short` when scoring). Alternatively pass `action=DecisionAction.BUY | EXIT | HOLD | SELL`.
- Keep one writer per log file. Never edit, delete, or reorder lines by hand (`rivus-judge` refuses tampered logs with `TAMPERED_LOG`).
- Never call `record_forward` for historical/backtest decisions. Retrospective decisions must use `append_retrospective` and are honestly labelled `unverified` (`written afterwards`).

## 2. Stamp immediately with RFC 3161

Right after recording, stamp the chain head (sends only the 64-character SHA-256 hash to DigiCert by default, ~1 second, no API key):

```bash
rivus-judge stamp my_agent.jsonl
```

This writes the signed timestamp token to `my_agent.jsonl.stamps.jsonl` beside the log. Stamp after every decision: a decision counts as time-proven only if a signed timestamp covering its line precedes the open of the bar that scores it.

## 3. Verify and score

Verify the hash chain and stamp signature right away (offline, without price bars):

```bash
rivus-judge verify my_agent.jsonl --no-bars
```

Once the bar after the decision has closed (`1h` default; `--bar 5m`, `15m`, `1h`, or `1d`), verify pre-bar timing and score after fees and slippage next to buy-and-hold:

```bash
rivus-judge verify my_agent.jsonl --bar 1h
rivus-judge my_agent.jsonl --bar 1h --json
```

For US stocks (`us_equity:<SYMBOL>`), supply your own split-adjusted daily price CSV via `--bars <file.csv>`.

## 4. Independent verification with raw `openssl`

Anyone can verify a stamp without Rivus code using standard `openssl` (`CA=/etc/ssl/cert.pem` on macOS, `/etc/ssl/certs/ca-certificates.crt` on Debian/Ubuntu):

```bash
stamps=my_agent.jsonl.stamps.jsonl; CA=/etc/ssl/cert.pem
digest=$(head -1 "$stamps" | python3 -c 'import json,sys; print(json.load(sys.stdin)["digest"])')
head -1 "$stamps" | python3 -c 'import json,sys,base64; sys.stdout.buffer.write(base64.b64decode(json.load(sys.stdin)["token_b64"]))' > token.tst
openssl pkcs7 -inform DER -in token.tst -print_certs -out chain.pem
openssl ts -verify -token_in -in token.tst -digest "$digest" -CAfile "$CA" -untrusted chain.pem
openssl ts -reply -token_in -in token.tst -text | grep "Time stamp"
```

## 5. Report honestly and state limits

- Report losses, `written afterwards`, `not time-proven`, `stamped afterwards`, or `enough_trades: false` (< 30 position changes of 25%+) exactly as printed. Never rewrite or re-stamp a log to improve results.
- Always state what an intact chain plus RFC 3161 stamp cannot prove: hidden parallel runs (cherry-picking), logging gaps or unstamped tails, logs cut short at a peak, or whether a human or model made the call.

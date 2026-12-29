# Live scoreboard: AI models trading Bitcoin on paper, in public

Seven AI models each decide how much Bitcoin to hold, from 0 (none) to 1 (all in), every 4 hours
for 30 days. Nothing real is traded. A coin flip runs beside them, and `rivus-judge` supplies
buy-and-hold for the same period. The result is published even if every model loses. This code
is source-available (PolyForm Noncommercial, see [`LICENSE`](../LICENSE)). Nothing here is advice
or a claim that any strategy makes a profit.

A stranger should be able to check from the files alone that every decision existed before the
price bar that scores it, that no agent was dropped after the start, and that failures were not
hidden.

## Rules fixed in advance

All in [`plan.json`](plan.json). Its SHA-256 is time-stamped (RFC 3161, same authority as the
decision logs) before any decision, and every later run stops if the file has changed.

- **Agents:** `anthropic/claude-opus-5.6`, `openai/gpt-6.3-astra`, `google/gemini-4-neon`,
  `x-ai/grok-4.7`, `qwen/qwen4-max`, `moonshotai/kimi-k3.1-pro`,
  `deepseek/deepseek-v4-pro-0813`, and a seeded `coin-flip`. Each is the newest snapshot
  of its model on OpenRouter when the plan was written.
- **What a model sees:** the same text for all: the last 72 closed 1-hour Binance.US `BTCUSDT`
  bars, its own last choice, the costs and the question. No news, no tools.
- **The answer:** the number from 0 to 1 alone on the first line, one short sentence of reason on
  the second. Only the first line is read; a missing or long reason never fails an answer. A
  first line that is not a single number from 0 to 1 is a failure, never clipped or guessed.
- **Schedule:** one slot every 4 hours from `start` to `end` (180 slots); planned for minute 17
  once the scheduled trigger is enabled.
- **Scoring:** `rivus-judge`, 1-hour bars, 0.10% fee, 0.05% slippage, 10,000 start capital.
- **Reasoning setting:** `reasoning` in the plan. `null` is each model's default; `{"effort":
  "low"}` is low for all. `max_tokens` is high so a model that thinks longer is not cut off.
- **Missed decisions:** no readable answer after one retry, or no call possible: nothing is
  recorded, the previous position stays, the slot counts as missed and the failure is listed. A
  slot is never asked a second time.
- **Cap:** $100 in total. A run makes no model call if its worst case could pass the cap.
- **Publication:** everything, whatever the result. Account details are removed from raw
  answers first.

## What a run does

For each agent, independently (one failing never stops another): finish an earlier stamp if the
log's last line has none; stop if this slot already has a decision or was tried; build the prompt
from closed bars only; ask (one retry); save the exact prompt, every raw answer, the model and
provider names that came back, the reason and the cost in `calls.jsonl`; record the number with
`record_forward` and stamp the log head at once. With under 3 minutes left in the current bar it
waits for the next bar first, so the stamp is always before the bar that scores the decision.

Data lives on the `scoreboard-data` branch: `plan.json` and its stamp, `failures.jsonl`,
`scoreboard.md`/`.svg`, and per agent `decisions.jsonl`, its `.stamps.jsonl` stamps and
`calls.jsonl`.

## Starting it (owner)

1. Create the `scoreboard` GitHub Environment (restricted to `main`, with required reviewers if
   desired) and add the environment secret `OPENROUTER_API_KEY`.
2. `python -m scoreboard preflight` asks every model about 3 recent slots with the real prompt
   and writes nothing: read or not, tokens, cost, and a projection for the whole test. If the
   defaults fit under $80 keep `"reasoning": null`, else set `{"effort": "low"}`. It only
   measures; edit the plan by hand.
3. Set `start` and `end` in `plan.json` (UTC, on a 4-hour boundary, 30 days apart) and merge to
   `main`. The workflow is manual `workflow_dispatch` only until launch; re-enable the 4-hour
   cron in `.github/workflows/scoreboard.yml` only after the `scoreboard` environment and secret
   are configured.
4. Run the workflow `scoreboard` once by hand (`workflow_dispatch`) with `stamp_plan_only`
   ticked, before `start`, and publish the plan's SHA-256 from its output.

The workflow is triggered via manual `workflow_dispatch` only (no active cron trigger until
launch), runs only in `rivusglobal/agent-trading` inside the `scoreboard` environment
(with `contents: read` at the workflow level and `contents: write` scoped to the `record` job),
and only records when the secret exists and the plan has a start date. It never overlaps itself
and commits as `github-actions[bot]` to `scoreboard-data`.

## Checking a result

```bash
git clone --branch scoreboard-data <data repository> data
pip install -e .                                  # from this repository; needs openssl
sha256sum data/plan.json                          # equals the digest in plan.json.stamps.jsonl
python -m scoreboard check --data data            # plan stamp, prompt hashes, rivus-judge verify
rivus-judge verify data/grok-4.7/decisions.jsonl --bar 1h
python -m scoreboard score --data data --plan data/plan.json      # rebuild the table
```

`check` fails if the plan changed after it was stamped, a log in the plan is missing or its chain
is broken, a decision was not stamped before its bar, a saved prompt does not hash to its
`prompt_hash`, or an agent's first stamp is not after the plan's. `Missed` on the scoreboard is
slots due minus slots with a decision, from the plan, not from `failures.jsonl`.
`python -m scoreboard.tests.rehearsal --out DIR` runs the whole thing with fake models.

## What this does not prove

- **Hidden runs.** Anyone can run other plans or prompts in private and show the best. A stamp
  proves one log existed in time, not that no other exists. The plan stamp published before the
  start, and the OpenRouter bill matching the scoreboard's spend, are the outside checks.
- **A restart.** Deleting the data and starting again shows as missed slots and a late first
  decision. A new plan with a new start is a new test, and nothing stops its author from never
  publishing the first. Protect `scoreboard-data` against force pushes and deletion.
- **A quiet re-roll by someone with write access.** `calls.jsonl` and `failures.jsonl` are not
  chained. The decision logs still cannot be edited; the git history is the evidence.
- **That the model said it.** The stamp proves the decision line and its `prompt_hash` existed
  in time. The saved prompt and raw answer are not stamped, and nothing proves what OpenRouter
  received or which provider served the model.
- **Skill.** One instrument, 30 days, 180 decisions per agent; the judge calls fewer than 30
  position changes of 25% or more inconclusive, and one period is not evidence of skill.
- **Real trading.** Paper fills at the next bar's open with fixed costs, no market impact.
- **Trust.** The time-stamping authority, your trust store, Binance.US prices, GitHub.

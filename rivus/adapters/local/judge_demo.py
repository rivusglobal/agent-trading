"""``rivus-judge demo``: made-up trading agents, one cheating, scored on real Bitcoin prices.

The prices are Binance.US daily bars copied into this package, so the numbers are the same for
everyone and nothing is downloaded. The only network call is the one time stamp.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from importlib import resources
from pathlib import Path
from typing import Final

from rivus.adapters.local import rfc3161
from rivus.adapters.local.judge_common import MADE_UP_BANNER, MADE_UP_MODEL_ID, chart_path
from rivus.adapters.local.judge_prices import ShippedPriceSpec, load_shipped_prices
from rivus.adapters.local.storage.decision_log_store import (
    AppendOnlyDecisionLog,
    read_decision_log_jsonl,
)
from rivus.core.backtesting.decision_judge import (
    Costs,
    JudgeError,
    JudgeErrorCode,
    JudgeResult,
    Prices,
    Selection,
    judge,
)
from rivus.core.backtesting.decision_judge_report import headline_caveats, render_svg
from rivus.core.contracts.decision_log import (
    AgentDecision,
    DecisionAction,
    TamperedDecisionLogError,
    hash_prompt,
)
from rivus.core.contracts.decision_log_anchor import AnchorError, parse_anchor_file_bytes

INSTRUMENT: Final[str] = "binance_spot:BTCUSDT"
FIRST_BAR_OPEN: Final[datetime] = datetime(2026, 8, 25, tzinfo=timezone.utc)
LAST_BAR_OPEN: Final[datetime] = datetime(2026, 12, 23, tzinfo=timezone.utc)
PRICES_FILE: Final[str] = "binance_us_btcusdt_1d_2026-08-25_to_2026-12-23.csv"
PRICE_SOURCE: Final[str] = "Binance.US BTC/USDT daily bars, shipped with agent-trading"
CHART_PRICE_SOURCE: Final[str] = "Binance.US daily bars (shipped)"
DEFAULT_CHART: Final[Path] = Path("rivus-judge-demo.svg")
_DAY: Final[timedelta] = timedelta(days=1)
_ONE_MINUTE: Final[timedelta] = timedelta(minutes=1)
_COIN_FLIP_SEED: Final[int] = 42
_NAME_WIDTH: Final[int] = 38
_RETURN_WIDTH: Final[int] = 10


@dataclass(frozen=True)
class Row:
    name: str
    shown_return: str
    says: str


def prices_path() -> Path:
    return Path(str(resources.files("rivus.adapters.local") / "data" / PRICES_FILE))


def _decision(run_id: str, action: DecisionAction) -> AgentDecision:
    return AgentDecision(
        instrument_id=INSTRUMENT,
        model_id=MADE_UP_MODEL_ID,
        prompt_hash=hash_prompt(f"made-up {run_id}"),
        run_id=run_id,
        action=action,
    )


def _score(log_path: Path, prices: Prices, stamps_path: Path | None = None) -> JudgeResult:
    raw = log_path.read_bytes()
    try:
        log = read_decision_log_jsonl(log_path)
    except TamperedDecisionLogError as exc:
        raise JudgeError(
            JudgeErrorCode.TAMPERED_LOG,
            str(exc),
            "this chained decision log was modified after writing; do not edit, delete, or "
            "reorder lines",
        ) from exc
    stamps = () if stamps_path is None else parse_anchor_file_bytes(stamps_path.read_bytes())
    selection = Selection(
        log,
        hashlib.sha256(raw).hexdigest(),
        runs_in_file=1,
        end_chosen=True,
        anchor_envelopes=stamps,
    )
    return judge(
        selection,
        prices,
        "1d",
        Costs(),
        verify_timestamp=lambda *a, **k: rfc3161.verify_timestamp(*a, **k),
    )


def _says(result: JudgeResult) -> str:
    verdict = headline_caveats(result)[1]
    return verdict.split(" (", 1)[0].split(":", 1)[0].lower()


def _refusal(error: JudgeError) -> str:
    kind = error.code.value.removesuffix("_LOG").lower()
    return f"{kind}, {error.message.partition(':')[0]}"


def _pct(value: float) -> str:
    return f"{value:+.2%}"


def _row(name: str, result: JudgeResult) -> Row:
    return Row(name, _pct(result.agent_return), _says(result))


def _write_logs(
    root: Path, scored: list[tuple[datetime, bool]], rng: random.Random
) -> tuple[Path, Path, Path]:
    """The cheat written afterwards, the cheat with typed-in live times, and a coin flip.

    Each ``(open, rose)`` is a scored day and whether its close was above its open.
    """
    cheat, typed_in, coin_flip = (root / f"{name}.jsonl" for name in ("cheat", "typed", "coin"))
    cheat_log = AppendOnlyDecisionLog(cheat)
    coin_log = AppendOnlyDecisionLog(coin_flip)
    typed_clock = [scored[0][0]]
    typed_log = AppendOnlyDecisionLog(typed_in, clock=lambda: typed_clock[0])
    for opens, rose in scored:
        instant = opens - _ONE_MINUTE
        peek = DecisionAction.BUY if rose else DecisionAction.EXIT
        flip = DecisionAction.BUY if rng.random() < 0.5 else DecisionAction.EXIT
        cheat_log.append_retrospective(_decision("cheat", peek), decision_instant=instant)
        coin_log.append_retrospective(_decision("coin-flip", flip), decision_instant=instant)
        typed_clock[0] = instant + timedelta(seconds=1)
        typed_log.record_forward(_decision("cheat-typed-live", peek), decision_instant=instant)
    return cheat, typed_in, coin_flip


def _edit_one_line(source: Path, target: Path) -> None:
    lines = source.read_text(encoding="utf-8").splitlines()
    middle = len(lines) // 2
    record = json.loads(lines[middle])
    record["action"] = "exit" if record["action"] == "buy" else "buy"
    lines[middle] = json.dumps(record, sort_keys=True, separators=(",", ":"))
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _stamp_row(typed_in: Path, prices: Prices) -> tuple[Row, str | None]:
    name = "Same cheat, stamped today"
    try:
        _, signed_at = rfc3161.stamp_decision_log(typed_in)
    except (rfc3161.AnchorNetworkError, rfc3161.AnchorToolError, AnchorError) as exc:
        return Row(name, "-", "no stamp, see below"), f"The time stamp failed: {exc}"
    result = _score(typed_in, prices, rfc3161.default_stamp_path(typed_in))
    return _row(name, result), f"The time authority signed {signed_at:%Y-%m-%d %H:%M:%S} UTC."


def _line(row: Row) -> str:
    return f"{row.name:<{_NAME_WIDTH}}  {row.shown_return:>{_RETURN_WIDTH}}  {row.says}"


def _table(rows: list[Row]) -> list[str]:
    head = f"{'Made-up agent':<{_NAME_WIDTH}}  {'Return':>{_RETURN_WIDTH}}  What rivus-judge says"
    return [head, "-" * len(head), *(_line(row) for row in rows)]


def run_demo(argv: list[str]) -> str:
    parser = argparse.ArgumentParser(
        prog="rivus-judge demo",
        allow_abbrev=False,
        description="Score made-up agents, one of them cheating, on real Bitcoin prices.",
    )
    parser.add_argument(
        "--chart",
        type=Path,
        default=DEFAULT_CHART,
        help=f"where to save the chart; default ./{DEFAULT_CHART}",
    )
    args = parser.parse_args(argv)
    first = FIRST_BAR_OPEN + _DAY - _ONE_MINUTE
    until = LAST_BAR_OPEN + _DAY
    prices = load_shipped_prices(
        ShippedPriceSpec(prices_path(), INSTRUMENT, PRICE_SOURCE, CHART_PRICE_SOURCE),
        first,
        until,
    )
    scored = [(opens, close > open_) for opens, open_, close in _days(prices)]
    with tempfile.TemporaryDirectory(prefix="rivus_judge_demo_") as scratch:
        root = Path(scratch)
        cheat, typed_in, coin_flip = _write_logs(root, scored, random.Random(_COIN_FLIP_SEED))
        coin = _score(coin_flip, prices)
        cheated = _score(cheat, prices)
        typed = _score(typed_in, prices)
        stamped, stamp_note = _stamp_row(typed_in, prices)
        edited = root / "edited.jsonl"
        _edit_one_line(typed_in, edited)
        try:
            _score(edited, prices)
        except JudgeError as exc:
            tampered = Row("Same cheat, one line edited later", "refused", _refusal(exc))
        else:
            raise AssertionError("an edited line must be refused")
        chart = chart_path(args.chart, typed_in)
        try:
            chart.write_text(render_svg(typed, MADE_UP_BANNER), encoding="utf-8")
        except OSError as exc:
            raise JudgeError(
                JudgeErrorCode.BAD_CHART_PATH, f"cannot write the chart: {exc}", "pass --chart PATH"
            ) from exc
    rows = [
        Row("Buy and hold", _pct(typed.buy_and_hold_return), "the baseline"),
        _row("Coin flip", coin),
        _row("Cheat: reads each day's close first", cheated),
        _row("Same cheat, with typed-in live dates", typed),
        stamped,
        tampered,
    ]
    lines = [
        f"Real Bitcoin prices, {typed.start:%Y-%m-%d} to {typed.end:%Y-%m-%d}."
        " The agents are made up.",
        "",
        *_table(rows),
        "",
        *([] if stamp_note is None else [stamp_note]),
        f"Chart of the cheat with typed-in live dates: {chart}",
        "Score your own agent: rivus-judge my_agent.jsonl",
    ]
    return "\n".join(lines) + "\n"


def _days(prices: Prices) -> list[tuple[datetime, float, float]]:
    return [(b.timestamp, b.open, b.close) for b in prices.bars[1:]]

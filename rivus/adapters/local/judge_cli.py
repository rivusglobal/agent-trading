"""``rivus-judge``: score a decision log on real price bars."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Final, NamedTuple, NoReturn
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from rivus.adapters.local import judge_demo, rfc3161
from rivus.adapters.local.bootstrap import compose_local
from rivus.adapters.local.judge_common import MADE_UP_BANNER, MADE_UP_MODEL_ID, chart_path
from rivus.adapters.local.judge_prices import PriceOptions, load_prices
from rivus.core.backtesting.decision_judge import (
    BAR_INTERVALS,
    Costs,
    JudgeError,
    JudgeErrorCode,
    JudgeResult,
    Selection,
    decision_fill_opens,
    judge,
    plural,
    refuse_shorts,
    select_decisions,
    visible_instant,
)
from rivus.core.backtesting.decision_judge_report import (
    caveats,
    printable,
    render_svg,
    render_text,
)
from rivus.core.contracts.decision_log import (
    AgentDecision,
    ChainReport,
    ChainStatus,
    DecisionLog,
    DecisionLogError,
    DecisionRecord,
    TamperedDecisionLogError,
    parse_decision_record,
    split_jsonl_lines,
    stamp_retrospective_decision,
    verify_decision_log_chain,
)
from rivus.core.contracts.decision_log_anchor import (
    AnchorEnvelope,
    AnchorError,
    AnchorVerification,
    parse_anchor_file_bytes,
    verify_log_anchors,
)
from rivus.core.contracts.errors import CandidateContractTypeError

_MAX_CAPITAL: Final[Decimal] = Decimal("1e12")
_MAX_ERROR_CHARS: Final[int] = 400
_NEW_YORK: Final[ZoneInfo] = ZoneInfo("America/New_York")
_WEIGHTS_COLUMNS: Final[tuple[list[str], ...]] = (
    ["time", "target_weight"],
    ["date", "target_weight"],
)
_PLAIN_DATE: Final[re.Pattern[str]] = re.compile(r"\d{4}-\d{2}-\d{2}")
_PLAIN_DATE_NOTE: Final[str] = (
    "plain dates in your decisions file were read as the end of that day (for stocks, after the "
    "close), so each acts at the next session or bar"
)
# No price history here starts before this, so an earlier decision can never be scored.
_EARLIEST: Final[datetime] = datetime(1970, 1, 1, tzinfo=timezone.utc)
_UNEXPECTED: Final = (
    ArithmeticError,
    AssertionError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)
_EPILOG: Final[str] = """
rivus-judge demo [--chart PATH]   score made-up agents, one of them cheating, on real Bitcoin
                                  prices that ship with this package (needs no file)

your decisions as a CSV (no code needed), with --instrument. A plain date means after that
        day's close for stocks and the end of that UTC day for crypto; a full time needs a zone.
        target_weight is the share of the account to hold, from -1 to 1 (0.5 is half).
        Midnight (00:00 as written, or in UTC for crypto and New York for stocks) is read as
        before that day's trading: if the decision used that day's close, write the date
        alone. A us_equity CSV refuses midnight.
  time,target_weight
  2026-09-04,1
  2026-09-10T14:30:00+00:00,0
        Such a file is always labelled as written afterwards.

your prices as a CSV (--bars), oldest first. Extra column "Adj Close" is ignored.
  US stocks (us_equity:<SYMBOL>): one row per NYSE session; weekends and holidays are not rows.
  Start at least one session before your first decision can fill.
  Date,Open,High,Low,Close,Volume
  2026-09-04,100.0,103.0,99.0,102.0,1500000
  2026-09-08,104.0,109.0,103.5,108.0,1700000
  Crypto (binance_spot:<SYMBOL>): open_time is when each bar opens, with a zone.
  open_time,open,high,low,close,volume
  2026-09-04T00:00:00Z,100.0,103.0,99.0,102.0,1500
  2026-09-05T00:00:00Z,102.0,109.0,101.5,108.0,1700
  No gaps unless --allow-gaps (which changes the score for decisions made inside a gap).
  Prices are taken as given: split-adjust them first; dividends are not added. You must have
  the right to share any prices you load: the result and chart show them.

instrument_id: binance_spot:<SYMBOL> is priced from Binance.US unless you pass --bars,
        e.g. binance_spot:ETHUSDT. us_equity:<SYMBOL> always needs --bars.

decision log (JSONL), the only form that can be labelled recorded live: "provenance" is
        "unverified" or "forward_recorded"; see "Record, stamp, and verify real forward
        decisions" in the README to record one.
  {"schema_version":1,"decision_instant":"2026-09-01T14:20:00+00:00",
   "instrument_id":"binance_spot:BTCUSDT","action":"buy","target_weight":null,
   "model_id":"my-model","prompt_hash":"abc","run_id":"run-1",
   "provenance":"unverified","recorded_at":null}
  (all ten keys, on one line in the file)
  action: buy = hold 100% of the account in the instrument; exit = hold none;
          hold = keep the last target; sell = 100% SHORT, needs --allow-short.
  target_weight: instead of action, a string from "-1" to "1".

tamper evidence & external timestamps (RFC 3161 signed timestamps, checked with openssl):
  rivus-judge stamp <log> [--out PATH] [--tsa URL]   have a time authority sign the chain head
                                                     (sends only a bare SHA-256, about 1 second)
  rivus-judge verify <log> [--stamps PATH ...]       check the hash chain and which decisions were
                                                     stamped before the bars that score them
                                                     (pass --bars FILE or --no-bars to run offline
                                                     or for us_equity logs)
  rivus-judge <log> [--stamps PATH ...]              score the log and verify its stamps
  Both read <log>.stamps.jsonl, the file `stamp` writes, when it exists and no --stamps is given.
  A log named demo, verify or stamp is passed as ./demo, ./verify or ./stamp.

exit codes: 0 scored/verified, 2 refused (the error says what to change).
"""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise JudgeError(JudgeErrorCode.USAGE, message, "run rivus-judge --help")


class _Until(NamedTuple):
    at: datetime
    typed: str


def _instant(raw: str) -> _Until:
    try:
        value = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"{raw!r} is not a date like 2026-12-01 or 2026-12-01T14:00:00+00:00"
        ) from exc
    value = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value
    now = datetime.now(timezone.utc)
    if _PLAIN_DATE.fullmatch(raw) and value < now:
        # The whole day, as far as it has happened.
        return _Until(min(value + timedelta(days=1), now), raw)
    return _Until(value, raw)


def _money(raw: str) -> Decimal:
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError(f"{raw!r} is not a number") from exc
    if not value.is_finite() or not 1 <= value <= _MAX_CAPITAL:
        raise argparse.ArgumentTypeError(f"must be from 1 to {_MAX_CAPITAL:.0e}, got {raw!r}")
    return value


def _bps(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{raw!r} is not a number") from exc
    if not 0 <= value < 1000:
        raise argparse.ArgumentTypeError(f"must be from 0 to under 1000, got {raw!r}")
    return value


def _parser() -> _Parser:
    parser = _Parser(
        prog="rivus-judge",
        allow_abbrev=False,
        description="Score an agent's recorded decisions on real prices, next to buy-and-hold.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("log", type=Path, help="decision log (JSONL) or time,target_weight CSV")
    parser.add_argument(
        "--bar", choices=tuple(BAR_INTERVALS), help="default 1h; stocks are always 1d"
    )
    parser.add_argument("--bars", type=Path, help="your own price CSV instead of a download")
    parser.add_argument(
        "--until",
        type=_instant,
        help="end of the period; a date includes that day (default: now, or where --bars ends)",
    )
    parser.add_argument(
        "--fee-bps",
        type=_bps,
        default=Costs.fee_bps,
        help="fee per trade in hundredths of a percent; default 10 (0.10%%)",
    )
    parser.add_argument(
        "--slippage-bps",
        type=_bps,
        default=Costs.slippage_bps,
        help="price penalty per trade, same unit; default 5 (0.05%%)",
    )
    parser.add_argument("--capital", type=_money, default=Costs.capital, help="default 10000")
    parser.add_argument(
        "--allow-short", action="store_true", help="score 'sell' and negative weights as shorts"
    )
    parser.add_argument(
        "--allow-gaps",
        action="store_true",
        help="score across bars the venue does not have; nothing trades there",
    )
    parser.add_argument("--instrument", help="the instrument of a CSV, or one from a mixed log")
    parser.add_argument("--run-id", help="pick one run from a mixed log")
    parser.add_argument(
        "--stamps",
        action="append",
        type=Path,
        help="stamp file to verify; repeatable; default <log>.stamps.jsonl when it exists",
    )
    parser.add_argument("--chart", type=Path, help="an .svg file; default ./<log name>.judge.svg")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    return parser


def _bad_line(exc: DecisionLogError) -> str:
    cause = exc.__cause__
    if not isinstance(cause, ValidationError):
        return str(exc)[:_MAX_ERROR_CHARS]
    problems = cause.errors()
    shown = "; ".join(
        f"{'.'.join(str(part) for part in p['loc']) or 'line'}: {p['msg']}" for p in problems[:4]
    )
    where = str(exc).split(":", 1)[0]
    return f"{where}: {shown} ({len(problems)} problem(s))"[:_MAX_ERROR_CHARS]


def _from_weights(
    rows: list[list[str]], instrument: str | None, run_id: str
) -> tuple[DecisionLog, tuple[datetime | None, ...]]:
    """A ``time,target_weight`` file, always labelled as written afterwards.

    Also gives each row's time as written, None for a plain date.
    """
    if instrument is None:
        raise JudgeError(
            JudgeErrorCode.USAGE,
            "a time,target_weight file does not say what it trades",
            "pass --instrument, for example --instrument binance_spot:BTCUSDT",
        )
    entries: list[DecisionRecord] = []
    written: list[datetime | None] = []
    for number, row in enumerate(rows, start=2):
        if not any(field.strip() for field in row):
            continue
        if len(row) != 2:
            raise _invalid_log(f"line {number} needs two fields, a time and a weight")
        when, weight = (field.strip() for field in row)
        try:
            share = Decimal(weight)
        except InvalidOperation:
            share = None
        if share is None or not share.is_finite() or not -1 <= share <= 1:
            raise _invalid_log(
                f"line {number} has the weight {weight!r}: write a number from -1 to 1, "
                "0.5 for half (no percent sign)"
            )
        try:
            if _PLAIN_DATE.fullmatch(when):
                # The end of the day, never its start: a day's date must not act before its close.
                instant = datetime.fromisoformat(when).replace(tzinfo=timezone.utc)
                instant, as_written = instant + timedelta(days=1), None
            else:
                instant = as_written = datetime.fromisoformat(when)
                if instrument.startswith("us_equity:") and _midnight(instant, instrument):
                    raise _invalid_log(
                        f"line {number} is stamped midnight ({when!r}), which is before that "
                        "day's open: write the date alone, as 2026-12-01, if the decision used "
                        "that day's close"
                    )
            decision = AgentDecision(
                instrument_id=instrument,
                model_id="weights-file",
                prompt_hash="none",
                run_id=run_id,
                target_weight=share,
            )
            entries.append(stamp_retrospective_decision(decision, decision_instant=instant))
            written.append(as_written)
        except (ValueError, OverflowError, DecisionLogError, CandidateContractTypeError) as exc:
            raise _invalid_log(
                f"line {number} has the time {when!r}: write 2026-12-01, or a full time with its "
                f"zone ({str(exc)[:100]})"
            ) from exc
    return DecisionLog(tuple(entries)), tuple(written)


def _midnight(written: datetime, instrument: str) -> bool:
    """00:00 as written, or in the market's own day zone."""
    zone = _NEW_YORK if instrument.startswith("us_equity:") else timezone.utc
    return time.min in (written.time(), written.astimezone(zone).time())


def _midnight_caveat(
    written: Sequence[datetime | None], instrument: str, bar: str, is_log: bool
) -> tuple[str, ...]:
    """A day written as 00:00 may have meant after its close; say how it was read.

    ``written`` holds each selected decision's time, None where only a date was given.
    """
    stamped = sum(1 for at in written if at is not None and _midnight(at, instrument))
    stock = instrument.startswith("us_equity:")
    if not stamped or (not stock and bar != "1d" and stamped != len(written)):
        return ()
    one = stamped == 1
    # A log has no plain-date form, and a recorded one is not to be edited.
    remedy = "write the time the decision was made" if is_log else "write the date alone"
    return (
        f"{plural(stamped, 'decision')} {'is' if one else 'are'} stamped midnight and "
        f"{'acts' if one else 'act'} at the first open after that time. If "
        f"{'it' if one else 'they'} used that day's close, {remedy}.",
    )


def _read_log(
    path: Path, instrument: str | None
) -> tuple[DecisionLog, str, tuple[datetime | None, ...], bool, ChainReport]:
    """The parsed log, the SHA-256 of the file's bytes, each decision's time as written (None for
    a plain date), whether it is a decision log rather than a CSV, and its hash-chain report."""
    if not path.is_file():
        raise JudgeError(
            JudgeErrorCode.LOG_NOT_FOUND, f"no file at {path}", "pass the path of a JSONL log"
        )
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8-sig")
        first_line = text.split("\n", 1)[0]
        is_log = not text or first_line.lstrip().startswith("{")
        lines = split_jsonl_lines(text) if is_log else text.splitlines()
        table = [] if is_log else list(csv.reader(lines))
    except OSError as exc:
        raise JudgeError(
            JudgeErrorCode.LOG_NOT_FOUND, f"cannot read {path}: {exc}", "fix the file's permissions"
        ) from exc
    except (UnicodeDecodeError, csv.Error) as exc:
        raise _invalid_log(str(exc)) from exc
    digest = hashlib.sha256(raw).hexdigest()
    if not is_log:
        if [name.strip().lower() for name in table[0]] not in _WEIGHTS_COLUMNS:
            raise _invalid_log(
                f"the first line is {lines[0][:120]!r}: a decisions CSV starts with "
                "time,target_weight and a decision log with a JSON object"
            )
        log, written = _from_weights(table[1:], instrument, path.stem)
        return log, digest, written, False, verify_decision_log_chain(log.entries)
    entries, times = [], []
    for number, line in enumerate(lines, start=1):
        try:
            entries.append(parse_decision_record(line, number))
            # The record keeps UTC only; the line still has the offset it was written with.
            times.append(datetime.fromisoformat(json.loads(line)["decision_instant"]))
        except DecisionLogError as exc:
            problem = _bad_line(exc)
            prefix = "" if problem.startswith("line ") else f"line {number}: "
            raise _invalid_log(prefix + problem) from exc
        except (ValueError, OverflowError, CandidateContractTypeError) as exc:
            raise _invalid_log(f"line {number}: {exc}") from exc
    chain_report = verify_decision_log_chain(entries)
    if chain_report.status is ChainStatus.TAMPERED:
        raise JudgeError(
            JudgeErrorCode.TAMPERED_LOG,
            f"line {chain_report.error_line}: {chain_report.reason}",
            "this chained decision log was modified after writing; do not edit, delete, or "
            "reorder lines",
        )
    return DecisionLog(tuple(entries)), digest, tuple(times), True, chain_report


def _stamp_files(explicit: Sequence[Path] | None, log: Path) -> tuple[Path, ...]:
    """The files named with --stamps, else the one ``rivus-judge stamp`` wrote beside the log."""
    if explicit:
        return tuple(explicit)
    beside = rfc3161.default_stamp_path(log)
    return (beside,) if beside.is_file() else ()


def _stamps_line(paths: Sequence[Path]) -> str:
    return printable(f"stamp file{'s' if len(paths) > 1 else ''}: {', '.join(map(str, paths))}")


def _load_stamps(paths: Sequence[Path]) -> tuple[AnchorEnvelope, ...]:
    envelopes: list[AnchorEnvelope] = []
    for path in paths:
        if not path.is_file():
            raise JudgeError(
                JudgeErrorCode.STAMP_MISMATCH,
                f"no stamp file at {path}",
                "pass an existing .stamps.jsonl file to --stamps",
            )
        try:
            envelopes.extend(parse_anchor_file_bytes(path.read_bytes()))
        except (OSError, AnchorError) as exc:
            raise JudgeError(
                JudgeErrorCode.STAMP_MISMATCH,
                f"{path.name}: {exc}",
                "check that the stamp file is a valid .stamps.jsonl file",
            ) from exc
    return tuple(envelopes)


def _invalid_log(problem: str) -> JudgeError:
    return JudgeError(
        JudgeErrorCode.INVALID_LOG,
        problem[:_MAX_ERROR_CHARS],
        "run rivus-judge --help for the format",
    )


def _period_end(until: _Until | None, first: datetime) -> datetime:
    now = datetime.now(timezone.utc)
    if first > now:
        raise JudgeError(
            JudgeErrorCode.NOT_ENOUGH_BARS,
            "the earliest decision can only be acted on in the future "
            f"(the later of decision_instant and recorded_at): {first.isoformat()}",
            "check decision_instant and recorded_at in the log",
        )
    if until is None:
        return now
    if until.at > now:
        raise JudgeError(
            JudgeErrorCode.BAD_UNTIL,
            f"--until {until.typed} is in the future",
            "drop --until to score up to the last closed bar",
        )
    if until.at <= first:
        raise JudgeError(
            JudgeErrorCode.BAD_UNTIL,
            f"--until {until.typed}: the period ends before the first decision can act",
            "pass a later --until, or drop it",
        )
    return until.at


def _json_result(
    result: JudgeResult, chart: Path, banner: str | None, stamp_files: Sequence[Path]
) -> str:
    body = asdict(result)
    del body["curve"], body["trade_marks"]
    body["costs"]["capital"] = str(result.costs.capital)
    body.update(
        ok=True,
        start=result.start.isoformat(),
        end=result.end.isoformat(),
        wiped_out_at=None if result.wiped_out_at is None else result.wiped_out_at.isoformat(),
        earliest_anchor_at=(
            None if result.earliest_anchor_at is None else result.earliest_anchor_at.isoformat()
        ),
        chain_status=result.chain_status.value,
        anchor_status=result.anchor_status.value,
        claims_recorded_live=result.claims_recorded_live,
        time_verified=result.time_verified,
        enough_trades=result.enough_trades,
        caveats=caveats(result),
        made_up_sample=banner is not None,
        chart=str(chart),
        stamp_files=[str(path) for path in stamp_files],
    )
    return json.dumps(body, sort_keys=True) + "\n"


def _stamp_unavailable(exc: Exception) -> JudgeError:
    return JudgeError(
        JudgeErrorCode.STAMP_FAILED,
        str(exc),
        "check your network connection and that the openssl program is installed, then retry",
    )


def _run_stamp(argv: Sequence[str]) -> str:
    parser = _Parser(
        prog="rivus-judge stamp",
        allow_abbrev=False,
        description="Have a public time-stamping authority sign a chained log's head hash "
        "(only the bare SHA-256 is sent).",
    )
    parser.add_argument("log", type=Path, help="chained decision log (JSONL)")
    parser.add_argument(
        "--out", type=Path, help="stamp file to append to (default: <log>.stamps.jsonl)"
    )
    parser.add_argument(
        "--tsa",
        default=rfc3161.DEFAULT_TSA_URL,
        help=f"RFC 3161 time-stamping authority URL; default {rfc3161.DEFAULT_TSA_URL}",
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)
    if not args.log.is_file():
        raise JudgeError(
            JudgeErrorCode.LOG_NOT_FOUND, f"no file at {args.log}", "pass the path of a JSONL log"
        )
    target = rfc3161.default_stamp_path(args.log) if args.out is None else args.out
    if rfc3161.is_same_path(args.log, target):
        raise JudgeError(
            JudgeErrorCode.USAGE,
            f"--out {target} is the decision log itself; writing a stamp there would corrupt "
            "the log",
            "pass a separate --out path, or omit --out to use <log>.stamps.jsonl",
        )
    try:
        envelope, signed_at = rfc3161.stamp_decision_log(
            args.log, stamp_path=target, tsa_url=args.tsa
        )
    except TamperedDecisionLogError as exc:
        raise JudgeError(
            JudgeErrorCode.TAMPERED_LOG,
            str(exc),
            "this chained decision log was modified after writing; do not edit, delete, or "
            "reorder lines",
        ) from exc
    except DecisionLogError as exc:
        raise _invalid_log(str(exc)) from exc
    except (rfc3161.AnchorNetworkError, rfc3161.AnchorToolError) as exc:
        raise _stamp_unavailable(exc) from exc
    except AnchorError as exc:
        raise JudgeError(
            JudgeErrorCode.STAMP_FAILED,
            str(exc),
            "the authority's answer did not check out; retry or pass another --tsa",
        ) from exc
    if args.json:
        return (
            json.dumps(
                {
                    "ok": True,
                    "log": str(args.log),
                    "stamp_file": str(target),
                    "seq": envelope.seq,
                    "entry_hash": envelope.digest,
                    "signed_at": signed_at.isoformat(),
                },
                sort_keys=True,
            )
            + "\n"
        )
    return (
        f"stamped head seq {envelope.seq} ({envelope.digest})\n"
        f"requested from {printable(args.tsa)}; the token is signed for "
        f"{signed_at:%Y-%m-%d %H:%M:%S} UTC\n"
        f"stamp file: {printable(str(target))}\n"
        f"check: rivus-judge verify {printable(str(args.log))} --stamps {printable(str(target))}\n"
    )


@dataclass(frozen=True)
class _VerifyOutput:
    log_path: Path
    digest: str
    whole: DecisionLog
    selected: DecisionLog
    chain_report: ChainReport
    stamp_files: tuple[Path, ...]
    verification: AnchorVerification
    no_bars: bool


def _verify_parser() -> _Parser:
    parser = _Parser(
        prog="rivus-judge verify",
        allow_abbrev=False,
        description="Verify a decision log hash chain and which decisions were stamped before "
        "the bars that score them.",
    )
    parser.add_argument("log", type=Path, help="decision log (JSONL)")
    parser.add_argument(
        "--stamps",
        action="append",
        type=Path,
        help="stamp file; repeatable; default <log>.stamps.jsonl when it exists",
    )
    parser.add_argument("--bar", choices=tuple(BAR_INTERVALS), help="default 1h; stocks are 1d")
    parser.add_argument(
        "--bars",
        type=Path,
        help="price CSV to check pre-bar commitment (offline; required for non-Binance logs "
        "unless --no-bars)",
    )
    parser.add_argument("--until", type=_instant, help="end of the price period")
    parser.add_argument("--allow-gaps", action="store_true", help="allow price gaps when checking")
    parser.add_argument(
        "--no-bars",
        action="store_true",
        help="skip price lookup; check chain and stamp signatures only (offline, no pre-bar proof)",
    )
    parser.add_argument("--instrument", help="instrument to select from a mixed log")
    parser.add_argument("--run-id", help="run to select from a mixed log")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    return parser


def _verify_fill_opens(
    args: argparse.Namespace, log: DecisionLog
) -> tuple[datetime | None, ...] | None:
    if args.no_bars and args.bars is not None:
        raise JudgeError(
            JudgeErrorCode.USAGE,
            "cannot combine --bars with --no-bars",
            "pass --bars FILE to check pre-bar timing, or --no-bars to skip bar checks",
        )
    if args.no_bars:
        return None
    instrument_id = log.instruments[0]
    if args.bars is None and not instrument_id.startswith("binance_spot:"):
        raise JudgeError(
            JudgeErrorCode.UNSUPPORTED_INSTRUMENT,
            f"no price source for {instrument_id!r} to check pre-bar timing",
            "pass --bars FILE to check pre-bar timing, or --no-bars to check chain and "
            "stamp signatures only",
        )
    first = min(visible_instant(entry) for entry in log.entries)
    until = _period_end(args.until, first)
    bar = args.bar or ("1h" if instrument_id.startswith("binance_spot:") else "1d")
    end = None if args.until is None else until
    prices = load_prices(instrument_id, first, end, bar, PriceOptions(args.bars, args.allow_gaps))
    return decision_fill_opens(log.entries, prices.opens) if len(prices.opens) >= 2 else None


def _verify_json(out: _VerifyOutput) -> str:
    verification = out.verification
    return (
        json.dumps(
            {
                "ok": True,
                "log_sha256": out.digest,
                "entries": len(out.whole.entries),
                "selected_decisions": len(out.selected.entries),
                "chain_status": out.chain_report.status.value,
                "chain_head": out.chain_report.head_hash,
                "stamp_files": [str(path) for path in out.stamp_files],
                "anchor_status": verification.status.value,
                "anchors_verified": verification.anchors_verified,
                "earliest_anchor_at": (
                    None
                    if verification.earliest_attested_at is None
                    else verification.earliest_attested_at.isoformat()
                ),
                "decisions_scored": verification.scored_decisions,
                "decisions_proven_before_bar": verification.decisions_proven_before_bar,
                "decisions_anchored_after_bar": verification.decisions_anchored_after_bar,
                "decisions_unanchored": verification.decisions_unanchored,
                "verified_anchors": [
                    {
                        "digest": a.digest,
                        "covers_through_seq": a.covers_through_index,
                        "signed_at": a.attested_at.isoformat(),
                    }
                    for a in verification.verified_anchors
                ],
            },
            sort_keys=True,
        )
        + "\n"
    )


def _verify_text(out: _VerifyOutput) -> str:
    verification = out.verification
    lines = [
        f"log: {printable(str(out.log_path))} (sha256 {out.digest})",
        (
            f"chain: intact ({out.chain_report.entries_checked} entries, "
            f"head {out.chain_report.head_hash})"
            if out.chain_report.status is ChainStatus.INTACT
            else f"chain: none ({len(out.whole.entries)} legacy v1 entries, unproven)"
        ),
    ]
    if out.stamp_files:
        lines.append(_stamps_line(out.stamp_files))
    if not verification.verified_anchors:
        lines.append("stamp: none (timestamps are self-declared and unproven)")
    for anchor in verification.verified_anchors:
        lines.append(
            f"stamp: token signed {anchor.attested_at:%Y-%m-%d %H:%M:%S} UTC "
            f"covers entries 0..{anchor.covers_through_index}"
        )
    if verification.verified_anchors and verification.scored_decisions:
        lines.append(
            f"pre-bar proof: {verification.decisions_proven_before_bar} of "
            f"{verification.scored_decisions} scored decisions provably committed before "
            f"their bars opened ({verification.decisions_anchored_after_bar} stamped after, "
            f"{verification.decisions_unanchored} not covered)"
        )
    elif verification.verified_anchors:
        reason = (
            "bars skipped with --no-bars"
            if out.no_bars
            else "no scored decisions against closed bars"
        )
        lines.append(
            f"pre-bar proof: unscored ({reason}; signature verified only, pre-bar timing not "
            "checked)"
        )
    return "\n".join(lines) + "\n"


def _run_verify(argv: Sequence[str]) -> str:
    args = _verify_parser().parse_args(argv)
    whole, digest, _times, is_log, chain_report = _read_log(args.log, args.instrument)
    if not is_log:
        raise _invalid_log("verify expects a JSONL decision log, not a CSV")
    log = select_decisions(whole, args.instrument, args.run_id)
    selected_indices = tuple(
        idx
        for idx, entry in enumerate(whole.entries)
        if (entry.instrument_id, entry.run_id) == (log.instruments[0], log.run_ids[0])
    )
    stamp_files = _stamp_files(args.stamps, args.log)
    envelopes = _load_stamps(stamp_files)
    fill_opens = _verify_fill_opens(args, log)
    try:
        verification = verify_log_anchors(
            whole,
            envelopes,
            rfc3161.verify_timestamp,
            selected_indices=selected_indices,
            fill_opens=fill_opens,
        )
    except rfc3161.AnchorToolError as exc:
        raise _stamp_unavailable(exc) from exc
    except AnchorError as exc:
        raise JudgeError(
            JudgeErrorCode.STAMP_MISMATCH,
            str(exc),
            "check that the stamp file matches this exact decision log and was not rebuilt "
            "or truncated after stamping",
        ) from exc
    out = _VerifyOutput(
        args.log, digest, whole, log, chain_report, stamp_files, verification, args.no_bars
    )
    return _verify_json(out) if args.json else _verify_text(out)


def run(argv: Sequence[str]) -> str:
    """Parse ``argv``, score or verify the log, and return what to print."""
    if argv and argv[0] == "demo":
        return judge_demo.run_demo(list(argv[1:]))
    if argv and argv[0] in ("stamp", "verify"):
        cmd, rest = argv[0], argv[1:]
        return _run_stamp(rest) if cmd == "stamp" else _run_verify(rest)
    args = _parser().parse_args(argv)
    whole, digest, times, is_log, chain_report = _read_log(args.log, args.instrument)
    stamp_files = _stamp_files(args.stamps, args.log)
    envelopes = _load_stamps(stamp_files)
    log = select_decisions(whole, args.instrument, args.run_id)
    if not args.allow_short:
        refuse_shorts(log)
    chosen = [
        at
        for entry, at in zip(whole.entries, times, strict=True)
        if (entry.instrument_id, entry.run_id) == (log.instruments[0], log.run_ids[0])
    ]
    selected_indices = tuple(
        idx
        for idx, entry in enumerate(whole.entries)
        if (entry.instrument_id, entry.run_id) == (log.instruments[0], log.run_ids[0])
    )
    chart = chart_path(args.chart, args.log)
    first = min(visible_instant(entry) for entry in log.entries)
    if first < _EARLIEST:
        raise JudgeError(
            JudgeErrorCode.NOT_ENOUGH_BARS,
            f"the first decision is dated {first.date()}, before any price history here",
            "check the dates in the decisions file",
        )
    if not is_log and first > datetime.now(timezone.utc):
        # A plain date acts after its day, so name the date the user typed.
        _, written = min(
            zip(log.entries, chosen, strict=True), key=lambda pair: visible_instant(pair[0])
        )
        day, why = (
            (first - timedelta(days=1), ": a plain date acts after that day")
            if written is None
            else (first, "")
        )
        raise JudgeError(
            JudgeErrorCode.NOT_ENOUGH_BARS,
            f"the first decision, dated {day.date()}, cannot be acted on yet{why}",
            "run again after that day ends, or check the date",
        )
    until = _period_end(args.until, first)
    instrument_id = log.instruments[0]
    bar = args.bar or ("1h" if instrument_id.startswith("binance_spot:") else "1d")
    # A price file that stops earlier than now ends the period, unless --until says otherwise.
    end = None if args.until is None else until
    prices = load_prices(instrument_id, first, end, bar, PriceOptions(args.bars, args.allow_gaps))
    if midnight := _midnight_caveat(chosen, instrument_id, bar, is_log):
        prices = replace(prices, caveats=(*prices.caveats, *midnight))
    read_notes = (_PLAIN_DATE_NOTE,) if None in chosen else ()
    selection = Selection(
        log,
        digest,
        len(whole.run_ids),
        args.until is not None,
        read_notes,
        chain_status=chain_report.status,
        chain_head=chain_report.head_hash,
        anchor_envelopes=envelopes,
        whole_log=whole,
        selected_indices=selected_indices,
    )
    try:
        result = judge(
            selection,
            prices,
            bar,
            Costs(args.capital, args.fee_bps, args.slippage_bps),
            verify_timestamp=rfc3161.verify_timestamp,
        )
    except rfc3161.AnchorToolError as exc:
        raise _stamp_unavailable(exc) from exc
    made_up = any(entry.model_id == MADE_UP_MODEL_ID for entry in log.entries)
    banner = MADE_UP_BANNER if made_up else None
    try:
        chart.write_text(render_svg(result, banner), encoding="utf-8")
    except OSError as exc:
        raise JudgeError(
            JudgeErrorCode.BAD_CHART_PATH, f"cannot write the chart: {exc}", "pass --chart PATH"
        ) from exc
    if args.json:
        return _json_result(result, chart, banner, stamp_files)
    stamps = f"{_stamps_line(stamp_files)}\n" if stamp_files else ""
    return render_text(result, banner) + stamps + printable(f"chart: {chart}") + "\n"


def _refusal(error: JudgeError, as_json: bool) -> int:
    if as_json:
        body = {"code": error.code.value, "message": error.message, "fix": error.fix}
        sys.stdout.write(json.dumps({"ok": False, "error": body}) + "\n")
    else:
        text = f"error [{error.code.value}]: {printable(error.message)}"
        sys.stderr.write(f"{text}\n  fix: {printable(error.fix)}\n")
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else list(argv)
    compose_local()
    # Engine warnings are about its own internals; anything a user must know is in the result.
    engine_logs = logging.getLogger("rivus")
    previous_level = engine_logs.level
    engine_logs.setLevel(logging.CRITICAL)
    try:
        sys.stdout.write(run(arguments))
    except JudgeError as exc:
        return _refusal(exc, "--json" in arguments)
    except _UNEXPECTED as exc:  # an agent gets the same error shape, never a trace
        unexpected = JudgeError(
            JudgeErrorCode.INTERNAL,
            f"{type(exc).__name__}: {str(exc)[:_MAX_ERROR_CHARS]}",
            "report this with your log",
        )
        return _refusal(unexpected, "--json" in arguments)
    finally:
        engine_logs.setLevel(previous_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

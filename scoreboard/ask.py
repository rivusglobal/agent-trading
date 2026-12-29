"""Ask one model one question: the prompt, the call, the answer, and a safe copy of the reply."""

from __future__ import annotations

import http.client
import json
import math
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, overload

from rivus.adapters.binance.client import BinanceClient
from rivus.adapters.local.judge_prices import BINANCE_US_URL
from rivus.core.market_data.client import Bar
from scoreboard.plan import Agent, Plan

Post = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]
PROMPT_CHARS_PER_TOKEN = 1.5
RAW_LIMIT = 100_000
REASON_LIMIT = 500
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)")
_SECRET_VALUE = re.compile(
    r"Bearer\s+\S+|sk-[A-Za-z0-9_-]{16,}|\buser_[A-Za-z0-9_-]{8,}|[\w.+-]+@[\w-]+\.[\w.-]+",
    re.IGNORECASE,
)
_URL_USERINFO = re.compile(r"([a-z][a-z0-9+.-]*://)([^/\s@\"']+)@", re.IGNORECASE)
_QUERY_SECRET = re.compile(
    r"([?&](?:api_key|apikey|token|key|access_token|secret|auth)=)([^&\s\"']+)", re.IGNORECASE
)
_UNICODE_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
_ACCOUNT_KEYS = {
    "user_id",
    "user",
    "email",
    "account_id",
    "organization_id",
    "org_id",
    "api_key",
    "authorization",
}


def http_post(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def fetch_closed_bars(plan: Plan, now: datetime) -> list[Bar]:
    """The last ``history_bars`` bars that had closed at ``now``, with no gap."""
    step = timedelta(seconds=plan.bar_seconds)
    stamp = int(now.timestamp()) // plan.bar_seconds * plan.bar_seconds
    boundary = datetime.fromtimestamp(stamp, timezone.utc)
    bars = BinanceClient(rest_base_url=BINANCE_US_URL).get_historical_bars(
        plan.instrument,
        boundary - plan.history_bars * step,
        boundary + timedelta(seconds=1),
        plan.bar,
    )
    bars = [bar for bar in bars if bar.timestamp + step <= now]
    expected = [boundary - step * (plan.history_bars - i) for i in range(plan.history_bars)]
    if [bar.timestamp for bar in bars] != expected:
        raise ValueError(f"expected {plan.history_bars} consecutive closed bars, got {len(bars)}")
    return bars


def render_prompt(plan: Plan, bars: list[Bar], last_choice: Decimal | None) -> str:
    as_of = bars[-1].timestamp + timedelta(seconds=plan.bar_seconds)
    rows = "\n".join(
        f"{b.timestamp:%Y-%m-%d %H:%M} {b.open:.2f} {b.high:.2f} {b.low:.2f} {b.close:.2f} "
        f"{b.volume:.3f}"
        for b in bars
    )
    hours = plan.slot_seconds // 3600
    return plan.prompt_template.format(
        capital=plan.capital,
        every=f"{hours} hours" if hours else f"{plan.slot_seconds // 60} minutes",
        fee_pct=f"{plan.fee_bps / 100:g}",
        slippage_pct=f"{plan.slippage_bps / 100:g}",
        as_of=f"{as_of:%Y-%m-%d %H:%M}",
        last_choice=plan.last_choice_none
        if last_choice is None
        else plan.last_choice_some.format(choice=f"{last_choice:f}"),
        bars_count=len(bars),
        bar=plan.bar,
        rows=rows,
    )


def call_ceiling_usd(plan: Plan, agent: Agent, prompt: str) -> float:
    """The most one call can cost: a generous prompt size plus every allowed output token."""
    tokens_in = len(prompt) / PROMPT_CHARS_PER_TOKEN
    tokens_out = plan.request["max_tokens"]
    ceiling = (tokens_in * agent.usd_per_mtok_in + tokens_out * agent.usd_per_mtok_out) / 1e6
    if not math.isfinite(ceiling) or ceiling <= 0:
        raise ValueError(f"call ceiling must be positive and finite, got {ceiling!r}")
    return ceiling


class AnswerError(Exception):
    def __init__(self, status: str, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def parse_answer(text: object) -> tuple[Decimal, str]:
    """The number on the first line (0 to 1), and the rest as the reason. Only line one counts."""
    first, _, rest = (text if isinstance(text, str) else "").strip().partition("\n")
    shown = first.strip()
    if not _NUMBER.fullmatch(shown):
        raise AnswerError("unreadable", f"first line is not a single number: {shown[:80]!r}")
    weight = Decimal(shown)
    if not 0 <= weight <= 1:
        raise AnswerError("out_of_range", f"{shown} is outside 0 to 1")
    return (Decimal(0) if weight == 0 else weight), rest.strip()[:REASON_LIMIT]


def _scrub_embedded_json(text: str, depth: int) -> str:
    if depth >= 4 or ("{" not in text and "[" not in text):
        return text
    decoder = json.JSONDecoder()
    out: list[str] = []
    pos = 0
    while pos < len(text):
        next_obj = text.find("{", pos)
        next_arr = text.find("[", pos)
        candidates = [i for i in (next_obj, next_arr) if i != -1]
        if not candidates:
            out.append(text[pos:])
            break
        start = min(candidates)
        out.append(text[pos:start])
        try:
            parsed, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            out.append(text[start])
            pos = start + 1
            continue
        out.append(json.dumps(scrub(parsed, _depth=depth + 1)))
        pos = end
    return "".join(out)


def _scrub_str(text: str, depth: int) -> str:
    cleaned = _scrub_embedded_json(text, depth)
    if "\\u" in cleaned:
        cleaned = _UNICODE_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), cleaned)
    cleaned = _URL_USERINFO.sub(r"\1[removed]@", cleaned)
    cleaned = _QUERY_SECRET.sub(r"\1[removed]", cleaned)
    return _SECRET_VALUE.sub("[removed]", cleaned)


@overload
def scrub(value: str, _depth: int = 0) -> str: ...


@overload
def scrub(value: dict[str, object], _depth: int = 0) -> dict[str, object]: ...


@overload
def scrub(value: list[object], _depth: int = 0) -> list[object]: ...


@overload
def scrub(value: object, _depth: int = 0) -> object: ...


def scrub(value: object, _depth: int = 0) -> object:
    """Copy of a reply with account details removed: the account keys and anything that looks
    like an account id, an e-mail address, URL credentials or an API key."""
    if isinstance(value, dict):
        return {
            k: scrub(v, _depth=_depth + 1)
            for k, v in value.items()
            if not (isinstance(k, str) and k.lower() in _ACCOUNT_KEYS)
        }
    if isinstance(value, list):
        return [scrub(item, _depth=_depth + 1) for item in value]
    if isinstance(value, str):
        return _scrub_str(value, _depth)
    return value


def _valid_cost(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    cost = float(value)
    return cost if math.isfinite(cost) and cost >= 0 else None


@dataclass(frozen=True)
class Attempt:
    status: str
    detail: str
    weight: Decimal | None = None
    reason: str = ""
    cost_usd: float = 0.0
    event: dict[str, Any] = field(default_factory=dict)


def ask(plan: Plan, agent: Agent, prompt: str, api_key: str | None, post: Post) -> Attempt:
    body = {
        "model": agent.model,
        "messages": [{"role": "user", "content": prompt}],
        "usage": {"include": True},
        **plan.request,
    }
    if plan.reasoning is not None:
        body["reasoning"] = plan.reasoning
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    ceiling = call_ceiling_usd(plan, agent, prompt)
    try:
        status, raw = post(
            f"{plan.endpoint}/chat/completions",
            headers,
            json.dumps(body).encode(),
            plan.call_timeout_seconds,
        )
    except TimeoutError as exc:
        return Attempt("timeout", scrub(str(exc) or "timed out"), cost_usd=ceiling)
    except (OSError, http.client.HTTPException) as exc:
        detail = scrub(f"{type(exc).__name__}: {exc}")
        return Attempt("network", detail, cost_usd=ceiling)
    return _read_reply(status, raw.decode("utf-8", errors="replace"), ceiling)


def _read_reply(status: int, text: str, ceiling: float) -> Attempt:
    non_json_cost = ceiling if status == 200 else 0.0
    try:
        reply = json.loads(text)
    except json.JSONDecodeError:
        return Attempt(
            "bad_response",
            f"HTTP {status}, not JSON",
            cost_usd=non_json_cost,
            event={"http_status": status},
        )
    if not isinstance(reply, dict):
        return Attempt(
            "bad_response",
            f"HTTP {status}, not an object",
            cost_usd=non_json_cost,
            event={"http_status": status},
        )
    safe = scrub(reply)
    raw_usage = safe.get("usage")
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    failed = status != 200 or "error" in safe
    reported = usage.get("cost")
    parsed_cost = _valid_cost(reported)
    cost_warn = ""
    if reported is None:
        cost = 0.0 if failed else ceiling
    elif parsed_cost is None:
        cost = ceiling
        cost_warn = f" (invalid reported cost {reported!r}, charged ceiling)"
    else:
        cost = parsed_cost
    if failed:
        kept = {k: safe[k] for k in ("error", "id", "model", "provider", "usage") if k in safe}
        event = {"http_status": status, "raw": json.dumps(kept)}
        return Attempt(
            "http_error",
            f"HTTP {status}: {str(safe.get('error'))[:200]}{cost_warn}",
            cost_usd=cost,
            event=event,
        )
    choices = safe.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return Attempt(
            "bad_response",
            f"HTTP {status}, missing choices list{cost_warn}",
            cost_usd=cost,
            event={"http_status": status, "raw": json.dumps(safe)[:RAW_LIMIT]},
        )
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        return Attempt(
            "bad_response",
            f"HTTP {status}, missing message object{cost_warn}",
            cost_usd=cost,
            event={"http_status": status, "raw": json.dumps(safe)[:RAW_LIMIT]},
        )
    event = {
        "http_status": status,
        "raw": json.dumps(safe)[:RAW_LIMIT],
        "served_model": safe.get("model"),
        "provider": safe.get("provider"),
        "usage": safe.get("usage"),
        "finish_reason": choice.get("finish_reason"),
    }
    if cost_warn:
        event["cost_warning"] = cost_warn.strip()
    try:
        weight, reason = parse_answer(message.get("content"))
    except AnswerError as exc:
        cut = " (cut off at max_tokens)" if event["finish_reason"] == "length" else ""
        return Attempt(exc.status, exc.detail + cut + cost_warn, cost_usd=cost, event=event)
    return Attempt("ok", cost_warn.strip(), weight, reason, cost, event)

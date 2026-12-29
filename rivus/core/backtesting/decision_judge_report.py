"""The words and the self-contained SVG chart for a :class:`JudgeResult`."""

from __future__ import annotations

import math
from bisect import bisect_right
from typing import Final
from xml.sax.saxutils import escape

from rivus.core.backtesting.decision_judge import (
    COUNTED_CHANGE,
    MIN_POSITION_CHANGES,
    Costs,
    JudgeResult,
    plural,
)
from rivus.core.contracts.decision_log import ChainStatus
from rivus.core.contracts.decision_log_anchor import AnchorStatus

_AGENT_COLOR: Final[str] = "#2563eb"
_HOLD_COLOR: Final[str] = "#8a8a85"
_WARN_COLOR: Final[str] = "#b91c1c"
_WIDTH: Final[int] = 640
_MARGIN: Final[int] = 16
_LEFT: Final[int] = 80
_RIGHT: Final[int] = 20
_HEAD_LINE: Final[int] = 30
_BIG_LINE: Final[int] = 42
_BANNER_HEIGHT: Final[int] = 40
_PLOT_HEIGHT: Final[int] = 330
_WARNING_LINE: Final[int] = 25
# Characters that fit between the margins at the 19px and 24px bold sizes.
_TEXT_CHARS: Final[int] = 62
_VERDICT_CHARS: Final[int] = 44
_QUOTES: Final[tuple[str, ...]] = ("USDT", "USDC", "BUSD", "USD", "BTC", "ETH")


def printable(text: str) -> str:
    """Log-supplied text with control characters shown, never obeyed."""
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in text)


def _pct(value: float) -> str:
    text = f"{value * 100:+.2f}%"
    return "0.00%" if text[1:] == "0.00%" else text


def _rate(bps: float) -> str:
    return f"{bps / 100:g}%"


def _when(result: JudgeResult) -> str:
    return (
        f"{result.start:%Y-%m-%d %H:%M} to {result.end:%Y-%m-%d %H:%M} UTC, "
        f"{result.bars} x {result.bar} bars, {plural(result.decisions, 'decision')}"
    )


def _verdict(result: JudgeResult) -> str:
    if not result.enough_trades:
        return (
            "TOO FEW DECISIONS TO CONCLUDE ANYTHING: "
            f"{plural(result.counted_changes, 'position change')} of {COUNTED_CHANGE:.0%} of the "
            f"account or more, under {MIN_POSITION_CHANGES}."
        )
    return "One instrument over one period. This is not evidence of skill on its own."


def _unproven(result: JudgeResult) -> int:
    return result.decisions_scored - result.decisions_proven_before_bar


def _provenance(result: JudgeResult) -> str:
    when = (
        ""
        if result.earliest_anchor_at is None
        else f"; earliest signed time {result.earliest_anchor_at:%Y-%m-%d %H:%M:%S} UTC"
    )
    if result.anchor_status is AnchorStatus.VERIFIED and result.decisions_scored > 0:
        return (
            f"TIME-PROVEN BEFORE BAR ({result.decisions_proven_before_bar} of "
            f"{result.decisions_scored} scored decisions covered by a signed timestamp from before "
            f"their bars opened{when}; hash chain intact). Does not rule out hidden losing runs, "
            "gaps, or a log cut short at its best moment."
        )
    if result.anchor_status is AnchorStatus.PARTIAL:
        return (
            f"NOT FULLY TIME-PROVEN: {_unproven(result)} of {result.decisions_scored} scored "
            "decisions have no signed time from before their bar opened "
            f"({result.decisions_anchored_after_bar} stamped late, "
            f"{result.decisions_unanchored} never stamped). The author could have known what "
            "happened next, and the result may rest on exactly these decisions."
        )
    if result.anchor_status is AnchorStatus.AFTERWARDS:
        if result.decisions_written_afterwards:
            return (
                f"WRITTEN AFTERWARDS ({result.decisions_written_afterwards} of {result.decisions} "
                f"decisions) and STAMPED AFTERWARDS (0 of {result.decisions_scored} decisions "
                f"stamped before their scored bars opened{when}). The author could have known "
                "what happened next."
            )
        return (
            f"STAMPED AFTERWARDS (0 of {result.decisions_scored} decisions stamped before their "
            f"scored bars opened{when}). The log claims it was recorded live, but the signed "
            "time is after the bars opened."
        )
    if result.anchor_status is AnchorStatus.UNSCORED:
        if result.decisions_written_afterwards:
            return (
                f"WRITTEN AFTERWARDS ({result.decisions_written_afterwards} of {result.decisions} "
                f"decisions) and NOT TIME-PROVEN (NO SCORED DECISIONS: signature checked "
                f"out{when}, but 0 decisions were scored against closed bars)."
            )
        return (
            f"NOT TIME-PROVEN (NO SCORED DECISIONS): signature checked out{when}, but 0 "
            "decisions were scored against closed bars so pre-bar timing could not be checked."
        )
    if result.decisions_written_afterwards:
        chain_note = (
            " Hash chain is intact, with no external stamp."
            if result.chain_status is ChainStatus.INTACT
            else " Legacy unchained log with no external stamp."
        )
        return (
            f"WRITTEN AFTERWARDS ({result.decisions_written_afterwards} of {result.decisions} "
            f"decisions). The author could have known what happened next.{chain_note}"
        )
    if not result.lines_in_time_order:
        return "NOT RECORDED LIVE: the lines are not in the order they would have been written."
    if result.chain_status is ChainStatus.INTACT:
        return (
            "NOT TIME-PROVEN (NO EXTERNAL STAMP): the log says it was recorded live and its hash "
            "chain is intact, but no signed timestamp covers these decisions. The entire "
            "chain could have been written afterwards."
        )
    return (
        "UNPROVEN (legacy log without a hash chain or external stamp): the log says it was "
        "recorded live, but timestamps can be typed and lines edited or deleted."
    )


def _chain_summary(result: JudgeResult) -> str:
    if result.chain_status is ChainStatus.INTACT and result.chain_head is not None:
        return f"chain: intact (head {result.chain_head})"
    return "chain: none (legacy v1 log, unproven)"


def _stamp_summary(result: JudgeResult) -> str:
    if result.anchor_status is AnchorStatus.UNANCHORED:
        return "stamp: none covering these decisions (unproven)"
    earliest = (
        ""
        if result.earliest_anchor_at is None
        else f", earliest signed time {result.earliest_anchor_at:%Y-%m-%d %H:%M:%S} UTC"
    )
    if result.anchor_status is AnchorStatus.UNSCORED:
        return f"stamp: unscored (signature verified, 0 scored decisions checked{earliest})"
    return (
        f"stamp: {result.anchor_status.value} "
        f"({result.decisions_proven_before_bar}/{result.decisions_scored} decisions before bar"
        f"{earliest})"
    )


def headline_caveats(result: JudgeResult) -> list[str]:
    """What must travel with the two headline numbers."""
    lines = [_verdict(result), _provenance(result)]
    lines.extend(result.price_caveats)
    if result.wiped_out_at is not None:
        lines.append(
            f"WIPED OUT: the account reached zero at {result.wiped_out_at:%Y-%m-%d %H:%M} UTC."
        )
    if result.final_position and result.wiped_out_at is None:
        lines.append(
            "Still holding a position: valued at the last close, the cost of selling not charged."
        )
    lines.extend(f"PRICE GAP: {gap}. Nothing traded or was filled in there." for gap in result.gaps)
    if result.runs_in_file > 1:
        lines.append(f"One of {result.runs_in_file} runs in this file.")
    defaults = Costs()
    if (result.costs.fee_bps, result.costs.slippage_bps) != (
        defaults.fee_bps,
        defaults.slippage_bps,
    ):
        lines.append(
            f"COSTS CHANGED from the default: fee {_rate(result.costs.fee_bps)}, "
            f"slippage {_rate(result.costs.slippage_bps)}."
        )
    if result.end_chosen:
        lines.append("The end date was chosen with --until.")
    return lines


def _other_caveats(result: JudgeResult) -> list[str]:
    lines = []
    if result.short_trades:
        lines.append(
            "Short positions (selling what you do not own) were simulated with no borrowing cost "
            "and no forced closing."
        )
    lines.extend(f"Note: {note}." for note in result.notes)
    return lines


def caveats(result: JudgeResult) -> list[str]:
    return [*headline_caveats(result), *_other_caveats(result)]


def assumptions(result: JudgeResult) -> str:
    return (
        f"Each trade pays a {_rate(result.costs.fee_bps)} fee and gets a price "
        f"{_rate(result.costs.slippage_bps)} worse than quoted (slippage). Start "
        f"{result.costs.capital:,.0f}. The period starts at the run's earliest decision. An order "
        "is sized once, from the last closing price, to at most the whole account; it trades from "
        "the next bar's opening price, no more than that bar's volume, and is trimmed if a fill "
        "would push gross exposure above the whole account. A new target (the share of "
        "the account to hold) cancels what is left of the old order; repeating a target does not "
        f"trade. Prices: {printable(result.price_source)}."
    )


def render_text(result: JudgeResult, banner: str | None) -> str:
    lines = [] if banner is None else [printable(banner), ""]
    lines += [
        printable(f"{result.instrument_id}  run {result.run_id}"),
        _when(result),
        "",
        f"{'':22}{'agent':>10}{'buy & hold':>13}",
        f"{'return after costs':22}{_pct(result.agent_return):>10}"
        f"{_pct(result.buy_and_hold_return):>13}",
        f"{'largest drop':22}{_pct(-result.agent_max_drawdown):>10}"
        f"{_pct(-result.buy_and_hold_max_drawdown):>13}",
        f"{'trades':22}{result.trades:>10}{result.buy_and_hold_trades:>13}",
        f"agent costs paid: {result.fees_paid + result.slippage_paid:,.2f} "
        f"(fees {result.fees_paid:,.2f}, slippage {result.slippage_paid:,.2f})",
        "",
        *(printable(line) for line in caveats(result)),
        assumptions(result),
        f"log sha256: {result.log_sha256}",
        _chain_summary(result),
        _stamp_summary(result),
    ]
    return "\n".join(lines) + "\n"


def pair_name(instrument_id: str) -> str:
    """``binance_spot:BTCUSDT`` as a person reads it: ``BTC/USDT``."""
    venue, _, symbol = instrument_id.rpartition(":")
    for quote in _QUOTES if venue == "binance_spot" else ():
        if symbol.endswith(quote) and len(symbol) > len(quote):
            return f"{symbol.removesuffix(quote)}/{quote}"
    return symbol


def axis_ticks(low: float, high: float) -> list[float]:
    """Round steps (1, 2, 2.5 or 5 times a power of ten) covering ``[low, high]``."""
    raw = (high - low or 0.01) / 5
    power = 10.0 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw)
    first, last = math.floor(low / step), math.ceil(high / step)
    last = max(last, first + 1)  # a flat result still needs an axis with height
    return [i * step for i in range(first, last + 1)]


def _y(value: float, low: float, high: float, top: int) -> float:
    return top + _PLOT_HEIGHT * (high - value) / (high - low)


def _polyline(ys: list[float], xs: list[float], color: str) -> str:
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))
    return f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{points}"/>'


def _marker(x: float, y: float, bought: bool) -> str:
    """Up triangle below the line for a buy, down triangle above it for a sell."""
    tip, base = (y + 4, y + 18) if bought else (y - 4, y - 18)
    color = "#15803d" if bought else _WARN_COLOR
    return (
        f'<path d="M{x:.1f},{tip:.1f} L{x - 8:.1f},{base:.1f} L{x + 8:.1f},{base:.1f} Z" '
        f'fill="{color}" stroke="#ffffff"/>'
    )


def _text(x: float, y: float, body: str, extra: str = "") -> str:
    return f'<text x="{x:.0f}" y="{y:.0f}" {extra}>{escape(printable(body))}</text>'


def _wrap(line: str, width: int = 92) -> list[str]:
    words, out = line.split(), [""]
    for word in words:
        if out[-1] and len(out[-1]) + len(word) >= width:
            out.append("")
        out[-1] = f"{out[-1]} {word}".strip()
    return out


def _chart_verdict(result: JudgeResult) -> str:
    verdict = (
        "ONE PERIOD IS NOT EVIDENCE OF SKILL."
        if result.enough_trades
        else "TOO FEW DECISIONS TO CONCLUDE ANYTHING."
    )
    if result.anchor_status is AnchorStatus.VERIFIED and result.decisions_scored > 0:
        return (
            f"{verdict} TIME-PROVEN BEFORE BAR "
            f"({result.decisions_proven_before_bar}/{result.decisions_scored})."
        )
    if result.anchor_status is AnchorStatus.PARTIAL:
        return (
            f"{verdict} NOT FULLY TIME-PROVEN "
            f"({_unproven(result)} OF {result.decisions_scored} UNPROVEN)."
        )
    if result.anchor_status is AnchorStatus.AFTERWARDS:
        return f"{verdict} STAMPED AFTERWARDS (0/{result.decisions_scored} PROVEN)."
    if result.anchor_status is AnchorStatus.UNSCORED:
        if result.decisions_written_afterwards:
            return f"{verdict} WRITTEN AFTERWARDS (0 SCORED DECISIONS CHECKED)."
        return f"{verdict} NOT TIME-PROVEN (0 SCORED DECISIONS CHECKED)."
    if result.decisions_written_afterwards:
        return f"{verdict} WRITTEN AFTERWARDS."
    if not result.lines_in_time_order:
        return f"{verdict} NOT RECORDED LIVE."
    return f'{verdict} "RECORDED LIVE" IS NOT TIME-PROVEN.'


def _chart_warnings(result: JudgeResult) -> list[str]:
    """The short form of each warning that applies only to some runs."""
    lines = []
    if result.wiped_out_at is not None:
        lines.append(f"WIPED OUT: the account reached zero on {result.wiped_out_at:%Y-%m-%d}.")
    elif result.final_position:
        lines.append("Still holding a position: the cost of selling is not charged.")
    if result.gaps:
        lines.append(
            f"PRICE GAP: {plural(len(result.gaps), 'gap')} in the prices, no trading there."
        )
    if result.short_trades:
        lines.append("Shorts simulated with no borrowing cost and no forced closing.")
    if result.runs_in_file > 1:
        lines.append(f"One of {result.runs_in_file} runs in this file.")
    return [*lines, *result.price_warnings]


def _emit(parts: list[str], lines: list[str], y: int, step: int, extra: str) -> int:
    """Write ``lines`` from baseline ``y`` down, and return the baseline after the last."""
    for line in lines:
        parts.append(_text(_MARGIN, y, line, extra))
        y += step
    return y


def _svg_plot_body(
    parts: list[str],
    result: JudgeResult,
    series: tuple[list[float], list[float], list[float]],
    bounds: tuple[list[float], float, float],
    top: int,
) -> None:
    """Emit grid lines, polylines, trade markers, and date axis labels onto ``parts``."""
    agent, hold, xs = series
    ticks, low, high = bounds
    decimals = 0 if all(round(t * 100, 6) == round(t * 100) for t in ticks) else 1
    for tick in ticks:
        y = _y(tick, low, high, top)
        stroke = 'stroke="#444" stroke-width="1.5"' if tick == 0 else 'stroke="#e5e5e5"'
        parts.append(f'<line x1="{_LEFT}" x2="{_WIDTH - _RIGHT}" y1="{y}" y2="{y}" {stroke}/>')
        label = "0%" if tick == 0 else f"{tick * 100:+.{decimals}f}%"
        parts.append(_text(_LEFT - 8, y + 6, label, 'text-anchor="end" fill="#555"'))
    parts += [
        _polyline([_y(v, low, high, top) for v in hold], xs, _HOLD_COLOR),
        _polyline([_y(v, low, high, top) for v in agent], xs, _AGENT_COLOR),
    ]
    start = result.curve[0].at
    span = (result.curve[-1].at - start).total_seconds()
    plot_width = _WIDTH - _LEFT - _RIGHT
    times = [point.at for point in result.curve]
    for mark in result.trade_marks:
        x = _LEFT + plot_width * (mark.at - start).total_seconds() / span
        value = agent[bisect_right(times, mark.at) - 1]  # the account as the order met the market
        parts.append(_marker(x, _y(value, low, high, top), mark.bought))
    bottom = top + _PLOT_HEIGHT
    parts += [
        _text(_LEFT, bottom + 28, f"{start:%Y-%m-%d}", 'fill="#555"'),
        _text(
            _WIDTH / 2 + 20,
            bottom + 28,
            "\u25b2 buy, \u25bc sell",
            'text-anchor="middle" fill="#555"',
        ),
        _text(
            _WIDTH - _RIGHT,
            bottom + 28,
            f"{result.curve[-1].at:%Y-%m-%d}",
            'text-anchor="end" fill="#555"',
        ),
    ]


def render_svg(result: JudgeResult, banner: str | None) -> str:
    """The picture people share: the two returns and what qualifies them, narrow enough to read
    on a phone."""
    capital = float(result.costs.capital)
    agent = [p.agent / capital - 1 for p in result.curve]
    hold = [p.buy_and_hold / capital - 1 for p in result.curve]
    ticks = axis_ticks(min(0.0, *agent, *hold), max(0.0, *agent, *hold))
    low, high = ticks[0], ticks[-1]
    start = result.curve[0].at
    span = (result.curve[-1].at - start).total_seconds()
    plot_width = _WIDTH - _LEFT - _RIGHT
    xs = [_LEFT + plot_width * (p.at - start).total_seconds() / span for p in result.curve]

    chosen = " (end date chosen)" if result.end_chosen else ""
    costs = result.costs
    changed = (costs.fee_bps, costs.slippage_bps) != (Costs().fee_bps, Costs().slippage_bps)
    period = _wrap(
        f"{pair_name(result.instrument_id)}, {start:%Y-%m-%d} to "
        f"{result.curve[-1].at:%Y-%m-%d}{chosen}, after {_rate(costs.fee_bps)} fee and "
        f"{_rate(costs.slippage_bps)} slippage per trade{' (changed)' if changed else ''}",
        _TEXT_CHARS,
    )
    verdict = _wrap(_chart_verdict(result), _VERDICT_CHARS)
    warnings = [line for w in _chart_warnings(result) for line in _wrap(w, _TEXT_CHARS)]
    stats = _wrap(
        f"{plural(result.counted_changes, 'position change')} of {COUNTED_CHANGE:.0%} or more"
        f"{'' if result.enough_trades else f', under {MIN_POSITION_CHANGES}'}. "
        f"{result.decisions_written_afterwards} of {plural(result.decisions, 'decision')} "
        "written afterwards.",
        _TEXT_CHARS,
    )
    source = _wrap(f"{result.price_chart_source}. log sha256 {result.log_sha256[:12]}", _TEXT_CHARS)

    banner_height = 0 if banner is None else _BANNER_HEIGHT
    agent_y = banner_height + 46
    hold_y = agent_y + _BIG_LINE
    verdict_y = hold_y + 42
    period_y = verdict_y + _HEAD_LINE * len(verdict) + 4
    warnings_y = period_y + _WARNING_LINE * len(period)
    top = warnings_y + _WARNING_LINE * len(warnings) + 10
    bottom = top + _PLOT_HEIGHT
    footer_y = bottom + 56
    height = footer_y + _WARNING_LINE * (len(stats) + len(source) + 1) + 6
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_WIDTH}" height="{height}" '
        f'viewBox="0 0 {_WIDTH} {height}" font-family="system-ui,sans-serif" font-size="19">',
        f'<rect width="{_WIDTH}" height="{height}" fill="#ffffff"/>',
    ]
    if banner is not None:
        parts.append(f'<rect width="{_WIDTH}" height="{banner_height}" fill="{_WARN_COLOR}"/>')
        parts.append(
            _text(
                _WIDTH / 2,
                banner_height - 12,
                banner,
                'text-anchor="middle" fill="#ffffff" font-size="22" font-weight="bold"',
            )
        )
    big = 'font-size="34" font-weight="bold"'
    parts += [
        _text(
            _MARGIN, agent_y, f"Agent {_pct(result.agent_return)}", f'fill="{_AGENT_COLOR}" {big}'
        ),
        _text(
            _MARGIN,
            hold_y,
            f"Buy and hold {_pct(result.buy_and_hold_return)}",
            f'fill="#5f5f5a" {big}',
        ),
    ]
    _emit(
        parts,
        verdict,
        verdict_y,
        _HEAD_LINE,
        f'fill="{_WARN_COLOR}" font-size="24" font-weight="bold"',
    )
    _emit(parts, period, period_y, _WARNING_LINE, 'fill="#333"')
    _emit(parts, warnings, warnings_y, _WARNING_LINE, f'fill="{_WARN_COLOR}"')
    _svg_plot_body(parts, result, (agent, hold, xs), (ticks, low, high), top)
    after_stats = _emit(parts, stats, footer_y, _WARNING_LINE, 'fill="#222"')
    after_source = _emit(parts, source, after_stats, _WARNING_LINE, 'fill="#555"')
    parts.append(
        _text(_WIDTH - _MARGIN, after_source, "agent-trading", 'text-anchor="end" fill="#777"')
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"

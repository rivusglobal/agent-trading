"""Score one instrument's recorded decisions on real bars through ``TradingEngine``.

A decision is visible at a bar's close once it was made (and, if the log says so, written down);
its market order fills from the next bar's open, so nothing fills before the decision existed.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from typing import Final

from rivus.core.contracts.decision_log import (
    DEFAULT_MAX_FORWARD_RECORDING_LAG,
    ChainStatus,
    DecisionAction,
    DecisionLog,
    DecisionProvenance,
    DecisionRecord,
    verify_decision_log_chain,
)
from rivus.core.contracts.decision_log_anchor import (
    AnchorEnvelope,
    AnchorError,
    AnchorStatus,
    AnchorVerification,
    TimestampVerifier,
    verify_log_anchors,
)
from rivus.core.contracts.portfolio import Portfolio, Trade
from rivus.core.contracts.signal import Signal
from rivus.core.market_data.bars.bar_builder import Bar as EngineBar
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.client import Bar
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.strategies.pipeline.decision_log_scores import DecisionLogScoreSource
from rivus.core.strategies.pipeline.trading_intent import Side, TradingIntent
from rivus.core.trading.engine.attachments import EngineAttachments
from rivus.core.trading.engine.collateral_mode import CollateralMode
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.orders.types import PartialRemainderPolicy, PendingOrder
from rivus.core.trading.engine.risk.pre_trade_limits import default_pre_trade_limits
from rivus.core.trading.engine.step_recording import _StepOutcome
from rivus.core.trading.engine.trading_engine import TradingEngine

BAR_INTERVALS: Final[dict[str, timedelta]] = {
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "1d": timedelta(days=1),
}
MIN_POSITION_CHANGES: Final[int] = 30
# A change smaller than this share of the account does not count toward that minimum.
COUNTED_CHANGE: Final[Decimal] = Decimal("0.25")
_DUST: Final[Decimal] = Decimal("1e-9")
_LISTED_IDS: Final[int] = 10


class JudgeErrorCode(StrEnum):
    USAGE = "USAGE"
    LOG_NOT_FOUND = "LOG_NOT_FOUND"
    INVALID_LOG = "INVALID_LOG"
    TAMPERED_LOG = "TAMPERED_LOG"
    STAMP_MISMATCH = "STAMP_MISMATCH"
    STAMP_FAILED = "STAMP_FAILED"
    MULTIPLE_INSTRUMENTS = "MULTIPLE_INSTRUMENTS"
    MULTIPLE_RUNS = "MULTIPLE_RUNS"
    NO_MATCHING_DECISIONS = "NO_MATCHING_DECISIONS"
    UNSUPPORTED_INSTRUMENT = "UNSUPPORTED_INSTRUMENT"
    PRICE_FETCH_FAILED = "PRICE_FETCH_FAILED"
    MISSING_BARS = "MISSING_BARS"
    NOT_ENOUGH_BARS = "NOT_ENOUGH_BARS"
    ORDER_NOT_FILLED = "ORDER_NOT_FILLED"
    SHORT_NOT_ALLOWED = "SHORT_NOT_ALLOWED"
    BAD_BARS_FILE = "BAD_BARS_FILE"
    BAD_UNTIL = "BAD_UNTIL"
    BAD_CHART_PATH = "BAD_CHART_PATH"
    INTERNAL = "INTERNAL"


class JudgeError(Exception):
    def __init__(self, code: JudgeErrorCode, message: str, fix: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.fix = fix


@dataclass(frozen=True)
class Costs:
    capital: Decimal = Decimal("10000")
    fee_bps: float = 10.0
    slippage_bps: float = 5.0


@dataclass(frozen=True)
class CurvePoint:
    at: datetime
    agent: float
    buy_and_hold: float


@dataclass(frozen=True)
class TradeMark:
    at: datetime  # the open that started filling the order
    bought: bool


@dataclass(frozen=True)
class Selection:
    """The decisions to score and the facts about the file they came from."""

    log: DecisionLog
    log_sha256: str
    runs_in_file: int
    end_chosen: bool
    # What was assumed while reading the decisions file.
    read_notes: tuple[str, ...] = ()
    chain_status: ChainStatus = ChainStatus.UNCHAINED
    chain_head: str | None = None
    anchor_envelopes: tuple[AnchorEnvelope, ...] = ()
    whole_log: DecisionLog | None = None
    selected_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class Prices:
    """Closed bars with the instant each one really opens and closes, and where they came from."""

    bars: tuple[Bar, ...]
    opens: tuple[datetime, ...]
    closes: tuple[datetime, ...]
    gaps: tuple[str, ...]
    source: str
    caveats: tuple[str, ...]
    sha256: str | None
    chart_source: str
    warnings: tuple[str, ...]  # the caveats again, short enough for the chart


@dataclass(frozen=True)
class JudgeResult:
    instrument_id: str
    run_id: str
    runs_in_file: int
    log_sha256: str
    price_source: str
    price_caveats: tuple[str, ...]
    price_chart_source: str
    price_warnings: tuple[str, ...]
    prices_sha256: str | None
    start: datetime
    end: datetime
    end_chosen: bool
    bar: str
    bars: int
    costs: Costs
    agent_return: float
    buy_and_hold_return: float
    agent_max_drawdown: float
    buy_and_hold_max_drawdown: float
    trades: int
    counted_changes: int
    short_trades: int
    fees_paid: float
    slippage_paid: float
    decisions: int
    decisions_written_afterwards: int
    lines_in_time_order: bool
    final_position: float
    wiped_out_at: datetime | None
    curve: tuple[CurvePoint, ...]
    trade_marks: tuple[TradeMark, ...]
    notes: tuple[str, ...]
    gaps: tuple[str, ...]
    buy_and_hold_trades: int
    chain_status: ChainStatus = ChainStatus.UNCHAINED
    chain_head: str | None = None
    anchor_status: AnchorStatus = AnchorStatus.UNANCHORED
    anchors_verified: int = 0
    earliest_anchor_at: datetime | None = None
    decisions_scored: int = 0
    decisions_proven_before_bar: int = 0
    decisions_anchored_after_bar: int = 0
    decisions_unanchored: int = 0

    @property
    def claims_recorded_live(self) -> bool:
        """What the log claims. External timestamps are tracked separately."""
        return self.decisions_written_afterwards == 0 and self.lines_in_time_order

    @property
    def time_verified(self) -> bool:
        """True iff chain is intact and every scored decision was stamped before its bar."""
        return (
            self.chain_status is ChainStatus.INTACT
            and self.anchor_status is AnchorStatus.VERIFIED
            and self.decisions_scored > 0
            and self.decisions_proven_before_bar == self.decisions_scored
        )

    @property
    def enough_trades(self) -> bool:
        return self.counted_changes >= MIN_POSITION_CHANGES


def _listed(values: Sequence[str]) -> str:
    shown = ", ".join(values[:_LISTED_IDS])
    return shown if len(values) <= _LISTED_IDS else f"{shown}, ... ({len(values)} in total)"


def select_decisions(
    log: DecisionLog, instrument_id: str | None, run_id: str | None
) -> DecisionLog:
    """The single (instrument, run) slice of ``log``; ambiguity is refused, never merged."""
    if not log.entries:
        raise JudgeError(
            JudgeErrorCode.INVALID_LOG,
            "the decision log is empty",
            "record at least one decision",
        )
    if instrument_id is None and len(log.instruments) > 1:
        raise JudgeError(
            JudgeErrorCode.MULTIPLE_INSTRUMENTS,
            f"the log covers several instruments: {_listed(log.instruments)}",
            "pass --instrument with one of them",
        )
    if run_id is None and len(log.run_ids) > 1:
        raise JudgeError(
            JudgeErrorCode.MULTIPLE_RUNS,
            f"the log holds several runs: {_listed(log.run_ids)}",
            "pass --run-id with one of them",
        )
    entries = tuple(
        entry
        for entry in log.entries
        if (instrument_id is None or entry.instrument_id == instrument_id)
        and (run_id is None or entry.run_id == run_id)
    )
    if not entries:
        raise JudgeError(
            JudgeErrorCode.NO_MATCHING_DECISIONS,
            "no decision matches --instrument / --run-id",
            f"instruments: {_listed(log.instruments)}; runs: {_listed(log.run_ids)}",
        )
    return DecisionLog(entries)


def written_afterwards(entry: DecisionRecord) -> bool:
    return (
        entry.provenance is not DecisionProvenance.FORWARD_RECORDED
        or entry.recorded_at is None
        or entry.recorded_at - entry.decision_instant > DEFAULT_MAX_FORWARD_RECORDING_LAG
    )


def plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def refuse_shorts(log: DecisionLog) -> None:
    """A spot account cannot sell what it does not hold, so a short needs an explicit opt-in."""
    for entry in log.entries:
        weight = entry.target_weight
        if entry.action is DecisionAction.SELL or (weight is not None and weight < 0):
            raise JudgeError(
                JudgeErrorCode.SHORT_NOT_ALLOWED,
                f"the decision at {entry.decision_instant.isoformat()} asks for a short position "
                "('sell' means 100% short, a negative target_weight means short)",
                "use action 'exit' to close a position, or pass --allow-short",
            )


def visible_instant(entry: DecisionRecord) -> datetime:
    """When a decision can first be acted on: made, and written down if the log says when."""
    if entry.recorded_at is None:
        return entry.decision_instant
    return max(entry.decision_instant, entry.recorded_at)


class _Targets:
    """Emits an order only when the target changes; the engine sizes and fills it."""

    def __init__(
        self, instrument_id: str, target_at: Callable[[DataContext], Decimal | None]
    ) -> None:
        self._instrument_id = instrument_id
        self._target_at = target_at
        self.target = Decimal("0")

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        target = self._target_at(ctx)
        if target is None or target == self.target:
            return []
        self.target = target
        side = Side.FLAT if target == 0 else Side.LONG if target > 0 else Side.SHORT
        return [TradingIntent(self._instrument_id, side, target, "decision_log")]


class _CloseSizedEngine(TradingEngine):
    """Values the book at the close before sizing.

    The shared engine sizes while a just-filled position still carries its fill price, which lets
    orders on consecutive bars reach twice the intended exposure.
    """

    def _route_step_signals(
        self,
        signals: list[Signal],
        step_cut: datetime,
        closed_instruments: set[str],
        out: _StepOutcome,
    ) -> None:
        self._tracker.mark_to_market(self._get_held_prices(), step_cut)
        super()._route_step_signals(signals, step_cut, closed_instruments, out)


@dataclass
class _Order:
    quantity: Decimal
    target: Decimal
    filled: Decimal = Decimal("0")
    first_open: datetime | None = None
    in_one_bar: bool = True
    completed: bool = False


@dataclass(frozen=True)
class _Run:
    equity: list[float]  # at each close from bars[1] on
    orders: list[_Order]
    trades: list[Trade]
    final_position: Decimal
    wiped_out_at: datetime | None

    @property
    def filled(self) -> list[_Order]:
        return [order for order in self.orders if order.first_open is not None]


def _run(
    instrument_id: str,
    target_at: Callable[[DataContext], Decimal | None],
    bars: Sequence[Bar],
    bar: str,
    costs: Costs,
) -> _Run:
    step = BAR_INTERVALS[bar]
    strategy = _Targets(instrument_id, target_at)
    orders: list[_Order] = []

    def queued(pending: PendingOrder) -> None:
        orders.append(_Order(pending.quantity, strategy.target))

    config = EngineConfig(
        initial_capital=costs.capital,
        primary_frequency=bar,
        frequencies=[bar],
        fees_bps=costs.fee_bps,
        slippage_bps=costs.slippage_bps,
        rebalance_band_pct=Decimal("0"),
        min_trade_notional=Decimal("0"),
        partial_remainder_policy=PartialRemainderPolicy.REST,
        # Orders and fills stay capped at 1x gross leverage; MARGIN lets a short trade without a
        # cash refusal.
        limits=replace(default_pre_trade_limits(), collateral=CollateralMode.MARGIN),
    )
    adapter = SimulatedAdapter(
        SimulatedFillSettings(
            fees_taker_bps=costs.fee_bps,
            fees_maker_bps=costs.fee_bps,
            slippage_bps=costs.slippage_bps,
        )
    )
    engine = _CloseSizedEngine(
        strategy, adapter, config, attachments=EngineAttachments(on_order_queued=queued)
    )
    equity: list[float] = []
    wiped_out_at = None
    for index, item in enumerate(bars):
        # At most one order waits: the latest one queued at an earlier close.
        waiting = orders[-1] if orders and engine.pending_order_count else None
        queued_before, seen = len(orders), len(engine.trades)
        engine.process_step(
            [
                EngineBar(
                    instrument_id=item.instrument_id,
                    timestamp=item.timestamp,
                    frequency=Frequency(bar),
                    open=item.open,
                    high=item.high,
                    low=item.low,
                    close=item.close,
                    volume=item.volume,
                    is_sealed=True,
                )
            ]
        )
        close = item.timestamp + step
        fills = engine.trades[seen:]
        if waiting is not None:
            _book(
                waiting,
                fills,
                item,
                step,
                _BookQueueState(
                    still_current=len(orders) == queued_before,
                    still_pending=engine.pending_order_count > 0,
                ),
            )
        if not index:
            continue
        equity.append(float(engine.portfolio.total_equity))
        if equity[-1] <= 0:
            wiped_out_at = close
            equity[-1] = 0.0
            equity += [0.0] * (len(bars) - index - 1)
            break
    # An order queued at the last close processed never had a bar to fill in.
    if len(orders) > queued_before:
        orders.pop()
    position = engine.portfolio.get_position(instrument_id)
    return _Run(
        equity,
        orders,
        engine.trades,
        Decimal("0") if position is None else position.quantity,
        wiped_out_at,
    )


@dataclass(frozen=True)
class _BookQueueState:
    still_current: bool
    still_pending: bool


def _book(
    order: _Order,
    fills: Sequence[Trade],
    item: Bar,
    step: timedelta,
    queue_state: _BookQueueState,
) -> None:
    if not fills:
        if queue_state.still_current and not queue_state.still_pending:
            order.completed = True
            return
        # With volume on the bar, only a newer order (or a leverage refusal) leaves no fill.
        if item.volume > 0 and queue_state.still_current and order.first_open is None:
            raise JudgeError(
                JudgeErrorCode.ORDER_NOT_FILLED,
                "the engine dropped an order due on the bar closing "
                f"{(item.timestamp + step).isoformat()}",
                "report this with your log; the result would be wrong",
            )
        return
    filled = sum((t.quantity for t in fills), Decimal("0"))
    if order.first_open is None:
        order.first_open = item.timestamp
    order.filled += filled
    if queue_state.still_current:
        if queue_state.still_pending:
            order.in_one_bar = False
        else:
            order.completed = True
        return
    volume = Decimal(str(item.volume))
    if abs(order.filled - order.quantity) > _DUST and abs(filled) >= volume - _DUST:
        order.in_one_bar = False
    else:
        order.completed = True


def _max_drawdown(values: Sequence[float]) -> float:
    peak, worst = values[0], 0.0
    for value in values:
        peak = max(peak, value)
        worst = max(worst, (peak - value) / peak)
    return worst


def check_bars(
    bars: Sequence[Bar], bar: str, first_close: datetime, last_close: datetime, allow_gaps: bool
) -> tuple[str, ...]:
    """The gaps in the bars closing in ``[first_close, last_close]``; refused unless allowed."""
    step = BAR_INTERVALS[bar]
    present = [item.timestamp + step for item in bars]
    on_grid = all(not (at - first_close) % step for at in present)
    if not on_grid or any(b <= a for a, b in zip(present, present[1:], strict=False)):
        raise JudgeError(
            JudgeErrorCode.MISSING_BARS,
            f"the price source returned {bar} bars that repeat or are off the {bar} grid",
            "report this with your log",
        )
    gaps = []
    expected = first_close
    for close in [*present, last_close + step]:
        if close > expected:
            missing = (close - expected) // step
            gaps.append(
                f"no {bar} bars opening from {expected - step:%Y-%m-%d %H:%M} to "
                f"{close - 2 * step:%Y-%m-%d %H:%M} UTC ({missing} missing)"
            )
        expected = close + step
    if gaps and not allow_gaps:
        longer = "" if bar == "1d" else ", a longer --bar"
        raise JudgeError(
            JudgeErrorCode.MISSING_BARS,
            f"the price source has {gaps[0]}; nothing was filled in",
            f"pass --allow-gaps to score across it with no trading there{longer}, "
            "or an earlier --until",
        )
    return tuple(gaps)


def _counted_changes(orders: Sequence[_Order]) -> int:
    counted, last = 0, Decimal("0")
    for order in orders:
        if abs(order.target - last) >= COUNTED_CHANGE:
            counted, last = counted + 1, order.target
    return counted


def _notes(
    seen: Sequence[datetime],
    cuts: Sequence[datetime],
    bars: Sequence[Bar],
    agent: _Run,
    hold: _Run,
) -> tuple[str, ...]:
    notes: list[str] = []
    # A decision first seen at the last close has no bar left to fill in.
    in_time = [instant for instant in seen if instant < cuts[-1]]
    if late := len(seen) - len(in_time):
        notes.append(f"{plural(late, 'decision')} made too late to fill inside the period")
    deciding = {cuts[bisect_left(cuts, instant)] for instant in in_time}
    if superseded := len(in_time) - len(deciding):
        notes.append(f"{plural(superseded, 'decision')} replaced before the next fill")
    if quiet := sum(1 for item in bars if item.volume == 0):
        notes.append(f"{plural(quiet, 'bar')} with no trades at the venue, marked at carried price")
    for name, run in (("agent", agent), ("buy-and-hold", hold)):
        slow = [o for o in run.orders if not o.in_one_bar]
        if not slow:
            continue
        note = (
            f"{plural(len(slow), name + ' order')} could not trade at once (a bar traded less "
            "than the order)"
        )
        if unfinished := sum(1 for o in slow if not o.completed):
            note += f"; {unfinished} never completed"
        notes.append(note)
    return tuple(notes)


def _in_time_order(entries: Sequence[DecisionRecord]) -> bool:
    instants = [e.decision_instant for e in entries]
    recorded = [e.recorded_at for e in entries if e.recorded_at is not None]
    return instants == sorted(instants) and recorded == sorted(recorded)


def decision_fill_opens(
    entries: Sequence[DecisionRecord],
    opens: Sequence[datetime],
) -> tuple[datetime | None, ...]:
    """Open timestamp of the bar where each decision first acts (or ``None`` if late)."""
    result: list[datetime | None] = []
    for entry in entries:
        fill = bisect_left(opens, visible_instant(entry), 1)
        result.append(opens[fill] if fill < len(opens) else None)
    return tuple(result)


def judge(
    selection: Selection,
    prices: Prices,
    bar: str,
    costs: Costs,
    *,
    verify_timestamp: TimestampVerifier | None = None,
) -> JudgeResult:
    """Replay one instrument and run over ``prices``, complete and closed.

    A decision fills at the first open at or after it, so ``bars[0]`` is the last bar before that.
    """
    bars = prices.bars
    if len(bars) < 2:
        raise JudgeError(
            JudgeErrorCode.NOT_ENOUGH_BARS,
            f"no {bar} bar has opened and closed since the first decision could act",
            "wait for the next bar to close, or add later rows to your price file"
            + ("" if bar == "1d" else ", or use a shorter --bar"),
        )
    log = selection.log
    whole = log if selection.whole_log is None else selection.whole_log
    chain_report = verify_decision_log_chain(whole.entries)
    if chain_report.status is ChainStatus.TAMPERED:
        raise JudgeError(
            JudgeErrorCode.TAMPERED_LOG,
            f"line {chain_report.error_line}: {chain_report.reason}",
            "this chained decision log was modified after writing; do not edit, delete, or "
            "reorder lines",
        )
    selected_indices = (
        selection.selected_indices if selection.selected_indices else tuple(range(len(log.entries)))
    )
    fill_opens = decision_fill_opens(log.entries, prices.opens)
    try:
        anchor_check: AnchorVerification = verify_log_anchors(
            whole,
            selection.anchor_envelopes,
            verify_timestamp,
            selected_indices=selected_indices,
            fill_opens=fill_opens,
        )
    except AnchorError as exc:
        raise JudgeError(
            JudgeErrorCode.STAMP_MISMATCH,
            str(exc),
            "check that the stamp file matches this exact decision log and was not rebuilt "
            "or truncated after stamping",
        ) from exc
    step = BAR_INTERVALS[bar]
    instrument_id = log.instruments[0]
    # The engine decides at each bar's cut; a decision belongs to the cut before its fill.
    cuts = [item.timestamp + step for item in bars]

    def seen_at(instant: datetime) -> datetime:
        fill = bisect_left(prices.opens, instant, 1)
        return cuts[fill - 1] if fill < len(prices.opens) else max(instant, cuts[-1])

    ordered = sorted(log.entries, key=visible_instant)
    seen = [seen_at(visible_instant(e)) for e in ordered]
    source = DecisionLogScoreSource(
        DecisionLog(
            tuple(
                # Both timestamps move together: a record may not predate its own decision.
                replace(e, decision_instant=at, recorded_at=None if e.recorded_at is None else at)
                for e, at in zip(ordered, seen, strict=True)
            )
        )
    )

    def logged(ctx: DataContext) -> Decimal | None:
        row = source.scores_at(ctx).values.get(instrument_id)
        if row is None or row[0] != row[0]:  # NaN: nothing decided yet
            return None
        return Decimal(str(float(row[0])))

    agent = _run(instrument_id, logged, bars, bar, costs)
    hold = _run(instrument_id, lambda _ctx: Decimal("1"), bars, bar, costs)
    capital = float(costs.capital)
    times = [prices.opens[1], *prices.closes[1:]]
    opened_at = dict(zip(cuts, prices.opens, strict=True))
    closed_at = dict(zip(cuts, prices.closes, strict=True))
    curve = tuple(
        CurvePoint(at, a, h)
        for at, a, h in zip(times, [capital, *agent.equity], [capital, *hold.equity], strict=True)
    )
    held = slippage = Decimal("0")
    short_trades = 0
    for trade in agent.trades:
        if trade.requested_price is None:
            raise AssertionError("a simulated market fill always records its reference price")
        slippage += abs(trade.price - trade.requested_price) * abs(trade.quantity)
        held += trade.quantity
        short_trades += held < 0 and trade.quantity < 0
    return JudgeResult(
        instrument_id=instrument_id,
        run_id=log.run_ids[0],
        runs_in_file=selection.runs_in_file,
        log_sha256=selection.log_sha256,
        price_source=prices.source,
        price_caveats=prices.caveats,
        price_chart_source=prices.chart_source,
        price_warnings=prices.warnings,
        prices_sha256=prices.sha256,
        start=times[0],
        end=times[-1],
        end_chosen=selection.end_chosen,
        bar=bar,
        bars=len(bars) - 1,
        costs=costs,
        agent_return=curve[-1].agent / capital - 1,
        buy_and_hold_return=curve[-1].buy_and_hold / capital - 1,
        agent_max_drawdown=_max_drawdown([p.agent for p in curve]),
        buy_and_hold_max_drawdown=_max_drawdown([p.buy_and_hold for p in curve]),
        trades=len(agent.filled),
        counted_changes=_counted_changes(agent.filled),
        short_trades=short_trades,
        fees_paid=float(sum(t.fees for t in agent.trades)),
        slippage_paid=float(slippage),
        decisions=len(log.entries),
        decisions_written_afterwards=sum(written_afterwards(e) for e in log.entries),
        lines_in_time_order=_in_time_order(log.entries),
        final_position=float(agent.final_position),
        wiped_out_at=None if agent.wiped_out_at is None else closed_at[agent.wiped_out_at],
        curve=curve,
        trade_marks=tuple(
            TradeMark(opened_at[o.first_open + step], o.quantity > 0)
            for o in agent.filled
            if o.first_open
        ),
        notes=(*selection.read_notes, *_notes(seen, cuts, bars, agent, hold)),
        gaps=prices.gaps,
        buy_and_hold_trades=len(hold.filled),
        chain_status=chain_report.status,
        chain_head=chain_report.head_hash,
        anchor_status=anchor_check.status,
        anchors_verified=anchor_check.anchors_verified,
        earliest_anchor_at=anchor_check.earliest_attested_at,
        decisions_scored=anchor_check.scored_decisions,
        decisions_proven_before_bar=anchor_check.decisions_proven_before_bar,
        decisions_anchored_after_bar=anchor_check.decisions_anchored_after_bar,
        decisions_unanchored=anchor_check.decisions_unanchored,
    )

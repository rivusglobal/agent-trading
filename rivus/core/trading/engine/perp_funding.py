"""Perp funding settlement ledger.

Missing data never charges zero. A held funded perp with no series, a series that does not
``covers_settlements_through`` the step, or a gap between charged settlements that
``is_missing_settlement_gap`` raises ``FundingDataMissingError``.
Paper and live book the same amounts through :class:`LoggedFundingCharger`, one trade-log line per
charge.
A position pays or receives ``quantity * mark * rate`` (positive rate: longs pay) for every
settlement in ``(previous step close, this step close]``, on the position held over that interval;
the mark is the close of the bar containing the settlement.
"""

from __future__ import annotations

import logging
from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import (
    TYPE_CHECKING,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

from rivus.core.backtesting.checkpoint_codec import decode_checkpoint_value, encode_checkpoint_value
from rivus.core.contracts.portfolio import FUNDING_LINE_REASON, Trade
from rivus.core.contracts.types import TimestampSemantic
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.market_data.funding_types import (
    FUNDING_SETTLEMENT_PUBLICATION_GRACE,
    FundingDataMissingError,
    covers_settlements_through,
    is_missing_settlement_gap,
)
from rivus.core.trading.engine.structured_logger import (
    FundingChargedEvent,
    log_funding_charged,
)

if TYPE_CHECKING:
    from rivus.core.market_data.funding_types import FundingRate, FundingSettlementFeed

logger = logging.getLogger(__name__)

# How far back a restarted engine charges what settled while it was down. Venues keep a few months.
FUNDING_MAX_CATCH_UP = timedelta(days=7)
_MAX_CATCH_UP = FUNDING_MAX_CATCH_UP
_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _prefix(instrument_id: str) -> str:
    return instrument_id.split(":", 1)[0]


def is_funded_perp(instrument_id: str) -> bool:
    return _prefix(instrument_id) in require_venue_descriptors().funded_perp_prefixes()


def is_unsupported_funding_perp(instrument_id: str) -> bool:
    """A perp the platform trades but has no funding history for."""
    return _prefix(instrument_id) in require_venue_descriptors().funding_unloaded_prefixes()


@dataclass(frozen=True)
class PerpFundingSummary:
    """Funding as its own result line. ``funding_pnl`` is signed P&L to the book."""

    funding_pnl: Decimal
    by_instrument: Dict[str, Decimal]
    settlements_charged: int


class PerpFundingCharger(Protocol):
    """What the engine needs of a funding source: the settlements charged to held perps step by
    step, their summary, and a checkpoint state. The backtest ledger loads its whole series up
    front; a paper run charges through a feed-backed implementation of the same interface."""

    def charge(
        self,
        as_of: datetime,
        quantities: Mapping[str, Decimal],
        marks: Mapping[str, Decimal],
    ) -> Decimal: ...

    def summary(self) -> PerpFundingSummary: ...

    def export_checkpoint_state(self) -> dict[str, object]: ...

    def restore_checkpoint_state(self, state: dict[str, object]) -> None: ...


class PerpFundingLedger:
    """Charges recorded settlements to held perp positions, step by step."""

    def __init__(self, settlements: Mapping[str, Sequence["FundingRate"]]) -> None:
        series: Dict[str, Tuple[Tuple[datetime, ...], Tuple[Decimal, ...]]] = {}
        for instrument_id, rows in settlements.items():
            if not is_funded_perp(instrument_id):
                raise ValueError(
                    f"funding settlements given for non-funded instrument {instrument_id!r}"
                )
            if not rows:
                raise FundingDataMissingError(
                    f"no funding settlements loaded for {instrument_id!r}"
                )
            times = tuple(r.timestamp for r in rows)
            if any(t.tzinfo is None for t in times):
                raise ValueError(
                    f"funding settlement timestamps for {instrument_id!r} must be tz-aware"
                )
            if any(b <= a for a, b in zip(times, times[1:], strict=False)):
                raise ValueError(
                    f"funding settlements for {instrument_id!r} must be strictly ascending"
                )
            series[instrument_id] = (times, tuple(Decimal(str(r.rate)) for r in rows))
        self._series = series
        self._charged_through: Optional[datetime] = None
        self._pnl_by_instrument: Dict[str, Decimal] = {}
        self._settlements_charged = 0

    def charge(
        self,
        as_of: datetime,
        quantities: Mapping[str, Decimal],
        marks: Mapping[str, Decimal],
    ) -> Decimal:
        """Funding P&L for settlements in ``(charged_through, as_of]`` on ``quantities``."""
        held = {i: q for i, q in quantities.items() if q != 0}
        total = Decimal("0")
        for instrument_id, quantity in sorted(held.items()):
            if is_unsupported_funding_perp(instrument_id):
                raise FundingDataMissingError(
                    f"{instrument_id!r} is a perp whose funding has no loader; refusing to "
                    "charge it zero"
                )
            if not is_funded_perp(instrument_id):
                continue
            if self._charged_through is None:
                raise ValueError(
                    f"perp position {instrument_id!r} held before the first funding step"
                )
            if instrument_id not in self._series:
                raise FundingDataMissingError(
                    f"perp {instrument_id!r} is held but has no funding series"
                )
            times, rates = self._series[instrument_id]
            hi = bisect_right(times, as_of)
            if not covers_settlements_through(times, as_of):
                last = times[hi - 1].isoformat() if hi else "none"
                raise FundingDataMissingError(
                    f"perp {instrument_id!r} held at {as_of.isoformat()} but its last funding "
                    f"settlement is {last}"
                )
            mark = marks.get(instrument_id)
            if mark is None:
                raise FundingDataMissingError(f"no mark price for held perp {instrument_id!r}")
            for k in range(bisect_right(times, self._charged_through), hi):
                if k > 0 and is_missing_settlement_gap(times, k):
                    raise FundingDataMissingError(
                        f"funding series for {instrument_id!r} has a gap "
                        f"{times[k - 1].isoformat()} -> {times[k].isoformat()} while held"
                    )
                pnl = -quantity * mark * rates[k]
                total += pnl
                self._pnl_by_instrument[instrument_id] = (
                    self._pnl_by_instrument.get(instrument_id, Decimal("0")) + pnl
                )
                self._settlements_charged += 1
        self._charged_through = as_of
        return total

    def summary(self) -> PerpFundingSummary:
        return PerpFundingSummary(
            funding_pnl=sum(self._pnl_by_instrument.values(), Decimal("0")),
            by_instrument=dict(self._pnl_by_instrument),
            settlements_charged=self._settlements_charged,
        )

    def export_checkpoint_state(self) -> dict[str, object]:

        return {
            "charged_through": encode_checkpoint_value(self._charged_through),
            "pnl_by_instrument": encode_checkpoint_value(self._pnl_by_instrument),
            "settlements_charged": self._settlements_charged,
        }

    def restore_checkpoint_state(self, state: dict[str, object]) -> None:

        if set(state) != {"charged_through", "pnl_by_instrument", "settlements_charged"}:
            raise ValueError("PerpFundingLedger checkpoint fields do not match schema")
        count = state["settlements_charged"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("PerpFundingLedger settlements_charged must be a non-negative integer")
        charged_through = decode_checkpoint_value(state["charged_through"])
        if charged_through is not None and not isinstance(charged_through, datetime):
            raise ValueError("PerpFundingLedger charged_through must be a datetime or None")
        pnl_by_instrument = decode_checkpoint_value(state["pnl_by_instrument"])
        if not isinstance(pnl_by_instrument, dict) or not all(
            isinstance(key, str) and isinstance(value, Decimal)
            for key, value in pnl_by_instrument.items()
        ):
            raise ValueError("PerpFundingLedger pnl_by_instrument must map str to Decimal")
        self._charged_through = charged_through
        self._pnl_by_instrument = pnl_by_instrument
        self._settlements_charged = count


class FundingLog(Protocol):
    """The trade log a paper or live engine writes through."""

    def save_trade(self, trade: Trade) -> None: ...

    def get_trade_history(self) -> List[Trade]: ...

    def get_funding_lines(self) -> List[Trade]: ...


def _hour(instant: datetime) -> datetime:
    return instant.replace(minute=0, second=0, microsecond=0)


def _funding_trade_id(instrument_id: str, settled_at: datetime) -> str:
    return f"funding:{instrument_id}:{settled_at.astimezone(timezone.utc).isoformat()}"


def _log_funding_charge(event: FundingChargedEvent) -> None:
    log_funding_charged(event)
    logger.info(
        "perp_funding_charged",
        extra={
            "trade_id": event.trade_id,
            "instrument_id": event.instrument_id,
            "settled_at": event.settled_at.isoformat(),
            "quantity": str(event.quantity),
            "mark_price": str(event.mark_price),
            "funding_rate": str(event.funding_rate),
            "fees_paid": str(event.fees_paid),
            "funding_pnl": str(event.funding_pnl),
        },
    )


def _funding_line_settled_at(line: Trade) -> datetime:
    """Settlement timestamp encoded in ``line.trade_id``, falling back to ``line.timestamp``."""
    prefix = f"funding:{line.instrument_id}:"
    if not line.trade_id.startswith(prefix):
        return line.timestamp
    raw = line.trade_id[len(prefix) :]
    try:
        settled_at = datetime.fromisoformat(raw)
    except ValueError:
        logger.warning(
            "funding_line_unparseable_trade_id",
            extra={"instrument_id": line.instrument_id, "trade_id": line.trade_id},
        )
        return line.timestamp
    if settled_at.tzinfo is None:
        return line.timestamp
    return settled_at


@dataclass(frozen=True)
class FundingFetchPlan:
    """One perp's funding window to fetch from the feed outside the engine state lock."""

    instrument_id: str
    after: datetime
    through: datetime


@dataclass(frozen=True)
class FetchedFunding:
    """Outcome of one funding feed read for :meth:`LoggedFundingCharger.apply_fetched`."""

    plan: FundingFetchPlan
    rows: Optional[Tuple["FundingRate", ...]] = None
    missing_reason: Optional[str] = None


class LoggedFundingCharger:
    """Paper and live: the backtest's charge, ``-quantity * mark * rate`` on what was held at each
    settlement, written to the trade log as a zero-quantity line whose fee is the amount paid.

    Queries only through ``as_of - FUNDING_SETTLEMENT_PUBLICATION_GRACE`` so a venue's publication
    delay after a settlement boundary never fails the window; late settlements are booked on a
    later step, never lost and never booked twice.

    Simulated ``BUCKET_CLOSE`` fills are held from the fill bar open, matching the backtest.
    Live ``EXCHANGE_TIME`` fills keep the venue timestamp, so the book charges only settlements
    the venue charged while the position was held.
    """

    def __init__(
        self,
        feed: "FundingSettlementFeed",
        log: FundingLog,
        *,
        bar_duration: Optional[timedelta] = None,
    ) -> None:
        self._feed = feed
        self._log = log
        self._bar_duration = bar_duration
        funding_lines = log.get_funding_lines()
        self._charged_ids: set[str] = {line.trade_id for line in funding_lines}
        # Per perp, the instant up to which every settlement is in the log. A fill alone never
        # advances past an uncharged earlier settlement, so only the earliest fill seeds a perp
        # that has no funding lines yet.
        charged_through: Dict[str, datetime] = {}
        for line in funding_lines:
            if is_funded_perp(line.instrument_id):
                settled_at = _funding_line_settled_at(line)
                latest = charged_through.get(line.instrument_id, settled_at)
                charged_through[line.instrument_id] = max(latest, settled_at)
        first_fill: Dict[str, datetime] = {}
        for fill in log.get_trade_history():
            if is_funded_perp(fill.instrument_id) and fill.instrument_id not in charged_through:
                fill_start = self._fill_effective_start(fill)
                earliest = first_fill.get(fill.instrument_id, fill_start)
                first_fill[fill.instrument_id] = min(earliest, fill_start)
        self._through: Dict[str, datetime] = {**first_fill, **charged_through}
        self._previous_step: Optional[datetime] = None
        self._marks: Dict[str, Decimal] = {}
        # Bar-close marks by step timestamp for settlements held back by publication grace or lag.
        self._step_marks: Dict[str, List[Tuple[datetime, Decimal]]] = {}
        self._pending_fetches: Optional[List[Tuple[datetime, Tuple[FundingFetchPlan, ...]]]] = None

    def _bar_open_fill_start(self, trade: Trade) -> Optional[datetime]:
        """Bar open of a simulated next-bar fill, or ``None`` when ``trade`` keeps its timestamp."""
        if self._bar_duration is None:
            return None
        if trade.timestamp_semantic is TimestampSemantic.BUCKET_CLOSE:
            return trade.timestamp - self._bar_duration
        return None

    def _containing_bar_close(self, settled_at: datetime) -> Optional[datetime]:
        """Close of the bar that contains ``settled_at``, or ``None`` when bar length is unknown."""
        if self._bar_duration is None:
            return None
        settled = settled_at.astimezone(timezone.utc)
        elapsed = settled - _UTC_EPOCH
        if elapsed % self._bar_duration == timedelta(0):
            return settled
        bucket_open = _UTC_EPOCH + (elapsed // self._bar_duration) * self._bar_duration
        return bucket_open + self._bar_duration

    def _fill_effective_start(self, trade: Trade) -> datetime:
        """Start of the interval in which ``trade`` was held (bar open for next-bar fills)."""
        start = self._bar_open_fill_start(trade)
        return trade.timestamp if start is None else start

    def _fill_after_settlement(self, trade: Trade, settled_at: datetime) -> bool:
        """True when ``trade`` took effect after ``settled_at`` so its quantity was not held."""
        start = self._bar_open_fill_start(trade)
        if start is not None:
            return start >= settled_at
        return trade.timestamp > settled_at

    @property
    def tracked_instruments(self) -> frozenset[str]:
        """Funded perps currently tracked for pending or ongoing funding settlements."""
        return frozenset(self._through)

    def seed_marks(self, as_of: datetime, marks: Mapping[str, Decimal]) -> None:
        """Seed recovered snapshot marks so a grace-delayed boundary keeps its pre-restart mark."""
        self._record_step_marks(as_of, marks, overwrite=False)

    def seed_bar_closes(
        self,
        instrument_id: str,
        closes: Sequence[Tuple[datetime, Decimal]],
        *,
        overwrite: bool = True,
    ) -> None:
        """Record each historical bar close so a catch-up charge can price every settlement."""
        for closed_at, close in closes:
            self._record_step_marks(closed_at, {instrument_id: close}, overwrite=overwrite)

    def _record_step_marks(
        self,
        as_of: datetime,
        marks: Mapping[str, Decimal],
        *,
        overwrite: bool = True,
    ) -> None:
        self._marks.update(marks)
        for instrument_id, mark in marks.items():
            if not is_funded_perp(instrument_id):
                continue
            history = self._step_marks.setdefault(instrument_id, [])
            if not history or as_of > history[-1][0]:
                history.append((as_of, mark))
                continue
            inserted = False
            for index, (step_ts, _) in enumerate(history):
                if step_ts == as_of:
                    if overwrite:
                        history[index] = (as_of, mark)
                    inserted = True
                    break
                if step_ts > as_of:
                    history.insert(index, (as_of, mark))
                    inserted = True
                    break
            if not inserted:
                history.append((as_of, mark))

    def _mark_for_settlement(
        self,
        instrument_id: str,
        settled_at: datetime,
        as_of: datetime,
        fills: Sequence[Trade],
    ) -> Optional[Decimal]:
        history = self._step_marks.get(instrument_id, ())
        containing_close = self._containing_bar_close(settled_at)
        if containing_close is not None:
            for step_ts, step_mark in history:
                if step_ts == containing_close:
                    return step_mark
            if containing_close > as_of:
                return None
            return self._nearest_past_gap_mark(
                instrument_id, settled_at, containing_close, history, fills
            )
        for step_ts, step_mark in history:
            if step_ts >= settled_at:
                return step_mark
        mark = self._marks.get(instrument_id)
        if mark is not None:
            return mark
        if fills:
            return fills[-1].price
        return None

    def _nearest_past_gap_mark(
        self,
        instrument_id: str,
        settled_at: datetime,
        containing_close: datetime,
        history: Sequence[Tuple[datetime, Decimal]],
        fills: Sequence[Trade],
    ) -> Optional[Decimal]:
        """Resolve a past settlement whose exact containing bar close was never observed.

        Prevents head-of-line stalling subsequent funding settlements for up to 7 days on short
        warmup (< 7d), single missing bar gaps, exit-bar restarts, or intrabar snapshot timestamps.
        """
        source: Optional[str] = None
        fallback_ts: Optional[datetime] = None
        mark: Optional[Decimal] = None
        if history:
            fallback_ts, mark = min(
                history,
                key=lambda item: (abs(item[0] - containing_close), item[0] > containing_close),
            )
            source = "nearest_step_mark"
        elif instrument_id in self._marks:
            mark = self._marks[instrument_id]
            source = "latest_mark"
        elif fills:
            nearest_fill = min(
                fills,
                key=lambda fill: (
                    abs(fill.timestamp - containing_close),
                    fill.timestamp > containing_close,
                ),
            )
            fallback_ts = nearest_fill.timestamp
            mark = nearest_fill.price
            source = "nearest_fill_price"
        if mark is not None:
            logger.warning(
                "funding_mark_approximated",
                extra={
                    "instrument_id": instrument_id,
                    "settled_at": settled_at.isoformat(),
                    "containing_close": containing_close.isoformat(),
                    "fallback_source": source,
                    "fallback_ts": None if fallback_ts is None else fallback_ts.isoformat(),
                    "mark": str(mark),
                },
            )
        return mark

    @contextmanager
    def defer_fetches(self) -> Iterator[List[Tuple[datetime, Tuple[FundingFetchPlan, ...]]]]:
        """Collect funding fetch plans during ``charge()`` without calling the feed.

        Callers that hold an engine state lock enter this around ``process_step``, release the
        lock, run :meth:`fetch_planned` unlocked, then re-acquire the lock for
        :meth:`apply_fetched`.
        """
        previous = self._pending_fetches
        pending: List[Tuple[datetime, Tuple[FundingFetchPlan, ...]]] = []
        self._pending_fetches = pending
        try:
            yield pending
        finally:
            self._pending_fetches = previous

    def plan_charge(
        self,
        as_of: datetime,
        quantities: Mapping[str, Decimal],
        marks: Mapping[str, Decimal],
    ) -> Tuple[FundingFetchPlan, ...]:
        """Record step marks and return the funding windows ready to fetch up to ``as_of``."""
        previous, self._previous_step = self._previous_step, as_of
        for instrument_id, quantity in quantities.items():
            if quantity != 0 and is_funded_perp(instrument_id):
                self._through.setdefault(instrument_id, previous or as_of)
        tracked_marks = {
            instrument_id: mark
            for instrument_id, mark in marks.items()
            if instrument_id in self._through
        }
        self._record_step_marks(as_of, tracked_marks)
        cutoff = as_of - FUNDING_SETTLEMENT_PUBLICATION_GRACE
        candidates: List[Tuple[str, datetime, Decimal]] = []
        for instrument_id in sorted(self._through):
            after = max(self._through[instrument_id], as_of - _MAX_CATCH_UP)
            # Venues settle on whole hours; only query past publication grace.
            if cutoff > after and _hour(cutoff) > _hour(after):
                candidates.append(
                    (instrument_id, after, quantities.get(instrument_id, Decimal("0")))
                )
        if not candidates:
            return ()
        all_fills = self._log.get_trade_history()
        plans: List[FundingFetchPlan] = []
        for instrument_id, after, held in candidates:
            has_recent_fill = any(
                t.instrument_id == instrument_id and self._fill_effective_start(t) > after
                for t in all_fills
            )
            if held == 0 and not has_recent_fill:
                self._through.pop(instrument_id, None)
                self._step_marks.pop(instrument_id, None)
                continue
            plans.append(FundingFetchPlan(instrument_id=instrument_id, after=after, through=cutoff))
        return tuple(plans)

    def fetch_planned(self, plans: Sequence[FundingFetchPlan]) -> Tuple[FetchedFunding, ...]:
        """Fetch settlements for ``plans`` from the feed; touches no engine or charger state."""
        results: List[FetchedFunding] = []
        for plan in plans:
            try:
                rows = self._feed.settlements_after(plan.instrument_id, plan.after, plan.through)
            except FundingDataMissingError as exc:  # sanctioned: unpublished boundary retried later
                logger.info(
                    "funding_charge_deferred",
                    extra={
                        "instrument_id": plan.instrument_id,
                        "after": plan.after.isoformat(),
                        "through": plan.through.isoformat(),
                        "reason": str(exc),
                    },
                )
                results.append(FetchedFunding(plan=plan, missing_reason=str(exc)))
                continue
            results.append(FetchedFunding(plan=plan, rows=tuple(rows)))
        return tuple(results)

    def apply_fetched(
        self,
        as_of: datetime,
        quantities: Mapping[str, Decimal],
        fetched: Sequence[FetchedFunding],
    ) -> Decimal:
        """Book fetched funding settlements into the trade log and return signed funding P&L."""
        if not any(item.rows is not None for item in fetched):
            return Decimal("0")
        all_fills = self._log.get_trade_history()
        total = Decimal("0")
        for item in fetched:
            if item.rows is None:
                continue
            plan = item.plan
            instrument_id = plan.instrument_id
            held = quantities.get(instrument_id, Decimal("0"))
            fills = [
                t
                for t in all_fills
                if t.instrument_id == instrument_id and self._fill_effective_start(t) > plan.after
            ]
            deferred = False
            for row in item.rows:
                if row.timestamp <= plan.after or row.timestamp > plan.through:
                    continue
                trade_id = _funding_trade_id(instrument_id, row.timestamp)
                if trade_id in self._charged_ids:
                    continue
                quantity = held - sum(
                    (t.quantity for t in fills if self._fill_after_settlement(t, row.timestamp)),
                    Decimal("0"),
                )
                if quantity == 0:
                    continue
                mark = self._mark_for_settlement(instrument_id, row.timestamp, as_of, fills)
                if mark is None:
                    logger.warning(
                        "funding_charge_deferred_no_mark",
                        extra={"instrument_id": instrument_id, "after": plan.after.isoformat()},
                    )
                    deferred = True
                    break
                rate = Decimal(str(row.rate))
                paid = quantity * mark * rate
                self._log.save_trade(
                    Trade(
                        trade_id=trade_id,
                        instrument_id=instrument_id,
                        # When it was booked, so recovery orders it after the book it was added to.
                        timestamp=as_of,
                        quantity=Decimal("0"),
                        price=mark,
                        fees=paid,
                        reason=FUNDING_LINE_REASON,
                    )
                )
                self._charged_ids.add(trade_id)
                total -= paid
                _log_funding_charge(
                    FundingChargedEvent(
                        timestamp=as_of,
                        settled_at=row.timestamp.astimezone(timezone.utc),
                        trade_id=trade_id,
                        instrument_id=instrument_id,
                        quantity=quantity,
                        mark_price=mark,
                        funding_rate=rate,
                        fees_paid=paid,
                        funding_pnl=-paid,
                    )
                )
            if not deferred:
                current_through = self._through.get(instrument_id)
                new_through = (
                    plan.through if current_through is None else max(current_through, plan.through)
                )
                self._through[instrument_id] = new_through
                history = self._step_marks.get(instrument_id)
                if history is not None:
                    kept = [(ts, m) for ts, m in history if ts > new_through]
                    if kept:
                        self._step_marks[instrument_id] = kept
                    else:
                        self._step_marks.pop(instrument_id, None)
        return total

    def charge(
        self,
        as_of: datetime,
        quantities: Mapping[str, Decimal],
        marks: Mapping[str, Decimal],
    ) -> Decimal:
        plans = self.plan_charge(as_of, quantities, marks)
        if self._pending_fetches is not None:
            if plans:
                self._pending_fetches.append((as_of, plans))
            return Decimal("0")
        if not plans:
            return Decimal("0")
        fetched = self.fetch_planned(plans)
        return self.apply_fetched(as_of, quantities, fetched)

    def summary(self) -> PerpFundingSummary:
        by_instrument: Dict[str, Decimal] = {}
        lines = self._log.get_funding_lines()
        for line in lines:
            by_instrument[line.instrument_id] = (
                by_instrument.get(line.instrument_id, Decimal("0")) - line.fees
            )
        return PerpFundingSummary(
            funding_pnl=sum(by_instrument.values(), Decimal("0")),
            by_instrument=by_instrument,
            settlements_charged=len(lines),
        )

    def export_checkpoint_state(self) -> dict[str, object]:
        raise NotImplementedError("a paper or live book resumes from its trade log")

    def restore_checkpoint_state(self, state: dict[str, object]) -> None:
        raise NotImplementedError("a paper or live book resumes from its trade log")

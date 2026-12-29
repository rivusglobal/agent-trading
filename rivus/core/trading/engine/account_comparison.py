"""Per-instrument record-against-account comparison and shared closable-quantity rule."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal
from enum import StrEnum
from types import MappingProxyType
from typing import Callable, Optional, Protocol, TypeVar, runtime_checkable

from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.contracts.venue.ticker import venue_symbol

_PosT = TypeVar("_PosT")

CONFIRM_GAP_SECONDS = 5.0
UNKNOWN_EMAIL_SUPPRESS_SECONDS = 60.0
UNANSWERED_PAUSE_SECONDS = 180.0
REQUIRED_EQUAL_CHECKS_TO_RESUME = 2
PERIODIC_COMPARE_INTERVAL_SECONDS = 60.0


def format_quantity(value: Decimal) -> str:
    """Format ``value`` plainly without trailing zeroes or scientific notation."""
    fixed = format(value.normalize(), "f")
    if "." in fixed:
        fixed = fixed.rstrip("0").rstrip(".")
    return "0" if fixed == "-0" else fixed


def format_instrument_symbol(instrument_id: str) -> str:
    """Customer-facing symbol of an instrument id (ticker or exchange pair)."""
    if ":" not in instrument_id:
        return instrument_id
    return venue_symbol(instrument_id)


class FirstStartHoldingError(RuntimeError):
    """Refuses a brand-new bot whose account already holds an instrument it trades."""

    def __init__(self, instrument_id: str, quantity: Decimal) -> None:
        self.instrument_id = instrument_id
        self.quantity = quantity
        symbol = format_instrument_symbol(instrument_id)
        qty_text = format_quantity(abs(quantity))
        super().__init__(
            f"This account already holds {qty_text} {symbol}. Use an account without {symbol}."
        )


class AccountComparisonStatus(StrEnum):
    """Per-instrument comparison outcome between the bot's server record and the account."""

    MATCHED = "matched"
    NOT_KNOWN_YET = "not_known_yet"
    UNANSWERED = "unanswered"
    MISMATCH = "mismatch"
    POSSIBLE_SPLIT = "possible_split"


@dataclass(frozen=True)
class AccountCompareContext:
    """Extra evidence supplied by an adapter for one comparison pass."""

    settled_unclaimed: Collection[str] = ()
    explained_orders: Collection[str] = ()
    confirmed_splits: Mapping[str, Decimal] = MappingProxyType({})
    force_confirm: bool = False


@dataclass(frozen=True)
class InstrumentAccountState:
    """One quiesced read of ``instrument_id`` against the bot's own record."""

    instrument_id: str
    record_quantity: Decimal
    account_quantity: Decimal
    free_quantity: Decimal
    order_step: Decimal
    is_contract: bool
    is_equity: bool
    settled_unclaimed: bool = False
    explained_by_order: bool = False
    confirmed_split_ratio: Optional[Decimal] = None
    settled_payout_price: Optional[Decimal] = None


@dataclass(frozen=True)
class InstrumentComparison:
    """Committed comparison state for one instrument."""

    instrument_id: str
    status: AccountComparisonStatus
    record_quantity: Decimal
    account_quantity: Decimal
    free_quantity: Decimal
    is_contract: bool
    is_equity: bool
    reason: str = ""
    way_out: str = ""
    observed_at: Optional[datetime] = None
    suppress_email: bool = False
    pending_since: Optional[datetime] = None
    consecutive_equal: int = 0

    def blocks_opening(self) -> bool:
        """Whether orders that open or add exposure on this instrument must not be sent."""
        return self.status is not AccountComparisonStatus.MATCHED


@dataclass(frozen=True)
class OrderFillSnapshot:
    """Minimal filled/status snapshot of one own order for sandwich consistency reads."""

    order_id: str
    instrument_id: str
    filled_quantity: Decimal
    is_terminal: bool
    is_unknown: bool = False


def within_order_step(
    record_quantity: Decimal, account_quantity: Decimal, order_step: Decimal
) -> bool:
    """Whether ``account_quantity`` agrees with ``record_quantity`` within one order step.

    No percentage tolerance is ever used; opposite non-zero signs always differ.
    """
    if (
        record_quantity != 0
        and account_quantity != 0
        and (record_quantity > 0) != (account_quantity > 0)
    ):
        return False
    gap = abs(account_quantity - record_quantity)
    if order_step <= 0:
        return gap == 0
    return gap < order_step


def closable_position_quantity(
    position_quantity: Decimal,
    comparison: Optional[InstrumentComparison],
) -> Decimal:
    """One shared rule for how much a protective stop or loss limit may close now.

    Returns the signed closing delta (negative to close a long, positive to close a short),
    or ``Decimal("0")`` when no closing order may be sent until the customer clears the pause.
    """
    if position_quantity == 0:
        return Decimal("0")
    if comparison is None or comparison.status in (
        AccountComparisonStatus.MATCHED,
        AccountComparisonStatus.NOT_KNOWN_YET,
        AccountComparisonStatus.UNANSWERED,
    ):
        return -position_quantity
    if comparison.status is AccountComparisonStatus.POSSIBLE_SPLIT:
        return Decimal("0")

    is_long = position_quantity > 0
    available = comparison.account_quantity if comparison.is_contract else comparison.free_quantity
    if available == 0 or (available > 0) != is_long:
        return Decimal("0")
    capped = min(abs(position_quantity), abs(available))
    return -capped if is_long else capped


def _mapped_qty(quantities: Mapping[str, Decimal], instrument_id: str) -> Decimal:
    return quantities[instrument_id] if instrument_id in quantities else Decimal("0")


def split_shared_spot_coin_quantities(
    instrument_ids: Sequence[str],
    record_quantities: Mapping[str, Decimal],
    account_quantities: Mapping[str, Decimal],
    free_quantities: Mapping[str, Decimal],
) -> tuple[dict[str, Decimal], dict[str, Decimal]]:
    """Attribute one shared spot base-coin balance across pairs that share that base coin."""
    spot_prefixes = require_venue_descriptors().spot_instrument_prefixes()
    groups: dict[str, list[str]] = {}
    for iid in instrument_ids:
        prefix = iid.partition(":")[0]
        key = f"{prefix}:{venue_symbol(iid).split('-')[0]}" if prefix in spot_prefixes else iid
        groups.setdefault(key, []).append(iid)
    zero = Decimal("0")
    effective_account: dict[str, Decimal] = {}
    effective_free: dict[str, Decimal] = {}
    for pairs in groups.values():
        if len(pairs) == 1:
            only = pairs[0]
            effective_account[only] = _mapped_qty(account_quantities, only)
            effective_free[only] = _mapped_qty(free_quantities, only)
            continue
        total_record = sum((_mapped_qty(record_quantities, iid) for iid in pairs), zero)
        for iid in pairs:
            other_record = total_record - _mapped_qty(record_quantities, iid)
            attributable = max(zero, _mapped_qty(account_quantities, iid) - other_record)
            effective_account[iid] = attributable
            effective_free[iid] = min(_mapped_qty(free_quantities, iid), attributable)
    return effective_account, effective_free


def read_orders_positions_sandwich(
    *,
    read_orders: Callable[[], Sequence[OrderFillSnapshot]],
    read_positions: Callable[[], _PosT],
    max_attempts: int = 3,
) -> tuple[bool, bool, tuple[OrderFillSnapshot, ...], Optional[_PosT]]:
    """Read own orders, then positions, then own orders again; retry if a fill changed.

    Returns ``(stable, has_unknown_order, orders_snapshot, positions)``.
    """
    latest: tuple[OrderFillSnapshot, ...] = ()
    for _ in range(max_attempts):
        first = tuple(sorted(read_orders(), key=lambda o: o.order_id))
        if any(order.is_unknown for order in first):
            return False, True, first, None
        positions = read_positions()
        second = tuple(sorted(read_orders(), key=lambda o: o.order_id))
        latest = second
        if any(order.is_unknown for order in second):
            return False, True, second, None
        if [(o.order_id, o.filled_quantity, o.is_terminal) for o in first] == [
            (o.order_id, o.filled_quantity, o.is_terminal) for o in second
        ]:
            return True, False, second, positions
    return False, False, latest, None


def _side_size_desc(quantity: Decimal) -> str:
    if quantity == 0:
        return "0"
    side = "long" if quantity > 0 else "short"
    return f"{format_quantity(abs(quantity))} {side}"


def _build_way_out(state: InstrumentAccountState) -> str:
    symbol = format_instrument_symbol(state.instrument_id)
    return (
        f"The bot has stopped opening new positions in {symbol} while they differ. "
        "Check your account, then use Check again or Stop the bot. "
        "Stopping the bot does not close positions at your broker or exchange."
    )


def _contract_venue_label(instrument_id: str) -> str:
    prefix = instrument_id.partition(":")[0]
    if prefix.startswith("okx_"):
        return "OKX"
    return "exchange"


def _build_contract_mismatch_text(
    state: InstrumentAccountState, observed_at: datetime
) -> tuple[str, str]:
    symbol = format_instrument_symbol(state.instrument_id)
    seen = observed_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    expected_desc = _side_size_desc(state.record_quantity)
    actual_desc = _side_size_desc(state.account_quantity)
    venue_label = _contract_venue_label(state.instrument_id)
    closing = (
        f"Please check your {venue_label} account, then use Check again or Stop the bot in Rivus. "
        f"Stopping the bot does not close positions on {venue_label}."
    )
    if state.record_quantity != 0 and state.account_quantity == 0:
        msg = (
            f"Your bot's stop-loss is not working. Your {venue_label} account no longer holds a "
            f"position in {symbol}, although the bot expected {expected_desc}. Rivus sent no "
            f"stop-loss order. This can happen when you or another app trades the same contract. "
            f"Seen at {seen}. The bot has stopped opening new positions in {symbol}. {closing}"
        )
        return msg, closing
    if (
        state.record_quantity != 0
        and state.account_quantity != 0
        and (state.record_quantity > 0) != (state.account_quantity > 0)
    ):
        msg = (
            f"Your bot's stop-loss is not working. Your {venue_label} account now holds "
            f"{actual_desc} in {symbol}, although the bot expected {expected_desc}. Rivus sent no "
            f"stop-loss order, and Rivus will not close this position for you. Losses on it are "
            f"not limited by Rivus. Seen at {seen}. "
            f"The bot has stopped opening new positions in {symbol}. {closing}"
        )
        return msg, closing
    less_note = (
        f" The bot's stop-loss can close at most {actual_desc}, not {expected_desc}."
        if abs(state.account_quantity) < abs(state.record_quantity)
        else ""
    )
    msg = (
        f"Your {venue_label} account holds {actual_desc} in {symbol}, while the bot's record says "
        f"{expected_desc}.{less_note} Seen at {seen}. "
        f"The bot has stopped opening new positions in {symbol}. {closing}"
    )
    return msg, closing


def _build_mismatch_text(
    state: InstrumentAccountState,
    status: AccountComparisonStatus,
    observed_at: datetime,
) -> tuple[str, str]:
    if state.is_contract:
        return _build_contract_mismatch_text(state, observed_at)
    symbol = format_instrument_symbol(state.instrument_id)
    rec_text = format_quantity(state.record_quantity)
    acc_text = format_quantity(state.account_quantity)
    if status is AccountComparisonStatus.POSSIBLE_SPLIT:
        msg = (
            f"Your account holds {acc_text} {symbol}, while the bot's record says {rec_text}. "
            f"No broker order or confirmed split explains the difference, so opening and stop "
            f"orders are paused for {symbol}. Check for a stock split, then Check again or Stop "
            "the bot."
        )
        return msg, "Check again or Stop the bot."
    way_out = _build_way_out(state)
    msg = f"Your account holds {acc_text} {symbol}, the bot's record says {rec_text}. {way_out}"
    return msg, way_out


@runtime_checkable
class AccountComparisonAdapterHooks(Protocol):
    """ExecutionAdapter hook for syncing per-instrument comparisons and post-fill checks."""

    def update_account_comparison(self, comparison: "InstrumentComparison") -> None: ...

    def compare_after_fill(self, engine: object) -> None: ...


class AccountComparisonTracker:
    """Stateful per-instrument record-against-account comparator."""

    def __init__(self) -> None:
        self._comparisons: dict[str, InstrumentComparison] = {}
        self._pending_gap: dict[
            str, tuple[Decimal, Decimal, datetime, AccountComparisonStatus]
        ] = {}
        self._unanswered_since: dict[str, datetime] = {}
        self._unknown_since: dict[str, datetime] = {}
        self._paused_instruments: set[str] = set()

    def comparison(self, instrument_id: str) -> Optional[InstrumentComparison]:
        return self._comparisons.get(instrument_id)

    def all_comparisons(self) -> dict[str, InstrumentComparison]:
        return dict(self._comparisons)

    def needs_fast_recheck(self, instrument_id: str) -> bool:
        """True while awaiting 5-second gap confirmation, unknown order resolution, or retry."""
        return (
            instrument_id in self._pending_gap
            or instrument_id in self._unknown_since
            or instrument_id in self._unanswered_since
        )

    def record_unknown_order(self, instrument_id: str, now: datetime) -> InstrumentComparison:
        """An own order is in an unclear state: no new opening orders, no email for 1 minute."""
        started = self._unknown_since.setdefault(instrument_id, now)
        suppress = (now - started).total_seconds() < UNKNOWN_EMAIL_SUPPRESS_SECONDS
        prior = self._comparisons.get(instrument_id)
        zero = Decimal("0")
        symbol = format_instrument_symbol(instrument_id)
        verdict = InstrumentComparison(
            instrument_id=instrument_id,
            status=AccountComparisonStatus.NOT_KNOWN_YET,
            record_quantity=prior.record_quantity if prior is not None else zero,
            account_quantity=prior.account_quantity if prior is not None else zero,
            free_quantity=prior.free_quantity if prior is not None else zero,
            is_contract=prior.is_contract if prior is not None else False,
            is_equity=prior.is_equity if prior is not None else False,
            reason=(
                f"Order state is not known yet for {symbol}. "
                "No new order will be sent while waiting for the exchange."
            ),
            way_out="Check again or wait for the order to settle.",
            observed_at=now,
            suppress_email=suppress,
            pending_since=started,
            consecutive_equal=0,
        )
        self._paused_instruments.add(instrument_id)
        self._comparisons[instrument_id] = verdict
        return verdict

    def record_failure(
        self, instrument_id: str, now: datetime, *, venue_label: str = "exchange"
    ) -> InstrumentComparison:
        """A single bad/missing answer is never a difference; 3 minutes unanswered pauses."""
        started = self._unanswered_since.setdefault(instrument_id, now)
        elapsed = (now - started).total_seconds()
        prior = self._comparisons.get(instrument_id)
        zero = Decimal("0")
        if elapsed < UNANSWERED_PAUSE_SECONDS:
            if prior is not None:
                return prior
            verdict = InstrumentComparison(
                instrument_id=instrument_id,
                status=AccountComparisonStatus.MATCHED,
                record_quantity=zero,
                account_quantity=zero,
                free_quantity=zero,
                is_contract=False,
                is_equity=False,
                observed_at=now,
            )
            self._comparisons[instrument_id] = verdict
            return verdict

        symbol = format_instrument_symbol(instrument_id)
        verdict = InstrumentComparison(
            instrument_id=instrument_id,
            status=AccountComparisonStatus.UNANSWERED,
            record_quantity=prior.record_quantity if prior is not None else zero,
            account_quantity=prior.account_quantity if prior is not None else zero,
            free_quantity=prior.free_quantity if prior is not None else zero,
            is_contract=prior.is_contract if prior is not None else False,
            is_equity=prior.is_equity if prior is not None else False,
            reason=(
                f"Could not read your {venue_label} account for {symbol} for 3 minutes. "
                "Opening new positions is paused until the exchange answers."
            ),
            way_out="Check again or Stop the bot.",
            observed_at=now,
            pending_since=started,
            consecutive_equal=0,
        )
        self._paused_instruments.add(instrument_id)
        self._comparisons[instrument_id] = verdict
        return verdict

    def record_sample(
        self, state: InstrumentAccountState, now: datetime, *, force_confirm: bool = False
    ) -> InstrumentComparison:
        """Compare one quiesced snapshot of ``state``, enforcing 5s recheck and 2x-equal resume."""
        iid = state.instrument_id
        self._unanswered_since.pop(iid, None)
        self._unknown_since.pop(iid, None)
        equal = state.settled_unclaimed or within_order_step(
            state.record_quantity, state.account_quantity, state.order_step
        )
        prior = self._comparisons.get(iid)
        if equal:
            return self._handle_equal(state, prior, now)
        return self._handle_mismatch(state, prior, now, force_confirm=force_confirm)

    def _handle_equal(
        self,
        state: InstrumentAccountState,
        prior: Optional[InstrumentComparison],
        now: datetime,
    ) -> InstrumentComparison:
        iid = state.instrument_id
        self._pending_gap.pop(iid, None)
        was_paused = iid in self._paused_instruments or (
            prior is not None
            and prior.status
            in (
                AccountComparisonStatus.MISMATCH,
                AccountComparisonStatus.POSSIBLE_SPLIT,
                AccountComparisonStatus.UNANSWERED,
            )
        )
        clear_confirmed_split = (
            state.confirmed_split_ratio is not None
            and prior is not None
            and prior.status is AccountComparisonStatus.POSSIBLE_SPLIT
        )
        if was_paused and prior is not None and not clear_confirmed_split:
            equal_count = prior.consecutive_equal + 1
            if equal_count < REQUIRED_EQUAL_CHECKS_TO_RESUME:
                verdict = replace(prior, observed_at=now, consecutive_equal=equal_count)
                self._comparisons[iid] = verdict
                return verdict

        self._paused_instruments.discard(iid)
        verdict = InstrumentComparison(
            instrument_id=iid,
            status=AccountComparisonStatus.MATCHED,
            record_quantity=state.record_quantity,
            account_quantity=state.account_quantity,
            free_quantity=state.free_quantity,
            is_contract=state.is_contract,
            is_equity=state.is_equity,
            observed_at=now,
            consecutive_equal=0,
        )
        self._comparisons[iid] = verdict
        return verdict

    def _handle_mismatch(
        self,
        state: InstrumentAccountState,
        prior: Optional[InstrumentComparison],
        now: datetime,
        *,
        force_confirm: bool,
    ) -> InstrumentComparison:
        iid = state.instrument_id
        candidate = (
            AccountComparisonStatus.POSSIBLE_SPLIT
            if state.is_equity and not state.explained_by_order
            else AccountComparisonStatus.MISMATCH
        )
        already_paused = iid in self._paused_instruments or (
            prior is not None and prior.blocks_opening()
        )
        if not already_paused and not force_confirm:
            pending = self._pending_gap.get(iid)
            if (
                pending is None
                or pending[0] != state.record_quantity
                or pending[1] != state.account_quantity
            ):
                self._pending_gap[iid] = (
                    state.record_quantity,
                    state.account_quantity,
                    now,
                    candidate,
                )
                return self._keep_unpaused_prior(state, prior, now)
            if (now - pending[2]).total_seconds() < CONFIRM_GAP_SECONDS:
                return self._keep_unpaused_prior(state, prior, now)

        self._pending_gap.pop(iid, None)
        self._paused_instruments.add(iid)
        reason, way_out = _build_mismatch_text(state, candidate, now)
        verdict = InstrumentComparison(
            instrument_id=iid,
            status=candidate,
            record_quantity=state.record_quantity,
            account_quantity=state.account_quantity,
            free_quantity=state.free_quantity,
            is_contract=state.is_contract,
            is_equity=state.is_equity,
            reason=reason,
            way_out=way_out,
            observed_at=now,
            consecutive_equal=0,
        )
        self._comparisons[iid] = verdict
        return verdict

    def _keep_unpaused_prior(
        self,
        state: InstrumentAccountState,
        prior: Optional[InstrumentComparison],
        now: datetime,
    ) -> InstrumentComparison:
        if prior is not None:
            return prior
        verdict = InstrumentComparison(
            instrument_id=state.instrument_id,
            status=AccountComparisonStatus.MATCHED,
            record_quantity=state.record_quantity,
            account_quantity=state.record_quantity,
            free_quantity=state.record_quantity,
            is_contract=state.is_contract,
            is_equity=state.is_equity,
            observed_at=now,
        )
        self._comparisons[state.instrument_id] = verdict
        return verdict

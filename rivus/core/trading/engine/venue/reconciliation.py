"""Shared primitive for seeding a restarted engine's tracker from venue state.

Every live venue's ``reconcile_at_startup``
needs the same decision once it has read a venue-reported quantity for one
instrument: does the book hold nothing of it (book the venue's position at the
venue's entry price), does it already match (nothing to do), or did the trade
log restore a different quantity a moment earlier (book only the
venue-vs-recovered delta, keeping the recovered cost basis)? Either way the
move is a trade in the log, so a later restart replays to the same book.
Duplicating that three-way branch per venue is exactly the drift this module
exists to prevent.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import ROUND_FLOOR, ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from typing import (
    TYPE_CHECKING,
    Callable,
    Final,
    Optional,
    Protocol,
    cast,
    runtime_checkable,
)

from rivus.core.contracts.portfolio import Trade, TradeFillType
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.contracts.venue.ticker import venue_symbol
from rivus.core.trading.engine.account_comparison import (
    AccountCompareContext,
    FirstStartHoldingError,
    InstrumentAccountState,
    split_shared_spot_coin_quantities,
)
from rivus.core.trading.engine.venue.own_orders import is_own_client_order_id
from rivus.core.trading.engine.venue.types import (
    RestingOrder,
    StartupAdjustment,
    StartupReconcileReason,
    VenuePositionSeed,
)

if TYPE_CHECKING:
    from rivus.core.trading.engine.trading_engine import TradingEngine
    from rivus.core.trading.live.execution_engine import VenuePosition

logger = logging.getLogger(__name__)

# trade_id prefix of the trade that brings a restored book to a venue that holds nothing of it.
FLAT_RECONCILE_TRADE_PREFIX = "startup-flat-reconcile:"
# trade_id prefix of the trade that brings the book down to the coins of a delisted spot pair.
DELISTED_RECONCILE_TRADE_PREFIX = "startup-delisted-reconcile:"
_MAX_ORDERS_IN_REFUSAL = 2
_SETTLEMENT_FILL_TYPE: Final[TradeFillType] = "settlement"

# Maximum relative divergence between broker mark and fresh bar close before an
# equity instrument fails closed for basis mismatch (asymmetric split lag).
EQUITY_PRICE_BASIS_TOLERANCE = Decimal("0.25")

# Maximum relative notional drift for a broker quantity/cost change to be
# classified as an intraday notional-preserving stock split.
NOTIONAL_SPLIT_TOLERANCE = Decimal("0.0025")

# Maximum relative cost-basis drift when confirming a discrete split ratio
# (including reverse/forward splits with fractional cash-in-lieu).
DISCRETE_SPLIT_PRICE_TOLERANCE = Decimal("0.0025")

# Non-split ratio exclusion band around 1.0 (rejects small manual +/-1% share edits).
_MIN_FORWARD_SPLIT_RATIO = Decimal("1.1")
_MAX_REVERSE_SPLIT_RATIO = Decimal("0.9")

# Exponent bound preventing Decimal overflow/underflow traps in split arithmetic.
_MAX_SPLIT_DECIMAL_EXPONENT: Final[int] = 100

# Canonical coprime (new_shares, old_shares) discrete equity split ratios.
_DISCRETE_SPLIT_RATIOS: Final[tuple[tuple[int, int], ...]] = (
    (1, 2),
    (1, 3),
    (1, 4),
    (1, 5),
    (1, 6),
    (1, 7),
    (1, 8),
    (1, 9),
    (1, 10),
    (1, 11),
    (1, 12),
    (1, 14),
    (1, 15),
    (1, 16),
    (1, 18),
    (1, 20),
    (1, 25),
    (1, 30),
    (1, 40),
    (1, 50),
    (1, 60),
    (1, 75),
    (1, 100),
    (1, 150),
    (1, 200),
    (1, 250),
    (1, 500),
    (2, 1),
    (3, 1),
    (4, 1),
    (5, 1),
    (6, 1),
    (7, 1),
    (8, 1),
    (9, 1),
    (10, 1),
    (11, 1),
    (12, 1),
    (14, 1),
    (15, 1),
    (16, 1),
    (18, 1),
    (20, 1),
    (25, 1),
    (30, 1),
    (40, 1),
    (50, 1),
    (100, 1),
    (3, 2),
    (2, 3),
    (4, 3),
    (3, 4),
    (5, 4),
    (4, 5),
    (5, 3),
    (3, 5),
    (5, 2),
    (2, 5),
    (7, 5),
    (5, 7),
    (7, 4),
    (4, 7),
    (7, 3),
    (3, 7),
    (7, 2),
    (2, 7),
    (8, 5),
    (5, 8),
    (10, 3),
    (3, 10),
)


@dataclass(frozen=True)
class EquitySplitQuote:
    """Restored book state vs broker state for equity split confirmation."""

    old_quantity: Decimal
    old_entry_price: Decimal
    broker_quantity: Decimal
    broker_entry_price: Decimal
    broker_mark_price: Optional[Decimal] = None


@dataclass(frozen=True)
class EquitySplitSyncRecord:
    """Confirmed equity split details persisted to the WAL and synced across engine state."""

    instrument_id: str
    ratio: Decimal
    pre_split_quantity: Decimal
    broker_quantity: Decimal
    split_entry_price: Decimal
    timestamp: datetime


@runtime_checkable
class _EquitySplitEngineHooks(Protocol):
    def explicit_split_ratio_since_last_wal_event(
        self, instrument_id: str
    ) -> Optional[Decimal]: ...

    def on_confirmed_equity_split_synced(self, record: EquitySplitSyncRecord) -> None: ...


@runtime_checkable
class _ProtectiveExitEvictionHooks(Protocol):
    def evict_orphaned_protective_exit(self, instrument_id: str) -> None: ...


@runtime_checkable
class _BrokerSyncHooks(Protocol):
    def on_broker_position_synced(self, snapshot_timestamp: datetime | None = None) -> None: ...


@runtime_checkable
class _BasisPauseHooks(Protocol):
    def pause_instrument_basis_mismatch(self, instrument_id: str) -> None: ...


def _is_bounded_decimal(value: Decimal) -> bool:
    return value.is_finite() and abs(value.adjusted()) <= _MAX_SPLIT_DECIMAL_EXPONENT


def _is_valid_positive_price(price: Decimal | None) -> bool:
    return price is not None and _is_bounded_decimal(price) and price > 0


def _pause_on_invalid_broker_price(
    engine: "TradingEngine",
    instrument_id: str,
    entry_price: Decimal | None,
    mark_price: Decimal | None,
) -> None:
    if isinstance(engine, _BasisPauseHooks):
        engine.pause_instrument_basis_mismatch(instrument_id)
    logger.warning(
        "startup_equity_position_invalid_price",
        extra={
            "instrument_id": instrument_id,
            "venue_entry_price": str(entry_price) if entry_price is not None else None,
            "venue_mark_price": str(mark_price) if mark_price is not None else None,
        },
    )


def is_price_basis_mismatched(
    broker_mark: Decimal,
    bar_close: Decimal,
    *,
    tolerance: Decimal = EQUITY_PRICE_BASIS_TOLERANCE,
) -> bool:
    """Return True when ``broker_mark / bar_close`` diverges from 1 by more than ``tolerance``."""
    if not broker_mark.is_finite() or not bar_close.is_finite():
        return False
    if broker_mark <= 0 or bar_close <= 0:
        return False
    ratio = broker_mark / bar_close
    return abs(ratio - Decimal("1")) > tolerance


def is_notional_preserving_split(
    old_quantity: Decimal,
    old_entry_price: Decimal,
    new_quantity: Decimal,
    new_entry_price: Decimal,
    *,
    tolerance: Decimal = NOTIONAL_SPLIT_TOLERANCE,
) -> bool:
    """Return True when a same-side broker quantity change preserves notional within tolerance."""
    if (
        not _is_bounded_decimal(old_quantity)
        or not _is_bounded_decimal(new_quantity)
        or not _is_bounded_decimal(tolerance)
        or tolerance < 0
        or old_quantity == 0
        or new_quantity == 0
        or new_quantity == old_quantity
    ):
        return False
    if (old_quantity > 0) != (new_quantity > 0):
        return False
    if not _is_valid_positive_price(old_entry_price) or not _is_valid_positive_price(
        new_entry_price
    ):
        return False
    qty_ratio = new_quantity / old_quantity
    if _MAX_REVERSE_SPLIT_RATIO < qty_ratio < _MIN_FORWARD_SPLIT_RATIO:
        return False
    if (qty_ratio > Decimal("1") and new_entry_price >= old_entry_price) or (
        qty_ratio < Decimal("1") and new_entry_price <= old_entry_price
    ):
        return False
    old_notional = abs(old_quantity) * old_entry_price
    new_notional = abs(new_quantity) * new_entry_price
    ratio = new_notional / old_notional
    return ratio.is_finite() and abs(ratio - Decimal("1")) <= tolerance


def _discrete_split_quantities(exact_abs_qty: Decimal) -> tuple[Decimal, Decimal, Decimal]:
    """Discrete whole-share counts compatible with fractional cash-in-lieu or rounding."""
    return (
        exact_abs_qty.to_integral_value(rounding=ROUND_FLOOR),
        exact_abs_qty.to_integral_value(rounding=ROUND_HALF_UP),
        exact_abs_qty.to_integral_value(rounding=ROUND_HALF_EVEN),
    )


def _looks_like_manual_buy_at_mark(
    quote: EquitySplitQuote,
    expected_split_entry: Decimal,
    price_tolerance: Decimal,
) -> bool:
    """True when broker avg cost matches a manual add at ``broker_mark_price`` better than split."""
    mark = quote.broker_mark_price
    if not _is_valid_positive_price(mark) or mark is None:
        return False
    abs_old = abs(quote.old_quantity)
    abs_new = abs(quote.broker_quantity)
    if abs_new <= abs_old:
        return False
    delta = abs_new - abs_old
    manual_avg = (abs_old * quote.old_entry_price + delta * mark) / abs_new
    if not manual_avg.is_finite() or manual_avg <= 0:
        return False
    manual_err = abs(quote.broker_entry_price / manual_avg - Decimal("1"))
    split_abs_err = abs(quote.broker_entry_price - expected_split_entry)
    manual_abs_err = abs(quote.broker_entry_price - manual_avg)
    return manual_err <= price_tolerance and manual_abs_err < split_abs_err


def _matches_explicit_split(
    quote: EquitySplitQuote,
    ratio: Decimal,
    price_tolerance: Decimal,
) -> bool:
    if not _is_valid_positive_price(ratio) or ratio == Decimal("1"):
        return False
    expected_entry = quote.old_entry_price / ratio
    if not expected_entry.is_finite() or expected_entry <= 0:
        return False
    if abs(quote.broker_entry_price / expected_entry - Decimal("1")) > price_tolerance:
        return False
    if _looks_like_manual_buy_at_mark(quote, expected_entry, price_tolerance):
        return False
    expected_abs_qty = abs(quote.old_quantity) * ratio
    if not expected_abs_qty.is_finite() or expected_abs_qty <= 0:
        return False
    broker_abs_qty = abs(quote.broker_quantity)
    qty_ratio_err = abs(broker_abs_qty / expected_abs_qty - Decimal("1"))
    discrete_qtys = _discrete_split_quantities(expected_abs_qty)
    return qty_ratio_err <= NOTIONAL_SPLIT_TOLERANCE or broker_abs_qty in discrete_qtys


def _match_discrete_split(
    quote: EquitySplitQuote,
    price_tolerance: Decimal,
) -> Optional[Decimal]:
    abs_old = abs(quote.old_quantity)
    abs_new = abs(quote.broker_quantity)
    best_ratio: Optional[Decimal] = None
    best_error: Optional[Decimal] = None
    for numerator, denominator in _DISCRETE_SPLIT_RATIOS:
        num = Decimal(numerator)
        den = Decimal(denominator)
        expected_entry = quote.old_entry_price * den / num
        if not expected_entry.is_finite() or expected_entry <= 0:
            continue
        price_error = abs(quote.broker_entry_price / expected_entry - Decimal("1"))
        if price_error > price_tolerance:
            continue
        if _looks_like_manual_buy_at_mark(quote, expected_entry, price_tolerance):
            continue
        exact_abs_qty = abs_old * num / den
        if not exact_abs_qty.is_finite() or exact_abs_qty <= 0:
            continue
        exact_match = abs(abs_new / exact_abs_qty - Decimal("1")) <= NOTIONAL_SPLIT_TOLERANCE
        discrete_match = abs_new in _discrete_split_quantities(exact_abs_qty)
        if not exact_match and not discrete_match:
            continue
        if best_error is None or price_error < best_error:
            best_error = price_error
            best_ratio = num / den
    return best_ratio


def confirm_equity_split_ratio(
    quote: EquitySplitQuote,
    *,
    explicit_split_ratio: Optional[Decimal] = None,
    price_tolerance: Decimal = DISCRETE_SPLIT_PRICE_TOLERANCE,
) -> Optional[Decimal]:
    """Return the confirmed split ratio (new shares per old share), or ``None`` if unconfirmed.

    Confirms a broker quantity/cost change ONLY via:
    (a) an explicit warmup/bar split factor whose price basis and share count match the broker, or
    (b) a canonical discrete forward/reverse split (exact notional-preserving or fractional
        cash-in-lieu) whose adjusted cost basis agrees with the broker entry price within
        ``price_tolerance`` and is not explained by a manual buy at ``broker_mark_price``.
    Non-split manual buys/sells return ``None``.
    """
    if (
        not _is_bounded_decimal(quote.old_quantity)
        or not _is_bounded_decimal(quote.broker_quantity)
        or not _is_bounded_decimal(price_tolerance)
        or price_tolerance < 0
        or quote.old_quantity == 0
        or quote.broker_quantity == 0
        or quote.broker_quantity == quote.old_quantity
        or (quote.old_quantity > 0) != (quote.broker_quantity > 0)
        or not _is_valid_positive_price(quote.old_entry_price)
        or not _is_valid_positive_price(quote.broker_entry_price)
    ):
        return None
    if explicit_split_ratio is not None and _matches_explicit_split(
        quote, explicit_split_ratio, price_tolerance
    ):
        return explicit_split_ratio
    return _match_discrete_split(quote, price_tolerance)


def sync_confirmed_equity_splits(
    engine: "TradingEngine",
    positions: Mapping[str, "VenuePosition"],
    *,
    instrument_ids: Sequence[str],
    dust: Callable[[str], Decimal],
) -> dict[str, Decimal]:
    """Sync only confirmed equity splits from broker positions before account comparison.

    Returns ``{instrument_id: confirmed_ratio}`` for instruments whose book was updated.
    Non-split discrepancies are left untouched so account comparison pauses them normally.
    """
    if is_first_start_bot(engine) or not positions:
        return {}
    hooks = (
        cast(_EquitySplitEngineHooks, engine)
        if issubclass(type(engine), _EquitySplitEngineHooks)
        else None
    )
    now = datetime.now(timezone.utc)
    confirmed: dict[str, Decimal] = {}
    for instrument_id in instrument_ids:
        broker_pos = positions.get(instrument_id)
        if broker_pos is None or broker_pos.quantity == 0:
            continue
        entry_price = broker_pos.entry_price
        mark_price = broker_pos.mark_price
        if (
            entry_price is None
            or mark_price is None
            or not _is_valid_positive_price(entry_price)
            or not _is_valid_positive_price(mark_price)
        ):
            continue
        book_pos = engine._tracker.portfolio.get_position(instrument_id)
        if book_pos is None or book_pos.is_flat:
            continue
        explicit_ratio = (
            hooks.explicit_split_ratio_since_last_wal_event(instrument_id)
            if hooks is not None
            else None
        )
        ratio = confirm_equity_split_ratio(
            EquitySplitQuote(
                old_quantity=book_pos.quantity,
                old_entry_price=book_pos.entry_price,
                broker_quantity=broker_pos.quantity,
                broker_entry_price=entry_price,
                broker_mark_price=mark_price,
            ),
            explicit_split_ratio=explicit_ratio,
        )
        if ratio is None:
            continue
        split_entry_price = book_pos.entry_price / ratio
        if not _is_valid_positive_price(split_entry_price):
            continue
        synced = sync_broker_authoritative_position(
            engine,
            VenuePositionSeed(
                instrument_id=instrument_id,
                venue_quantity=broker_pos.quantity,
                entry_price=split_entry_price,
                mark_price=mark_price,
            ),
            dust=dust(instrument_id),
            snapshot_timestamp=now,
        )
        if not synced:
            continue
        if hooks is not None:
            hooks.on_confirmed_equity_split_synced(
                EquitySplitSyncRecord(
                    instrument_id=instrument_id,
                    ratio=ratio,
                    pre_split_quantity=book_pos.quantity,
                    broker_quantity=broker_pos.quantity,
                    split_entry_price=split_entry_price,
                    timestamp=now,
                )
            )
        confirmed[instrument_id] = ratio
    return confirmed


@dataclass(frozen=True)
class AccountStartupSnapshot:
    """Typed startup holdings and rules passed from a venue adapter to the shared comparator."""

    account_quantities: Mapping[str, Decimal]
    free_quantities: Mapping[str, Decimal]
    order_step: Callable[[str], Decimal]
    is_contract: Callable[[str], bool]
    is_equity: Callable[[str], bool]
    context: AccountCompareContext | None = None
    excluded: Collection[str] = ()


def is_first_start_bot(engine: "TradingEngine") -> bool:
    """Whether ``engine`` has never saved trades or sent orders."""
    return (
        not engine._trades
        and not engine.adopted_order_ids
        and not engine.recovered_working.instruments
        and not engine.had_prior_record
    )


def reconcile_instruments_against_account(
    engine: "TradingEngine",
    instrument_ids: Sequence[str],
    snapshot: AccountStartupSnapshot,
) -> None:
    """Refuse a first start over existing holdings; otherwise compare without overwriting."""
    if is_first_start_bot(engine):
        for instrument_id in instrument_ids:
            held = (
                snapshot.account_quantities[instrument_id]
                if instrument_id in snapshot.account_quantities
                else Decimal("0")
            )
            if held == 0:
                continue
            step = snapshot.order_step(instrument_id)
            if step <= 0 or abs(held) >= step:
                raise FirstStartHoldingError(instrument_id, held)
    ctx = AccountCompareContext() if snapshot.context is None else snapshot.context
    excluded = set(snapshot.excluded)
    active = [
        instrument_id
        for instrument_id in instruments_to_reconcile(engine, instrument_ids)
        if instrument_id not in excluded
    ]
    record_quantities = {i: engine._tracker.get_position_quantity(i) for i in active}
    account_quantities, free_quantities = split_shared_spot_coin_quantities(
        active,
        record_quantities,
        snapshot.account_quantities,
        snapshot.free_quantities,
    )
    for instrument_id in active:
        record_qty = record_quantities[instrument_id]
        account_qty = account_quantities[instrument_id]
        step = (
            Decimal("0")
            if record_qty == 0 and account_qty == 0
            else snapshot.order_step(instrument_id)
        )
        engine.record_account_comparison_sample(
            InstrumentAccountState(
                instrument_id=instrument_id,
                record_quantity=record_qty,
                account_quantity=account_qty,
                free_quantity=free_quantities[instrument_id],
                order_step=step,
                is_contract=snapshot.is_contract(instrument_id),
                is_equity=snapshot.is_equity(instrument_id),
                settled_unclaimed=(
                    instrument_id in ctx.settled_unclaimed
                    or engine.is_settled_unclaimed(instrument_id, account_qty, step)
                ),
                explained_by_order=instrument_id in ctx.explained_orders,
                confirmed_split_ratio=ctx.confirmed_splits.get(instrument_id),
            ),
            force_confirm=True,
        )


def _evict_orphaned_protective_exit(engine: "TradingEngine", instrument_id: str) -> None:
    """Evict both active and recovered protective-exit state for a flat instrument."""
    if issubclass(type(engine), _ProtectiveExitEvictionHooks):
        cast(_ProtectiveExitEvictionHooks, engine).evict_orphaned_protective_exit(instrument_id)


def sync_broker_authoritative_position(
    engine: "TradingEngine",
    seed: VenuePositionSeed,
    *,
    dust: Decimal,
    snapshot_timestamp: datetime | None = None,
) -> bool:
    """Synchronize a held live equity position directly from the broker's quantity, cost, and mark.

    Used by live equity venues (Alpaca, Robinhood) where the broker's
    ``quantity``, ``average_cost``, and ``mark_price`` are authoritative across
    splits and offline owner fills. Updates the tracker in place whenever
    quantity, cost basis, or mark diverges, preserving cash/cost accounting
    consistency and persisting a portfolio snapshot when a sink is attached.
    """
    instrument_id = seed.instrument_id
    if (
        not seed.venue_quantity.is_finite()
        or seed.venue_quantity == 0
        or not _is_valid_positive_price(seed.entry_price)
        or not _is_valid_positive_price(seed.mark_price)
    ):
        _pause_on_invalid_broker_price(engine, instrument_id, seed.entry_price, seed.mark_price)
        return False
    tracker = engine._tracker
    prior = tracker.portfolio.get_position(instrument_id)
    prior_qty = prior.quantity if prior is not None else Decimal("0")
    prior_entry = prior.entry_price if prior is not None else None
    changed = tracker.sync_broker_position(
        instrument_id=instrument_id,
        quantity=seed.venue_quantity,
        entry_price=seed.entry_price,
        current_price=seed.mark_price,
    )
    if not changed:
        return False
    if issubclass(type(engine), _BrokerSyncHooks):
        cast(_BrokerSyncHooks, engine).on_broker_position_synced(snapshot_timestamp)
    qty_delta = abs(seed.venue_quantity - prior_qty)
    entry_changed = prior_entry is not None and prior_entry != seed.entry_price
    if prior_qty != 0 and (qty_delta > 0 or entry_changed):
        level = logging.WARNING if qty_delta >= dust or entry_changed else logging.INFO
        logger.log(
            level,
            "startup_equity_position_synced",
            extra={
                "instrument_id": instrument_id,
                "book_quantity": str(prior_qty),
                "venue_quantity": str(seed.venue_quantity),
                "book_entry_price": str(prior_entry) if prior_entry is not None else None,
                "venue_entry_price": str(seed.entry_price),
                "mark_price": str(seed.mark_price),
            },
        )
    return True


def reconcile_equity_positions(
    engine: "TradingEngine",
    positions: Mapping[str, "VenuePosition"],
    *,
    dust: Callable[[str], Decimal],
) -> None:
    """Broker-authoritative startup reconciliation for live equity venues."""
    if not positions:
        logger.info("Equity position reconciliation: no existing positions")
        return
    synced = 0
    for instrument_id, position in positions.items():
        if position.quantity == 0:
            continue
        entry_price = position.entry_price
        mark_price = position.mark_price
        if (
            entry_price is None
            or mark_price is None
            or not _is_valid_positive_price(entry_price)
            or not _is_valid_positive_price(mark_price)
        ):
            _pause_on_invalid_broker_price(engine, instrument_id, entry_price, mark_price)
            continue
        if sync_broker_authoritative_position(
            engine,
            VenuePositionSeed(
                instrument_id=instrument_id,
                venue_quantity=position.quantity,
                entry_price=entry_price,
                mark_price=mark_price,
            ),
            dust=dust(instrument_id),
        ):
            synced += 1
    logger.info("Equity position reconciliation complete", extra={"positions_synced": synced})


class RenamedHoldingError(ValueError):
    """The strategy names a share or coin of the book under another id. One balance at the exchange
    then stands for both ids, and moving the book would need a price nobody has when the currency
    changes. The message is for the owner."""

    def __init__(self, held: str, named: str) -> None:
        shared = held.partition(":")[0] in require_venue_descriptors().shared_coin_prefixes()
        held, named = _shown(held), _shown(named)
        way_out = (
            f"Put {held} back, or sell or move the coins and start a new bot."
            if shared
            else f"Start a new bot for {named}."
        )
        # The bot list shows 200 characters.
        super().__init__(
            f"The bot is stopped and protects nothing. It has {held}, the strategy names {named}. "
            f"{way_out}"
        )


def _shown(instrument_id: str) -> str:
    """The pair at its exchange; a share keeps the prefix, the data source that tells two apart."""
    venue = require_venue_descriptors().venue_for_prefix(instrument_id.partition(":")[0])
    return instrument_id if venue is None else venue_symbol(instrument_id)


def _what_the_account_holds(instrument_id: str) -> str:
    """What an account balance names for ``instrument_id``: the coin of a spot pair at its venue,
    the ticker of a share (its prefix is only a data source, no venue's), else the instrument."""
    descriptors = require_venue_descriptors()
    prefix = instrument_id.partition(":")[0]
    symbol = venue_symbol(instrument_id)
    if prefix in descriptors.spot_instrument_prefixes():
        return f"{prefix}:{symbol.split('-')[0]}"
    return symbol.upper() if descriptors.venue_for_prefix(prefix) is None else instrument_id


def renamed_instrument(held: Iterable[str], listed: Collection[str]) -> tuple[str, str] | None:
    """The first ``(held, listed)`` ids that name one share or coin although the held id itself is
    not listed; ``None`` when there is none. A listed id that is itself held is no new name."""
    before = set(held)
    named = {_what_the_account_holds(i): i for i in listed if i not in before}
    for instrument_id in sorted(before - set(listed)):
        if (listed_id := named.get(_what_the_account_holds(instrument_id))) is not None:
            return instrument_id, listed_id
    return None


def names_one_holding_twice(listed: Iterable[str]) -> bool:
    """Whether two ``listed`` ids name one share or coin at a venue that cannot tell them apart."""
    shared = require_venue_descriptors().shared_coin_prefixes()
    apart = [i for i in dict.fromkeys(listed) if i.partition(":")[0] not in shared]
    return len({_what_the_account_holds(i) for i in apart}) < len(apart)


def instruments_to_reconcile(engine: "TradingEngine", listed: Collection[str]) -> list[str]:
    """The ``listed`` instruments plus every one the restored book holds: an instrument can be
    removed from the strategy between two starts, and its position must still follow the venue.

    Raises:
        RenamedHoldingError: the book, or an order found again, has a listed share or coin under
            an id that is not listed. Such an order may have filled nothing, so it does not count
            where a start books no coins it finds (``shared_coin_prefixes``).
    """
    positions = engine._tracker.portfolio.positions
    held = [i for i, position in positions.items() if position.quantity != 0]
    shared = require_venue_descriptors().shared_coin_prefixes()
    ordered = [i for i in engine.recovered_working.instruments if i.partition(":")[0] not in shared]
    renamed = renamed_instrument([*held, *ordered], listed)
    if renamed is not None:
        raise RenamedHoldingError(*renamed)
    return list(dict.fromkeys([*listed, *held]))


def dust_of_listed(
    listed: Collection[str], dust: Callable[[str], Decimal]
) -> Callable[[str], Decimal]:
    """``dust`` for the ``listed`` instruments and 0, which always pages, for any other: a venue
    may no longer know a removed instrument, and the size only chooses the log level."""
    return lambda instrument_id: dust(instrument_id) if instrument_id in listed else Decimal("0")


def quantity_to_follow(
    engine: "TradingEngine", instrument_id: str, venue_quantity: Decimal, listed: Collection[str]
) -> Decimal:
    """What the book is moved to: the venue's quantity for a ``listed`` instrument. One the
    strategy dropped only shrinks, never past zero: anything more there is the customer's own."""
    if instrument_id in listed:
        return venue_quantity
    book = engine._tracker.get_position_quantity(instrument_id)
    return min(book, venue_quantity, key=abs) if book * venue_quantity > 0 else Decimal("0")


def positions_to_follow(
    engine: "TradingEngine", positions: Mapping[str, "VenuePosition"], listed: Collection[str]
) -> dict[str, "VenuePosition"]:
    """The venue's ``positions`` in what the engine trades or still holds, each at its
    ``quantity_to_follow``. The account may also hold positions this engine does not trade."""
    return {
        i: replace(
            positions[i], quantity=quantity_to_follow(engine, i, positions[i].quantity, listed)
        )
        for i in instruments_to_reconcile(engine, listed)
        if i in positions
    }


def _last_trade_settled(engine: "TradingEngine", instrument_id: str) -> bool:
    last = next((t for t in reversed(engine._trades) if t.instrument_id == instrument_id), None)
    return last is not None and last.fill_type == _SETTLEMENT_FILL_TYPE


def seed_or_reconcile_position(
    engine: "TradingEngine",
    seed: VenuePositionSeed,
    *,
    reconcile_trade_id_prefix: str,
    dust: Decimal,
) -> bool:
    """Seed or top up ``engine``'s tracker for one instrument from venue state.

    Both are recorded trades (``_book_startup_trade``); a top-up of ``dust`` or more is
    page-worthy, a position found by an empty book is not. Shares the engine already settled stay at
    the venue until the owner claims them and are never booked again. Returns ``True`` when the
    tracker was seeded or adjusted.
    """
    instrument_id, venue_quantity = seed.instrument_id, seed.venue_quantity
    entry_price, mark_price = seed.entry_price, seed.mark_price
    tracker = engine._tracker
    held = tracker.get_position_quantity(instrument_id)
    if held == venue_quantity or (held == 0 and _last_trade_settled(engine, instrument_id)):
        return False
    price = entry_price if held == 0 else mark_price
    _book_startup_trade(
        engine,
        StartupAdjustment(instrument_id, held, venue_quantity, price),
        reconcile_trade_id_prefix,
        dust,
    )
    tracker.mark_to_market({instrument_id: mark_price}, tracker.portfolio.timestamp)
    return True


def _book_startup_trade(
    engine: "TradingEngine", adjustment: StartupAdjustment, trade_id_prefix: str, dust: Decimal
) -> None:
    """Move the restored book to the venue through the engine's own trade recording, so the
    trade is in the trade log and a later restart replays to the same book. A difference of
    ``dust`` or more is page-worthy when the book believed a position the venue does not hold."""
    now = datetime.now(timezone.utc)
    engine._record_trade(
        Trade(
            trade_id=f"{trade_id_prefix}{adjustment.instrument_id}:{now.isoformat()}",
            instrument_id=adjustment.instrument_id,
            timestamp=now,
            quantity=adjustment.quantity,
            price=adjustment.price,
            reason=adjustment.reason.value,
            fill_type="market",
        )
    )
    page = (
        adjustment.reason is not StartupReconcileReason.VENUE_POSITION_FOUND
        and abs(adjustment.quantity) >= dust
    )
    logger.log(
        logging.CRITICAL if page else logging.WARNING,
        "startup_book_reconciled_to_venue",
        extra={
            "instrument_id": adjustment.instrument_id,
            "reason": adjustment.reason.value,
            "book_quantity": str(adjustment.book_quantity),
            "venue_quantity": str(adjustment.venue_quantity),
        },
    )


def reconcile_flat_instruments(
    engine: "TradingEngine",
    instrument_ids: Iterable[str],
    held_at_venue: Collection[str],
    *,
    dust: Callable[[str], Decimal],
) -> None:
    """Bring the restored book to flat for every asked instrument the venue holds nothing of.

    ``held_at_venue`` is the instruments a successful, complete venue read reported as held. A
    read that failed raises in the adapter before this runs, so an instrument missing from a
    read is a flat venue, never an unknown one. The position is closed at the last price in the
    trade log, not at what it really sold for: the venue reports no price for what it does not
    hold. An instrument with a recovered venue order, working or ended
    (``engine.recovered_working``), is left to that order's fills.
    ``dust(instrument_id)`` is the quantity from which the difference is page-worthy.
    """
    for instrument_id in instrument_ids:
        if instrument_id in held_at_venue or instrument_id in engine.recovered_working.instruments:
            continue
        position = engine._tracker.portfolio.get_position(instrument_id)
        if position is not None and position.quantity != 0:
            _book_startup_trade(
                engine,
                StartupAdjustment(
                    instrument_id, position.quantity, Decimal("0"), position.current_price
                ),
                FLAT_RECONCILE_TRADE_PREFIX,
                dust(instrument_id),
            )
        _evict_orphaned_protective_exit(engine, instrument_id)


def reconcile_delisted_coins(
    engine: "TradingEngine", coins_at_venue: Mapping[str, Decimal]
) -> None:
    """Bring each delisted spot pair of the book down to the coins the account still has, never
    up, at the last price in the trade log: the venue has none any more. The owner is told through
    ``engine.delisted_coins_sold``; the next start finds the book in step and says nothing. A pair
    with a recovered venue order is left to that order's fills."""
    sold: list[str] = []
    for instrument_id, coins in sorted(coins_at_venue.items()):
        position = engine._tracker.portfolio.get_position(instrument_id)
        if (
            position is None
            or coins >= position.quantity
            or instrument_id in engine.recovered_working.instruments
        ):
            continue
        adjustment = StartupAdjustment(
            instrument_id, position.quantity, coins, position.current_price
        )
        _book_startup_trade(engine, adjustment, DELISTED_RECONCILE_TRADE_PREFIX, Decimal("0"))
        sold.append(
            f"{instrument_id} is no longer listed, and your account holds {coins:f} of the "
            f"{adjustment.book_quantity:f} coins in this bot's book. The bot booked the missing "
            f"{-adjustment.quantity:f} as sold at {adjustment.price:f}, the last price it knows."
        )
    engine.delisted_coins_sold = tuple(sold)


def reconcile_perp_positions(
    engine: "TradingEngine",
    positions: Mapping[str, "VenuePosition"],
    *,
    dust: Callable[[str], Decimal],
) -> None:
    """Seed/adjust ``engine``'s tracker from every venue position that carries
    a cost basis (``entry_price is not None``); a spot/cash balance
    (``entry_price is None``) is skipped here — it has no position to
    reconcile against. Shared by the crypto venues: they report
    positions through ``ExchangeAdapter.get_positions()`` in the same
    ``VenuePosition`` shape.
    """
    if not positions:
        logger.info("Position reconciliation: no existing positions")
        return
    seeded = 0
    unseeded_spot: list[str] = []
    for instrument_id, position in positions.items():
        if position.entry_price is None:
            # Spot/cash balance -- this reconciler only seeds positions with a
            # venue-reported cost basis; there is nothing to reconcile a
            # currency balance against.
            unseeded_spot.append(instrument_id)
            continue
        if position.mark_price is None:
            # Unreachable given VenuePosition.__post_init__'s invariant
            # (entry_price set implies mark_price set) -- raised, not
            # asserted, so this still fails loudly under `python -O`.
            raise ValueError(
                f"venue position {instrument_id!r} has an entry_price but "
                "no mark_price — VenuePosition should make this "
                "unrepresentable; this is a broken invariant, not a "
                "recoverable case"
            )
        seed_or_reconcile_position(
            engine,
            VenuePositionSeed(
                instrument_id=instrument_id,
                venue_quantity=position.quantity,
                entry_price=position.entry_price,
                mark_price=position.mark_price,
            ),
            reconcile_trade_id_prefix="startup-perp-reconcile:",
            dust=dust(instrument_id),
        )
        seeded += 1
    if unseeded_spot and seeded == 0:
        # Not escalated to a warning: an account holding only spot/cash
        # balances with no open perpetuals is the routine flat state, not a
        # defect.
        logger.info(
            "Position reconciliation: no cost-basis positions to seed "
            "(venue reported only spot/cash balances)",
            extra={"positions_seeded": 0, "unseeded_spot_instruments": unseeded_spot},
        )
    else:
        logger.info("Position reconciliation complete", extra={"positions_seeded": seeded})


class CustomerOrderAtFirstStartError(RuntimeError):
    """An engine that never ran, or any on a venue where nothing shows whose an order is, found
    orders on its instruments it cannot prove are its own. The message is for the owner: what to do
    comes first, because a list shows only its start."""

    def __init__(self, venue: str, orders: Sequence[RestingOrder]) -> None:
        listed = "; ".join(map(describe_resting_order, orders[:_MAX_ORDERS_IN_REFUSAL]))
        more = len(orders) - _MAX_ORDERS_IN_REFUSAL
        super().__init__(
            f"Cancel these open {venue} orders or let them finish, then start again. They may come "
            f"from an earlier run or another bot of yours: {listed}"
            f"{f'; and {more} more' if more > 0 else ''}"
        )


class UnbookedHoldingError(RuntimeError):
    """The account holds coins the engine trades and its book does not know, and the venue reports
    no entry price to book them at: the engine would buy them again. The message is for the owner:
    what to do comes first, because a list shows only its start."""

    def __init__(self, venue: str, holdings: Mapping[str, Decimal]) -> None:
        held = ", ".join(f"{i}: {quantity}" for i, quantity in sorted(holdings.items()))
        super().__init__(
            f"Go back to this bot's earlier pair, or move or sell these {venue} coins ({held}), "
            f"but do not sell them if another bot holds them. A new bot does not take over coins "
            f"on {venue}. Sell or move all coins of this bot first, then start a new one. The "
            "coins are not in this bot's record for this pair: they may come from an order sent "
            "before it stopped, its earlier pair, another bot or you."
        )


def describe_resting_order(order: RestingOrder) -> str:
    """The order in the venue's own numbers; a venue lists no size for an order given in money."""
    contracts = require_venue_descriptors().contract_unit_prefixes()
    unit = " contracts" if order.instrument_id.partition(":")[0] in contracts else ""
    size = f"{order.size}{unit} " if order.size else ""
    price = f"at {order.price}" if order.price else "with no limit price"
    what = f"{order.side.lower()} {size}{order.instrument_id} {price}"
    return f"{what} (order {order.exchange_order_id})"


def cancel_own_resting_orders(
    engine: "TradingEngine",
    get_pending_orders: Callable[[Iterable[str]], Sequence[RestingOrder]],
    cancel_venue_order: Callable[[str, str], bool],
    instrument_ids: list[str],
    venue: str,
) -> None:
    """Cancel the engine's own leftover orders at startup, and leave every other order alone.

    ``get_pending_orders`` also lists the engine's own orders outside ``instrument_ids``: one left
    in an instrument the strategy dropped would fill outside the book, so there even one the engine
    adopted is cancelled.

    An order is the engine's own when its client order id carries the engine's tag. One without
    proof counts as the customer's: it stays, on ``engine.customer_orders``.

    Raises:
        CustomerOrderAtFirstStartError: such an order rests and nothing shows that the engine ran
            before: no saved state and no order of its own. Nothing was cancelled.
        RuntimeError: a cancel of an own order was not confirmed.
    """
    adopted = engine.adopted_order_ids

    def unadopted() -> list[RestingOrder]:
        return [
            o
            for o in get_pending_orders(instrument_ids)
            if o.client_order_id not in adopted or o.instrument_id not in instrument_ids
        ]

    resting = unadopted()
    customers = tuple(o for o in resting if not is_own_client_order_id(o.client_order_id))
    own = [o for o in resting if o not in customers]
    if own:
        engine.had_prior_record = True
    if customers and not own and engine.known_customer_orders is None:
        raise CustomerOrderAtFirstStartError(venue, customers)
    engine.customer_orders = customers

    def own_resting() -> list[RestingOrder]:
        return [o for o in unadopted() if is_own_client_order_id(o.client_order_id)]

    _cancel_and_confirm(own, own_resting, cancel_venue_order, venue)
    if customers:
        logger.info(
            "live_startup_customer_orders_left",
            extra={"venue": venue, "orders": list(map(describe_resting_order, customers))},
        )


def _cancel_and_confirm(
    stale_orders: Sequence[RestingOrder],
    list_stale: Callable[[], Sequence[RestingOrder]],
    cancel_venue_order: Callable[[str, str], bool],
    venue: str,
) -> None:
    for order in stale_orders:
        if not cancel_venue_order(order.instrument_id, order.exchange_order_id):
            raise RuntimeError(
                f"live startup could not confirm cancellation of stale resting {venue} "
                f"order {order.exchange_order_id} on {order.instrument_id}; it may "
                "still be live at the venue — refusing to start"
            )
        logger.warning(
            "live_startup_stale_order_cancelled",
            extra={
                "instrument_id": order.instrument_id,
                "exchange_order_id": order.exchange_order_id,
                "client_order_id": order.client_order_id,
                "side": order.side,
                "size": order.size,
                "price": order.price,
            },
        )
    if not stale_orders:
        return
    # An accepted cancel only means the
    # venue took the request; the order is gone only once the venue stops
    # listing it.
    # ponytail: one re-list, no polling — a cancel still in flight aborts
    # startup (safe, loud; a restart comes up clean). Poll order state if that
    # proves noisy.
    still_resting = list_stale()
    if still_resting:
        raise RuntimeError(
            f"live startup cancelled stale resting {venue} orders but the venue still "
            f"lists {[o.exchange_order_id for o in still_resting]}; they may "
            "still be live — refusing to start"
        )

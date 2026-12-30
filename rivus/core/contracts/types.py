"""Small value types and enums of ``rivus.core.contracts``."""

from __future__ import annotations

import types
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum, StrEnum
from typing import Final, List, Mapping

import numpy as np

from rivus.core.contracts.venue.constant import VenueId


@dataclass(frozen=True)
class Alpha:
    """Frozen cross-sectional slice: (timestamp, instrument_id -> scores_dict)."""

    timestamp: datetime
    scores: Mapping[str, Mapping[str, float]]

    def __post_init__(self) -> None:
        frozen = types.MappingProxyType(
            {k: types.MappingProxyType(dict(v)) for k, v in self.scores.items()}
        )
        object.__setattr__(self, "scores", frozen)

    def instruments(self) -> List[str]:
        """Return list of instrument IDs present in this frame."""
        return list(self.scores.keys())

    def alpha_names(self) -> List[str]:
        """Return union of all score names across all instruments."""
        names: set[str] = set()
        for inst_scores in self.scores.values():
            names.update(inst_scores.keys())
        return sorted(names)

    def get(self, instrument_id: str) -> Mapping[str, float]:
        """Return scores dict for a specific instrument, or empty dict if missing."""
        return self.scores.get(instrument_id, {})

    def to_array(self, instruments: List[str], alpha_names: List[str]) -> np.ndarray:
        """Convert to numpy array with shape (n_instruments, n_scores).

        Args:
            instruments: Ordered list of instrument IDs (rows).
            alpha_names: Ordered list of score names (columns).
        """
        arr = np.full((len(instruments), len(alpha_names)), np.nan, dtype=np.float64)
        for i, inst in enumerate(instruments):
            inst_scores = self.scores.get(inst, {})
            for j, name in enumerate(alpha_names):
                if name in inst_scores:
                    arr[i, j] = inst_scores[name]
        return arr


ScoreFrame = Alpha


class CeilingEnforcement(StrEnum):
    """How the per-order account-equity ceiling check reaches a venue's orders.

    ``IN_PROCESS``: the engine signs its own orders and the check runs in the same process as
    user alpha code. It stops mistakes (a wrong equity estimate, a runaway sizing rule); it is
    not a guarantee against hostile code, which could rebind or skip it.
    ``USER_CONFIRMED``: every order is approved by the account owner before it is sent (confirm
    mode). The account-equity check is not part of that path; direct live trading on the same
    venue keeps only its own trading-authorization caps.
    """

    IN_PROCESS = "in_process"
    USER_CONFIRMED = "user_confirmed"


class DataSyncState(Enum):
    """State machine for WebSocket reconnect and data synchronization.

    NORMAL -> PAUSED (socket error) -> SYNCING (REST bars fetched) -> CLEAN (all frequencies seal)
    -> NORMAL (next seal).
    """

    NORMAL = "normal"  # Streaming bars, signals enabled
    PAUSED = "paused"  # Disconnect detected, fetching bars
    SYNCING = "syncing"  # Bars fetched, waiting for next bar seal
    CLEAN = "clean"  # All bars synchronized, ready to resume


@dataclass(frozen=True)
class DatetimeSpan:
    """``start`` and ``end`` of a window or a gap, named so the two cannot be swapped."""

    start: datetime
    end: datetime


@dataclass(frozen=True)
class EligibleVenue:
    venue_id: VenueId
    account_id: str


class OrderDeclineReason(StrEnum):
    ZERO_QUANTITY = "zero_quantity"
    QUANTITY_ROUNDS_TO_ZERO = "quantity_rounds_to_zero"
    BELOW_VENUE_MINIMUM = "below_venue_minimum"
    PRICE_UNAVAILABLE = "price_unavailable"
    PRICE_OUT_OF_DOMAIN = "price_out_of_domain"
    # Simulated: other fills took all that the bar traded.
    BAR_VOLUME_TAKEN = "bar_volume_taken"
    ORDER_BOOK_READ_REJECTED = "order_book_read_rejected"
    VENUE_REJECTED = "venue_rejected"
    LOCAL_VALIDATION_FAILED = "local_validation_failed"
    EXCEEDS_HELD_TOKEN = "exceeds_held_token"
    # The adapter has not read this instrument's venue holding, so it cannot
    # know which token a close must sell. Never "assume flat".
    HOLDINGS_UNRECONCILED = "holdings_unreconciled"
    # A pre-send venue read (order book / minimum size) failed or timed out:
    # nothing was sent, the next bar may retry.
    ORDER_BOOK_UNAVAILABLE = "order_book_unavailable"
    # An earlier submission under this engine order id is ambiguous (may be
    # live) and the venue could not resolve it, so nothing is re-sent: the
    # adapter is HALTED and holds the order until it is resolved.
    ORDER_STATE_UNRESOLVED = "order_state_unresolved"
    # The venue client failed to build or sign the order locally (Polymarket
    # ``create_order``: signing, tick/price validation, or one of its pre-send
    # metadata reads). Nothing was posted; the next bar retries.
    ORDER_BUILD_FAILED = "order_build_failed"
    # The venue's order-format version could not be read (Polymarket CLOB
    # ``/version`` failed, stalled or answered without one) and is never guessed:
    # nothing was signed or sent; the next bar reads it again.
    VERSION_UNAVAILABLE = "version_unavailable"
    # The order POST failed before a connection existed (connect timeout, DNS,
    # connection refused): nothing was sent; the next bar retries.
    VENUE_UNREACHABLE = "venue_unreachable"
    # The venue holding the order was routed and sized from changed before it
    # was posted (a fill on another thread): nothing was sent; the
    # next bar re-routes from the new holding.
    HOLDING_CHANGED_BEFORE_SEND = "holding_changed_before_send"
    # The user paused trading for the brokerage account this engine routes to
    # (trading authorization ``paused``). Re-read before every NEW order;
    # nothing was sent, and orders resume the moment the user re-enables.
    TRADING_PAUSED = "trading_paused"
    # The instrument (or order kind) cannot be expressed as an order on this venue
    # (e.g. a perpetual routed to a spot-only brokerage). Nothing is downgraded.
    ORDER_KIND_UNSUPPORTED = "order_kind_unsupported"
    # A reduce-only order against a broker position that cannot absorb it (flat,
    # same direction, or larger than the position). Never clipped silently.
    REDUCE_ONLY_VIOLATION = "reduce_only_violation"
    # The owner has no trading authorization for this venue (never granted, or
    # revoked). Distinct from TRADING_PAUSED: nothing was sent and nothing will
    # be until the owner authorizes. Recorded as an authorization refusal, NOT
    # as a venue rejection.
    TRADING_NOT_AUTHORIZED = "trading_not_authorized"
    # The authorization record could not be read (storage outage or a malformed
    # row). Nothing was sent: fail closed for new risk, but DECLINED rather than
    # raised so the engine keeps running and retries next bar with its
    # protective exits intact.
    TRADING_AUTHORIZATION_UNAVAILABLE = "trading_authorization_unavailable"
    # The order was inside every venue limit but over the owner's per-order or
    # per-position dollar cap. Declined whole: never clipped to fit, because a
    # clipped order would silently trade a different size than the engine sized.
    ORDER_CAP_EXCEEDED = "order_cap_exceeded"
    POSITION_CAP_EXCEEDED = "position_cap_exceeded"
    # Confirm mode: the proposal store could not be read or written from the engine
    # thread. Nothing was sent; the next bar retries.
    CONFIRM_STORE_UNAVAILABLE = "confirm_store_unavailable"
    # Confirm mode: the user's proposal for this order ended without a send (rejected,
    # superseded by a restart or a changed request, failed or already filled). Nothing is sent for
    # it, ever.
    CONFIRM_PROPOSAL_CLOSED = "confirm_proposal_closed"
    # Paper under ``venue_schedule`` fees: the market has no captured Gamma fee schedule,
    # so a fill could only be booked at a guessed rate or zero. Nothing is simulated
    # until a schedule is captured (there is no fallback rate).
    FEE_SCHEDULE_UNAVAILABLE = "fee_schedule_unavailable"
    # Confirm mode on a whole-share venue (Robinhood): the engine sized a fractional quantity. It
    # is refused, never rounded, so no proposal for a size the venue cannot take is created.
    CONFIRM_FRACTIONAL_QUANTITY_UNSUPPORTED = "confirm_fractional_quantity_unsupported"
    # Confirm mode on Robinhood: the engine process holds no order path to the venue, so an
    # order that reaches it is declined; the parent-side submitter is the only sender.
    CONFIRM_ENGINE_CANNOT_SEND = "confirm_engine_cannot_send"
    # A triggered stop that ended without filling whole and without a reason from the venue path.
    STOP_NOT_FILLED = "stop_not_filled"
    # The account holds the units of an exit, but an open order that is not proven ours keeps them.
    # It is never cancelled: only its owner can.
    UNITS_ON_HOLD = "units_on_hold"
    # The venue refuses an exit while the customer's own order on the other side is open.
    OPPOSITE_ORDER_OPEN = "opposite_order_open"
    # Live, engine-signed venue: the account's own equity or exposure could not be read just
    # before the send, so the order's leverage cannot be checked. Nothing was sent; the next
    # bar retries. Never replaced by the engine's own equity estimate.
    ACCOUNT_EQUITY_UNAVAILABLE = "account_equity_unavailable"
    # Live: the engine's lease expiry, published by the supervisor that renews it, is expired or
    # unreadable at the send. New risk is refused (a reduce-only order is never); nothing was
    # sent and the next bar retries.
    ENGINE_LEASE_UNPROVEN = "engine_lease_unproven"
    # Live: the current loss-limit state could not be durably saved to the parent before sending,
    # or the loss-guard state blocks new risk. Nothing was sent; the entry is released and never
    # retried stale. Reduce-only exits are never blocked here.
    LOSS_GUARD_STATE_UNSAVED = "loss_guard_state_unsaved"
    # Live, engine-signed venue: the order would take the account's gross exposure above the
    # strategy's ``max_gross_leverage`` times the account's own fresh equity. Declined whole,
    # never clipped: nothing was sent.
    ACCOUNT_GROSS_LEVERAGE_EXCEEDED = "account_gross_leverage_exceeded"
    # A post-only limit order would cross the book on arrival (buy >= bar.open or sell <= bar.open)
    # and was declined rather than taking liquidity.
    POST_ONLY_WOULD_CROSS = "post_only_would_cross"
    # An execution-policy limit chase exhausted (limit_timeout_bars == 0 or > limit_chase_max_bars);
    # the resting limit was cancelled with no market fallback and the order leaves the book expired.
    EXECUTION_POLICY_CHASE_EXHAUSTED = "execution_policy_chase_exhausted"


# The venue answered and refused, and only the owner can change the answer: a clean
# 4xx on the post itself, or a pre-send check the venue fails until the owner acts
# (refused credentials, an account in the wrong position mode). Only this reason is
# recorded as a venue refusal for the owner's page; a failed or timed-out pre-send
# read is ``ORDER_BOOK_UNAVAILABLE`` and never pages.
VENUE_REFUSAL_REASONS: Final[frozenset[OrderDeclineReason]] = frozenset(
    {OrderDeclineReason.VENUE_REJECTED}
)
# Produced only above the exchange adapter (``LiveAdapter``, ``execution_policy``);
# an exchange adapter returning one is a programming error and is raised.
ENGINE_LAYER_ONLY: Final[frozenset[OrderDeclineReason]] = frozenset(
    {
        OrderDeclineReason.ORDER_STATE_UNRESOLVED,
        OrderDeclineReason.EXECUTION_POLICY_CHASE_EXHAUSTED,
    }
)


@dataclass(frozen=True)
class PositionBasis:
    """
    Settled position plus in-flight commitment for a single instrument.

    ``in_flight_quantity`` counts ONLY unconditional commitments -- MARKET
    orders (see ``PendingOrderQueue.position_basis``). LIMIT and STOP orders
    are both price-contingent (a LIMIT may never touch its price; a STOP is
    reduce-only and may never trigger) and neither counts as in-flight
    position: netting a contingent order into a target sizes a real order
    for a world where the counter-order fills, which may never happen.
    """

    instrument_id: str
    settled_quantity: Decimal
    in_flight_quantity: Decimal
    committed_quantity: Decimal
    equity: Decimal
    as_of: datetime

    def __post_init__(self) -> None:
        if self.committed_quantity != self.settled_quantity + self.in_flight_quantity:
            raise ValueError(
                f"PositionBasis committed_quantity ({self.committed_quantity}) must equal "
                f"settled_quantity + in_flight_quantity "
                f"({self.settled_quantity} + {self.in_flight_quantity} = "
                f"{self.settled_quantity + self.in_flight_quantity})"
            )


class ProposalTimeInForce(StrEnum):
    DAY = "DAY"
    GTC = "GTC"


class TimestampSemantic(str, Enum):
    """How to interpret a timestamp on a v3 contract.

    ``BUCKET_CLOSE``
        The END of the aggregation bucket, window EXCLUSIVE: a bar stamped ``T`` covers
        ``[T - interval, T)``. Simulated fills inherit it, so a simulated ``Trade.timestamp`` is on
        the bar grid, never a wall-clock execution moment.

    ``INCLUSIVE_BUCKET_CLOSE``
        Also a discrete bucket-END instant, computed with the same formula by a
        prediction venue's CLOB baseline bar source, but that venue's
        window-clipping path treats ``window_end`` as INCLUSIVE. A bar stamped
        exactly at ``window_end`` is retained here where the crypto/equity path
        would drop it. Numerically indistinguishable from ``BUCKET_CLOSE`` —
        which is precisely why it needs a distinct label: the difference only
        shows up at window boundaries, one bar at a time.

    ``EXCHANGE_TIME``
        A continuous, microsecond-resolution instant reported by the venue for
        an actual fill. Not aligned to any bar grid and not derived from one.
        Produced by ``LiveAdapter._fill_result``, which stamps the trade with
        the last aggregated ``Fill.timestamp`` from the exchange rather
        than with the engine's bar timestamp.

    The two bucket-close members are discrete and grid-aligned; the exchange
    member is continuous. Comparing a discrete timestamp to a continuous one
    for ordering or staleness is only meaningful once the interval semantics
    are known, so record the semantic rather than inferring it.
    """

    BUCKET_CLOSE = "bucket_close"
    INCLUSIVE_BUCKET_CLOSE = "polymarket_bucket_close"
    EXCHANGE_TIME = "exchange_time"

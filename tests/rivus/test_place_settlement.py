"""``settle_place``: a decline needs proof the order is not at the venue; anything unclear holds."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.trading.exchange import Order
from rivus.core.trading.live.constant import (
    PLACE_SETTLE_DEADLINE_SECONDS,
    PLACE_SETTLE_READS,
    UNCLEAR_CLIENT_STATUSES,
)
from rivus.core.trading.live.execution_engine import (
    ExecutionError,
    OrderStateUnknownError,
    OrderSubmission,
)
from rivus.core.trading.live.place_settlement import (
    ListedPlacement,
    PlaceAnswer,
    definite_refusal_status,
    settle_place,
)

SENT_AT = datetime(2026, 12, 7, tzinfo=timezone.utc)
ORDER = Order(
    order_id="client-1",
    instrument_id="coinbase_spot:BTC-USD",
    order_type=SignalOrderType.LIMIT,
    side="buy",
    quantity=Decimal("1"),
    limit_price=Decimal("100"),
)


class ReadFailedError(Exception):
    pass


Read = Sequence[ListedPlacement] | Exception


class Clock:
    def __init__(self, read_seconds: float) -> None:
        self.now = 0.0
        self.read_seconds = read_seconds
        self.pauses: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.pauses.append(seconds)
        self.now += seconds


class ScriptedListing:
    def __init__(self, reads: list[Read], clock: Clock) -> None:
        self.reads = reads
        self.clock = clock
        self.deadlines: list[float] = []

    def find_placed(
        self, order: Order, *, sent_at: datetime, deadline: float
    ) -> Sequence[ListedPlacement]:
        self.deadlines.append(deadline)
        self.clock.now += self.clock.read_seconds
        read = self.reads[len(self.deadlines) - 1]
        if isinstance(read, Exception):
            raise read
        return read


def _settle(
    answer: PlaceAnswer, reads: list[Read], read_seconds: float = 0.2
) -> tuple[OrderSubmission | OrderStateUnknownError | ReadFailedError, ScriptedListing]:
    clock = Clock(read_seconds)
    listing = ScriptedListing(reads, clock)
    try:
        outcome: OrderSubmission | OrderStateUnknownError | ReadFailedError = settle_place(
            ORDER, answer, listing, sent_at=SENT_AT, clock=clock
        )
    except (OrderStateUnknownError, ReadFailedError) as exc:
        outcome = exc
    return outcome, listing


def _declined(outcome: OrderSubmission | OrderStateUnknownError | ReadFailedError) -> bool:
    return (
        isinstance(outcome, OrderSubmission)
        and outcome.decline_reason is OrderDeclineReason.VENUE_REJECTED
    )


FAILED = ListedPlacement("venue-9", venue_failed=True)
LIVE = ListedPlacement("venue-9", venue_failed=False)

_read = st.one_of(
    st.just(ReadFailedError("listing read failed")),
    st.just(ExecutionError("credential refused")),
    st.just(OrderStateUnknownError("listed row does not match the request")),
    st.lists(st.sampled_from([FAILED, LIVE]), max_size=3),
)
_refusal = st.one_of(st.none(), st.just("E1: insufficient funds"))
_answer_with_refusal_allowed = st.builds(
    PlaceAnswer,
    venue_order_id=st.none(),
    http_status=st.one_of(st.none(), st.integers(min_value=200, max_value=299)),
    refusal=_refusal,
    cause=st.just("answer body"),
)
_answer_with_an_error_status = st.builds(
    PlaceAnswer,
    venue_order_id=st.none(),
    http_status=st.one_of(
        st.sampled_from(sorted(UNCLEAR_CLIENT_STATUSES)),
        st.integers(min_value=500, max_value=599),
    ),
    refusal=st.none(),
    cause=st.just("HTTP"),
)


@given(
    st.one_of(_answer_with_refusal_allowed, _answer_with_an_error_status),
    st.lists(_read, min_size=PLACE_SETTLE_READS, max_size=PLACE_SETTLE_READS),
)
def test_an_unclear_answer_declines_only_on_proof_the_order_is_not_at_the_venue(
    answer: PlaceAnswer, reads: list[Read]
) -> None:
    outcome, listing = _settle(answer, reads)
    made = reads[: len(listing.deadlines)]
    if _declined(outcome):
        listed_failed = made[-1] == [FAILED]
        refused_and_absent = (
            answer.refusal is not None
            and len(made) == PLACE_SETTLE_READS
            and all(read == [] for read in made)
        )
        assert listed_failed or refused_and_absent
        if answer.http_status is not None and not 200 <= answer.http_status < 300:
            assert listed_failed
    failed = [read for read in made if isinstance(read, Exception)]
    if failed:
        # Only a run-ending ExecutionError is rewrapped; the engine holds any other raise.
        plain = isinstance(failed[0], ReadFailedError)
        assert type(outcome) is (ReadFailedError if plain else OrderStateUnknownError)
    if isinstance(outcome, OrderSubmission) and outcome.success:
        assert outcome.exchange_order_id == "venue-9"
        assert made[-1] == [LIVE]


def test_a_listed_order_the_venue_records_as_failed_is_declined() -> None:
    answer = PlaceAnswer(venue_order_id=None, http_status=None, refusal=None, cause="reset")
    outcome, listing = _settle(answer, [[FAILED]])
    assert _declined(outcome)
    assert len(listing.deadlines) == 1


@given(st.sampled_from(sorted(UNCLEAR_CLIENT_STATUSES)))
def test_an_unclear_4xx_is_settled_by_the_listing_not_declined(status: int) -> None:
    answer = PlaceAnswer(venue_order_id=None, http_status=status, refusal=None, cause="HTTP")
    outcome, listing = _settle(answer, [[], []])
    assert isinstance(outcome, OrderStateUnknownError)
    assert len(listing.deadlines) == PLACE_SETTLE_READS


@given(st.integers(min_value=400, max_value=499).filter(definite_refusal_status))
def test_a_definite_4xx_declines_without_a_listing_read(status: int) -> None:
    answer = PlaceAnswer(venue_order_id=None, http_status=status, refusal=None, cause="HTTP")
    outcome, listing = _settle(answer, [])
    assert _declined(outcome)
    assert listing.deadlines == []


def test_a_named_order_is_accepted_without_a_listing_read() -> None:
    answer = PlaceAnswer(venue_order_id="venue-1", http_status=None, refusal=None, cause="200")
    outcome, listing = _settle(answer, [])
    assert isinstance(outcome, OrderSubmission)
    assert (outcome.success, outcome.exchange_order_id) == (True, "venue-1")
    assert listing.deadlines == []


@pytest.mark.parametrize(
    ("venue_order_id", "http_status", "refusal"),
    [
        ("venue-1", 400, "E1: no"),
        ("venue-1", None, "E1: no"),
        (" ", 200, None),
        (None, 503, "E1: no"),
        (None, 429, "E1: no"),
        (None, 400, "E1: no"),
    ],
)
def test_a_contradictory_or_blank_answer_cannot_be_built(
    venue_order_id: str | None, http_status: int | None, refusal: str | None
) -> None:
    with pytest.raises(ValueError):
        PlaceAnswer(
            venue_order_id=venue_order_id, http_status=http_status, refusal=refusal, cause="x"
        )


@pytest.mark.parametrize("venue_order_id", ["", "  "])
def test_a_blank_listed_id_is_not_an_id(venue_order_id: str) -> None:
    with pytest.raises(ValueError):
        ListedPlacement(venue_order_id, venue_failed=False)


def test_a_settle_reads_the_listing_at_least_once() -> None:
    assert PLACE_SETTLE_READS >= 1


def test_reads_and_pauses_end_by_one_deadline_and_a_late_settle_holds() -> None:
    answer = PlaceAnswer(venue_order_id=None, http_status=None, refusal="E1: no", cause="reset")
    outcome, listing = _settle(answer, [[], []], read_seconds=PLACE_SETTLE_DEADLINE_SECONDS)
    assert isinstance(outcome, OrderStateUnknownError)
    assert listing.deadlines == [PLACE_SETTLE_DEADLINE_SECONDS]
    assert listing.clock.pauses == [0.0]

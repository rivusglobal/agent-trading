"""Unit tests for OrderRejectionLog truncation, clearing, and concurrency."""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from rivus.core.trading.engine.constant import OVERSIZED_INTENT_REASON
from rivus.core.trading.live.order_rejection_log import (
    MAX_REJECTION_REASON_CHARS,
    OrderRejectionLog,
)

STAMP = datetime(2026, 12, 30, 5, 45, tzinfo=timezone.utc)


def test_preserves_203_char_polymarket_refusal_without_truncation() -> None:
    log = OrderRejectionLog()
    instrument_id = "polymarket:BTC-15m-20261230T054500"
    expected = f"{instrument_id}: {OVERSIZED_INTENT_REASON}"
    assert len(expected) == 203

    log.record(instrument_id=instrument_id, reason=OVERSIZED_INTENT_REASON, at=STAMP)

    assert log.summary == expected
    assert not log.summary.endswith("\u2026")


def test_truncates_over_cap_message_on_word_boundary_with_ellipsis() -> None:
    log = OrderRejectionLog()
    instrument_id = "polymarket:BTC-DIR-15min-20261230T0545Z"
    words = [f"explanation{i}" for i in range(40)]
    reason = " ".join(words)
    flattened = f"{instrument_id}: {reason}"
    assert len(flattened) > MAX_REJECTION_REASON_CHARS
    assert flattened[MAX_REJECTION_REASON_CHARS - 1] != " "

    log.record(instrument_id=instrument_id, reason=reason, at=STAMP)

    assert log.summary is not None
    assert len(log.summary) <= MAX_REJECTION_REASON_CHARS
    assert log.summary.endswith("\u2026")
    kept = log.summary[:-1]
    assert flattened.startswith(kept)
    assert flattened[len(kept)] == " "
    next_word = flattened[len(kept) + 1 :].split(" ", 1)[0]
    assert len(kept) + 1 + len(next_word) + 1 > MAX_REJECTION_REASON_CHARS


def test_preserves_exact_cap_message_without_ellipsis() -> None:
    log = OrderRejectionLog()
    instrument_id = "us_equity:AAPL"
    prefix = f"{instrument_id}: "
    reason = "x" * (MAX_REJECTION_REASON_CHARS - len(prefix))
    expected = f"{prefix}{reason}"
    assert len(expected) == MAX_REJECTION_REASON_CHARS

    log.record(instrument_id=instrument_id, reason=reason, at=STAMP)

    assert log.summary == expected


def test_truncates_unbroken_single_token_over_cap() -> None:
    log = OrderRejectionLog()
    token = "polymarket:" + ("a" * (MAX_REJECTION_REASON_CHARS + 20))
    flattened = f"{token}: refused"

    log.record(instrument_id=token, reason="refused", at=STAMP)

    assert log.summary == f"{flattened[: MAX_REJECTION_REASON_CHARS - 1]}\u2026"
    assert len(log.summary) == MAX_REJECTION_REASON_CHARS


def test_clear_single_instrument_resets_summary_and_latest_at_keeps_count() -> None:
    log = OrderRejectionLog()
    log.record(instrument_id="polymarket:M1", reason="insufficient balance", at=STAMP)

    assert log.clear("polymarket:M1") is True
    assert log.summary is None
    assert log.latest_at is None
    assert log.count == 1


def test_clear_missing_or_already_cleared_instrument_is_noop() -> None:
    log = OrderRejectionLog()
    assert log.clear("polymarket:UNKNOWN") is False

    log.record(instrument_id="polymarket:M1", reason="insufficient balance", at=STAMP)
    assert log.clear("polymarket:UNKNOWN") is False
    assert log.summary == "polymarket:M1: insufficient balance"
    assert log.latest_at == STAMP
    assert log.count == 1

    assert log.clear("polymarket:M1") is True
    assert log.clear("polymarket:M1") is False
    assert log.summary is None
    assert log.latest_at is None
    assert log.count == 1


def test_clear_latest_restores_previous_and_clear_non_latest_keeps_latest() -> None:
    log = OrderRejectionLog()
    t1 = STAMP
    t2 = STAMP + timedelta(seconds=10)
    log.record(instrument_id="polymarket:M1", reason="first failure", at=t1)
    log.record(instrument_id="polymarket:M2", reason="second failure", at=t2)

    assert log.clear("polymarket:M2") is True
    assert log.summary == "polymarket:M1: first failure"
    assert log.latest_at == t1
    assert log.count == 2

    t3 = STAMP + timedelta(seconds=20)
    log.record(instrument_id="polymarket:M3", reason="third failure", at=t3)
    assert log.clear("polymarket:M1") is True
    assert log.summary == "polymarket:M3: third failure"
    assert log.latest_at == t3
    assert log.count == 3

    assert log.clear("polymarket:M3") is True
    assert log.summary is None
    assert log.latest_at is None
    assert log.count == 3


def test_clear_after_re_record_moves_entry_and_restores_other_instrument() -> None:
    log = OrderRejectionLog()
    t1 = STAMP
    t2 = STAMP + timedelta(seconds=10)
    t3 = STAMP + timedelta(seconds=20)
    log.record(instrument_id="polymarket:M1", reason="stale", at=t1)
    log.record(instrument_id="polymarket:M2", reason="active", at=t2)
    log.record(instrument_id="polymarket:M1", reason="refreshed", at=t3)

    assert log.summary == "polymarket:M1: refreshed"
    assert log.latest_at == t3

    assert log.clear("polymarket:M1") is True
    assert log.summary == "polymarket:M2: active"
    assert log.latest_at == t2
    assert log.count == 3


def test_record_after_clear_works_cleanly() -> None:
    log = OrderRejectionLog()
    t1 = STAMP
    t2 = STAMP + timedelta(minutes=1)
    log.record(instrument_id="polymarket:M1", reason="first", at=t1)
    assert log.clear("polymarket:M1") is True

    log.record(instrument_id="polymarket:M1", reason="second", at=t2)
    assert log.summary == "polymarket:M1: second"
    assert log.latest_at == t2
    assert log.count == 2


def test_clear_matches_exact_instrument_id_including_truncated_keys() -> None:
    log = OrderRejectionLog()
    prefix = "polymarket:BTC"
    longer = "polymarket:BTC-USD"
    oversized = "polymarket:" + ("x" * (MAX_REJECTION_REASON_CHARS + 10))
    log.record(instrument_id=prefix, reason="r1", at=STAMP)
    log.record(instrument_id=longer, reason="r2", at=STAMP + timedelta(seconds=1))
    log.record(instrument_id=oversized, reason="r3", at=STAMP + timedelta(seconds=2))

    assert log.clear(prefix) is True
    assert log.clear(oversized) is True
    assert log.summary == f"{longer}: r2"
    assert log.latest_at == STAMP + timedelta(seconds=1)


def test_concurrent_record_read_and_clear_are_thread_safe() -> None:
    log = OrderRejectionLog()
    instruments = [f"polymarket:M{i}" for i in range(4)]
    iterations = 200
    errors: list[BaseException] = []
    errors_lock = threading.Lock()
    barrier = threading.Barrier(6)
    previous_hook = threading.excepthook

    def _capture_error(args: threading.ExceptHookArgs) -> None:
        if args.exc_value is not None:
            with errors_lock:
                errors.append(args.exc_value)

    def _run_with_barrier(fn: Callable[[], None]) -> None:
        barrier.wait()
        fn()

    def _writer(inst: str) -> None:
        for i in range(iterations):
            log.record(
                instrument_id=inst,
                reason=f"err-{i}",
                at=STAMP + timedelta(milliseconds=i),
            )
            if i % 2 == 0:
                log.clear(inst)

    def _reader() -> None:
        for _ in range(iterations * 2):
            _ = log.count
            _ = log.summary
            _ = log.latest_at

    def _make_writer(inst: str) -> Callable[[], None]:
        return lambda: _writer(inst)

    threads = [
        threading.Thread(target=_run_with_barrier, args=(_make_writer(inst),))
        for inst in instruments
    ]
    threads.extend(threading.Thread(target=_run_with_barrier, args=(_reader,)) for _ in range(2))
    threading.excepthook = _capture_error
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
            assert not thread.is_alive()
    finally:
        threading.excepthook = previous_hook

    assert errors == []
    assert log.count == len(instruments) * iterations
    for inst in instruments:
        log.clear(inst)
    assert log.summary is None
    assert log.latest_at is None

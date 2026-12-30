"""Unit tests for OrderRejectionLog length cap and word-boundary truncation."""

from __future__ import annotations

from datetime import datetime, timezone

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

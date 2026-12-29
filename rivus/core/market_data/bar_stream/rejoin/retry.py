"""Bounded rejoin of a shared-stream client after a stale heartbeat or producer takeover."""

from __future__ import annotations

import logging
import threading
from typing import Callable

from rivus.core.market_data.bar_stream.constant import MAX_REJOIN_ATTEMPTS, REJOIN_RETRY_SECONDS
from rivus.core.market_data.bar_stream.errors import ProducerTakeoverError, StaleHeartbeatError
from rivus.core.market_data.bar_stream.rejoin.budget import RejoinBudget
from rivus.core.market_data.bar_stream.rejoin.errors import RejoinReplayError
from rivus.core.market_data.bar_stream.shared.errors import SharedBarError
from rivus.core.market_data.errors.code import stored_class_name

logger = logging.getLogger(__name__)


def rejoin_with_retry(
    attempt: Callable[[], None],
    cause: SharedBarError,
    *,
    sleep: Callable[[float], None],
    closed: threading.Event,
    budget: RejoinBudget,
) -> None:
    """Run ``attempt`` (reopen, replay, verify) up to ``MAX_REJOIN_ATTEMPTS`` times, the
    first at once, later ones after ``REJOIN_RETRY_SECONDS``; the last failure is raised.

    Other errors (missing stream, version mismatch, refused subscription) propagate at
    once. No bars are delivered meanwhile. ``budget`` caps rejoins per window across calls
    so producers flapping over each other do not look healthy.
    """
    budget.spend(cause)
    error = cause
    for number in range(1, MAX_REJOIN_ATTEMPTS + 1):
        if number > 1:
            sleep(REJOIN_RETRY_SECONDS)
        if closed.is_set():
            return
        logger.warning(
            "bar_stream_rejoin_attempt",
            extra={
                "attempt": number,
                "max_attempts": MAX_REJOIN_ATTEMPTS,
                "cause": stored_class_name(error),
            },
        )
        try:
            attempt()
            return
        except (StaleHeartbeatError, ProducerTakeoverError, RejoinReplayError) as retry_error:
            error = retry_error
    raise error

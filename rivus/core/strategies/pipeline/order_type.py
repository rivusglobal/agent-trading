"""OrderType — the execution directive for a :class:`TradingIntent`.

Deliberately NOT an import of ``rivus.core.contracts.signal.SignalOrderType``: the pipeline package
must never import the legacy ``Signal`` module
(`tests/v3/pipeline/test_no_legacy_signal_in_pipeline.py`). ``TRAIL`` is excluded. ``CANCEL`` is a
retraction, not a target, admitted only under ``TradingIntent.__post_init__``'s validation.
"""

from __future__ import annotations

from enum import StrEnum


class OrderType(StrEnum):
    """How an intent's target should be executed.

    - ``MARKET`` — fill at the next bar's open (subject to the run's
      ``execution_policy`` tactic).
    - ``LIMIT`` — fill only if price reaches ``limit_price``; bypasses the
      run's ``execution_policy`` tactic entirely.
    - ``STOP`` — fill when price reaches ``stop_price``; optional
      ``limit_price`` acts as a stop-limit cap.
    - ``CANCEL`` — retract pending ENTRIES for this one instrument: pending
      LIMIT and MARKET orders that would add exposure. Closes of a filled
      position (e.g. a take-profit LIMIT) and STOP orders are never retracted.
      Side must be FLAT with zero weight; it never produces a close or a new
      order.
    """

    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    CANCEL = "cancel"

"""The real time source ``LiveAdapter`` waits and measures with.

Late-bound on purpose: each call looks ``time.sleep`` / ``time.monotonic`` up when it runs, so a
test that patches the ``time`` module still controls an adapter built with these. Production passes
them explicitly from its builders; a test passes its own recorder and fake clock instead.
"""

from __future__ import annotations

import time


def wall_sleep(seconds: float) -> None:
    time.sleep(seconds)


def monotonic_seconds() -> float:
    return time.monotonic()

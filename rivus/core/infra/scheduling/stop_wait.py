"""Timed wait on an ``asyncio.Event``: the asyncio twin of ``threading.Event.wait(timeout)``."""

from __future__ import annotations

import asyncio


async def stopped_within(stop: asyncio.Event, timeout: float) -> bool:
    """``True`` once ``stop`` is set, ``False`` when ``timeout`` seconds pass first."""
    try:
        await asyncio.wait_for(stop.wait(), timeout=timeout)
    except TimeoutError:
        return False
    return True

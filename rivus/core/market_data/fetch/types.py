"""Small value types and enums of ``rivus.core.market_data.fetch``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

_T = TypeVar("_T")


@dataclass(frozen=True)
class CoalesceFetchSteps(Generic[_T]):
    """``still_needed`` re-derives from durable state whether a live fetch is still required;
    ``fetch`` performs ONLY the live fetch; ``writeback`` persists its result and runs only
    while the claim is held; ``invalidate_local_view`` drops in-process caches before the
    decisive re-check. See :func:`rivus.core.market_data.fetch.coalescer.coalesce_fetch`.
    """

    still_needed: Callable[[], bool]
    fetch: Callable[[], _T]
    writeback: Callable[[_T], None]
    invalidate_local_view: Callable[[], None]

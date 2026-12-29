"""``overlaps_contract_life`` and ``ContractLivenessIndex``: the ONE answer to "is this
contract live on this day", plus a per-day index so rolling replays do not walk every
instrument every day.
"""

from __future__ import annotations

from bisect import bisect_left, insort
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta
from typing import List, Mapping, Optional, Sequence, Set, Tuple

from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
    PredictionContractSpec,
    contract_life_end,
)

_ONE_DAY = timedelta(days=1)

# ``PredictionContractSpec.market_start``'s default sentinel for a spec that
# never captured a real market-start (see that field's docstring). Derived
# from the field's own default rather than a re-hardcoded literal, so this
# stays correct if that default ever changes. A spec carrying this value is
# treated as always live, exactly like a spec-less instrument -- it has no
# meaningful lower bound to filter on.
_MARKET_START_SENTINEL = next(
    f.default for f in fields(PredictionContractSpec) if f.name == "market_start"
)


def overlaps_contract_life(
    spec: PredictionContractSpec, window_start: datetime, window_end: datetime
) -> bool:
    """True iff ``[window_start, window_end)`` overlaps ``[market_start,
    contract_life_end)``: the one encoding used by fetch windows and densifying.
    """
    return not (window_end <= spec.market_start or window_start >= contract_life_end(spec))


def is_expired_strictly_before(spec: PredictionContractSpec, day: datetime) -> bool:
    """True iff the life end is strictly before ``day``.

    Deliberately differs from :func:`overlaps_contract_life` (expiry only; ``False`` at
    ``day == life_end``): eviction (``_evict_settled_instruments``) depends on this edge.
    """
    return contract_life_end(spec) < day


@dataclass
class _SweepState:
    """Mutable incremental-sweep cursor for :meth:`ContractLivenessIndex.live_on_day`."""

    last_day_start: Optional[datetime] = None
    join_ptr: int = 0
    leave_ptr: int = 0
    active_sorted: List[int] = field(default_factory=list)
    active_set: Set[int] = field(default_factory=set)


@dataclass(frozen=True)
class ContractLivenessIndex:
    """Per-day index of which declared ``instruments`` are live, built once over the declared order
    and resolved contract specs.

    - ``live_on_day`` returns a subsequence in declared order (streaming/eager merge-sort
      tie-break parity depends on it).
    - Restrictive only where emptiness is provable: no spec, or the unknown ``market_start``
      sentinel, means always live.
    - Sweep pointer over ``market_start``/``expiry`` buckets: amortized
      O(instruments + days) for ascending days; a backward jump rebuilds and resumes.
    """

    instruments: Sequence[str]
    contract_specs: Mapping[str, PredictionContractSpec]
    _always_live: Tuple[int, ...] = field(init=False, repr=False, compare=False)
    _join_events: Tuple[Tuple[datetime, int], ...] = field(init=False, repr=False, compare=False)
    _leave_events: Tuple[Tuple[datetime, int], ...] = field(init=False, repr=False, compare=False)
    _sweep: _SweepState = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        always_live: List[int] = []
        bounded: List[Tuple[int, PredictionContractSpec]] = []
        for idx, instrument_id in enumerate(self.instruments):
            spec = self.contract_specs.get(instrument_id)
            if spec is None or spec.market_start == _MARKET_START_SENTINEL:
                always_live.append(idx)
            else:
                bounded.append((idx, spec))
        object.__setattr__(self, "_always_live", tuple(always_live))
        object.__setattr__(
            self,
            "_join_events",
            tuple(sorted(((spec.market_start, idx) for idx, spec in bounded))),
        )
        object.__setattr__(
            self,
            "_leave_events",
            tuple(sorted(((contract_life_end(spec), idx) for idx, spec in bounded))),
        )
        object.__setattr__(self, "_sweep", _SweepState())

    def live_on_day(self, day_start: datetime) -> Sequence[str]:
        """Return the declared-order subsequence of ``instruments`` live on
        ``[day_start, day_start + 1 day)``.

        Safe to call in any day order (the arbitrary-order correctness
        requirement); only ascending calls get the amortized fast path.
        """
        day_end = day_start + _ONE_DAY
        sweep = self._sweep
        if sweep.last_day_start is not None and day_start < sweep.last_day_start:
            # Backward jump (e.g. day_slice's warmup catch-up starting before
            # assert_prewarmed's prepare-time sweep already advanced past that
            # day). Rebuild the active set for this day from the event
            # pointers reset to the start, then resume incremental sweeping.
            sweep.join_ptr = 0
            sweep.leave_ptr = 0
            sweep.active_sorted = []
            sweep.active_set = set()

        while (
            sweep.join_ptr < len(self._join_events)
            and self._join_events[sweep.join_ptr][0] < day_end
        ):
            _, idx = self._join_events[sweep.join_ptr]
            if idx not in sweep.active_set:
                sweep.active_set.add(idx)
                insort(sweep.active_sorted, idx)
            sweep.join_ptr += 1

        while (
            sweep.leave_ptr < len(self._leave_events)
            and self._leave_events[sweep.leave_ptr][0] <= day_start
        ):
            _, idx = self._leave_events[sweep.leave_ptr]
            if idx in sweep.active_set:
                sweep.active_set.discard(idx)
                pos = bisect_left(sweep.active_sorted, idx)
                del sweep.active_sorted[pos]
            sweep.leave_ptr += 1

        sweep.last_day_start = day_start

        # Linear two-pointer merge of two already-sorted index sequences
        # (`_always_live` is static; `active_sorted` is kept sorted
        # incrementally above) rather than re-sorting their concatenation
        # from scratch every call.
        merged: List[int] = []
        i, j = 0, 0
        active = sweep.active_sorted
        always_live = self._always_live
        while i < len(active) and j < len(always_live):
            if active[i] < always_live[j]:
                merged.append(active[i])
                i += 1
            else:
                merged.append(always_live[j])
                j += 1
        merged.extend(active[i:])
        merged.extend(always_live[j:])
        return [self.instruments[k] for k in merged]

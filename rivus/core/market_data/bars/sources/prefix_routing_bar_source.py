"""PrefixRoutingBarSource — route bar fetches by instrument prefix."""

from __future__ import annotations

from datetime import datetime
from typing import List, Mapping

from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.client import Bar
from rivus.core.market_data.fetch.governor import bucket_for_instrument, process_pacer_for_bucket


class PrefixRoutingBarSource:
    """Route each instrument to the source registered for its URI prefix."""

    def __init__(self, source_by_prefix: Mapping[str, BarFetchSource]) -> None:
        if not source_by_prefix:
            raise ValueError("PrefixRoutingBarSource requires at least one prefix source")
        self._source_by_prefix = dict(source_by_prefix)

    def fetch_window(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        **kwargs,
    ) -> List[Bar]:
        prefix, separator, _feedcode = instrument_id.partition(":")
        if not separator:
            raise ValueError(
                f"Instrument {instrument_id!r} must include a prefix before ':' "
                "for routed source-backed bar fetch"
            )
        if prefix not in self._source_by_prefix:
            raise ValueError(
                f"No source-backed bar fetch route configured for prefix {prefix!r}. "
                f"Configured prefixes: {sorted(self._source_by_prefix)}"
            )
        source = self._source_by_prefix[prefix]
        # Pace the venue before every routed fetch. This is the only place every
        # routed path — lazy backfill (governor=None), engine gap-reconcile,
        # engine warmup, the server ML probe, ml_cli — both names its venue and
        # sits on the real outbound request, and the process-scoped bucket is the
        # only pacing that outlives a job: a paper/live engine has no deadline and
        # no JobRequestGovernor, and the us_equity/ashare sources carry no limiter
        # of their own. Pacing only; retry and fault classification stay at
        # whole-fetch granularity in ``bar_provider``.

        process_pacer_for_bucket(bucket_for_instrument(instrument_id)).wait()
        return source.fetch_window(
            instrument_id=instrument_id,
            start=start,
            end=end,
            frequency=frequency,
            **kwargs,
        )

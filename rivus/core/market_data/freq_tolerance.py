"""Per-frequency tiered-cache freshness tolerance."""

from datetime import timedelta
from typing import Dict

# Per-frequency timestamp tolerances used by fetch_bars and fetch_bars_from_cache
# to determine whether the tiered cache window is "complete enough" to serve a
# request. Keep both call sites pointing at this single source of truth.
FREQ_TOLERANCES: Dict[str, timedelta] = {
    "1m": timedelta(minutes=1),
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
}


def freq_tolerance(frequency: str) -> timedelta:
    """Tiered-cache freshness tolerance for ``frequency``: the one accessor over
    :data:`FREQ_TOLERANCES` (default one hour).
    """
    return FREQ_TOLERANCES.get(frequency, timedelta(hours=1))

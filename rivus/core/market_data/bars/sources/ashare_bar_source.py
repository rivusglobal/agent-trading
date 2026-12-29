"""A-share instrument prefix for source-backed historical hydration.

A-share has exactly one vendor (Tencent) and requires no credentials, so there is no
multi-source selection here; ``rivus.entry.workers.batch.crypto_market_data_clients`` builds the
one source.
"""

from __future__ import annotations

from rivus.core.market_data.constant import ASHARE_INSTRUMENT_PREFIX as ASHARE_INSTRUMENT_PREFIX
from rivus.core.market_data.constant import (
    ASHARE_INSTRUMENT_PREFIXES as ASHARE_INSTRUMENT_PREFIXES,
)

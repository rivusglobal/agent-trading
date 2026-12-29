"""Small value types and enums of ``rivus.core.market_data.series``."""

from __future__ import annotations

from enum import StrEnum


class SeriesFamily(StrEnum):
    """How a bar series' identity is built.

    ``US_EQUITY_GENERIC`` (``us_equity:SYM``) claims no vendor; ``US_EQUITY_PINNED``
    (``tiingo_iex:SYM``) is a provenance claim about the stored bytes. Crypto,
    A-share and prediction-market ids carry their venue in the prefix: the venue is part of the
    instrument there, not a vendor. ``OTHER`` is every id with no family prefix (a bare
    canonical symbol, ``top_vol:...``).
    """

    US_EQUITY_GENERIC = "us_equity_generic"
    US_EQUITY_PINNED = "us_equity_pinned"
    CRYPTO = "crypto"
    ASHARE = "ashare"
    PREDICTION_MARKET = "polymarket"
    OTHER = "other"


class MigrationAction(StrEnum):
    """What the migration would do for one generic series."""

    COPY = "copy"  # one vendor holds shards: copy them to the generic key and record it
    COPY_FIRST_VENDOR = "copy_first_vendor"  # several vendors: only the first in order is copied

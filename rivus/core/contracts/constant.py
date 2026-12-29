"""Constants and enums shared across the rings; imports nothing above this package."""

from __future__ import annotations

from enum import StrEnum
from typing import Final, NewType

# A feed with its own publication delay; not a price venue. The values a run may declare are the
# feeds the registered venues publish (``VenueDescriptorRegistry.feed_id``).
FeedId = NewType("FeedId", str)


# Account id of every venue whose credentials Rivus itself holds (the managed crypto and
# prediction venues): the user has no per-venue account to choose, but
# the declaration still carries one so required-ness is uniform across venues.
RIVUS_MANAGED_ACCOUNT: Final[str] = "rivus_managed"

# Value of ``RivusConfig.venue_declaration_policy`` stamped on every live row launched
# under the venue-declaration policy. A live engine build refuses a row without the stamp.
VENUE_DECLARATION_POLICY: Final[str] = "ADR-601"

# Separate, deliberately shorter watchdog: the point past which sealed-bar
# silence is worth classifying and (for a live venue with a dead socket)
# acting on. Kept well above a normal quiet 1s-bar gap so an empty second is
# never treated as an outage, and well below the 240s log-only heartbeat so a
# broken subscription is reconnected minutes before the first WARNING. Lives
# here (not in ``realtime``) so ``RivusConfig.validate`` can bound
# ``feed_silence_threshold_seconds`` by it without importing the realtime package.
DEFAULT_MARKET_FRAME_WATCHDOG_SECONDS: Final[float] = 45.0

# A feed delay beyond a day is a typo (or an overflow), not a publication lag.
MAX_FEED_DELAY_SECONDS: Final[int] = 86400

# Every value ``RivusConfig.execution_policy`` may take; ``ExecutionPolicyRouter`` builds each.
EXECUTION_POLICIES: Final[tuple[str, ...]] = ("market", "limit_at_touch", "twap", "limit_retreat")

# A FLAT_BPS rate is in basis points. A positive rate below this cannot be a real venue fee
# (0.1 bps = 0.001%); it is a fraction entered as bps (0.0003 meant as 3 bps), which prices
# fees ~1e4 too small. 0 stays valid (gross of fees).
MIN_FLAT_BPS_FEE_RATE: Final[float] = 0.1


class MlIcDecayStatus(StrEnum):
    """Live IC-decay status recorded on a promoted model."""

    OK = "OK"  # live IC has not decayed past the configured threshold
    DECAYED = "DECAYED"  # live IC dropped below the configured threshold
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"  # not enough live samples to measure IC

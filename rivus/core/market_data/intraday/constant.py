"""Constants of ``rivus.core.market_data.intraday``."""

from __future__ import annotations

from typing import Final

# Dates probed per filter: the first, the last, and evenly spaced dates between, so a submit
# makes a bounded number of Gamma calls whatever the window length.
MAX_SAMPLED_DATES: Final[int] = 5

# Declared rolling-direction filters the probe will judge; a request with more skips the probe
# rather than fan out upstream.
MAX_FILTERS_PROBED: Final[int] = 4

# Wall-clock budget for one submit's whole probe; past it the submit answers retryably.
PROBE_DEADLINE_SECONDS: Final[int] = 60

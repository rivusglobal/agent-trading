"""Constants for the pipeline package."""

from __future__ import annotations

import re
from typing import Final

# How many of an alpha signal's own periods (its recorded ``bar_frequency``) the
# context clock may run past the newest stored score before ``CombinedAlphaFamily``
# raises ``StaleAlphaSignalError``. Stale iff ``as_of - newest > N * period``, so a
# score exactly one period old is still current: a 1d score stamped at day D is the
# latest available score until day D+1's score is due.
ALPHA_SIGNAL_MAX_STALENESS_PERIODS: Final[int] = 1

# Minimum context-grid bars between two ``combined_alpha.partial_row_omitted``
# warnings for the same alpha. After the first, an alpha is re-warned only when it
# leaves MORE instruments out than at its last warning, and at most this often.
PARTIAL_ROW_REWARN_MIN_BARS: Final[int] = 24

# Most alphas one inline blend may run, also the most ``submit_strategy(alpha_ids=...)``
# accepts. Every alpha's ``compute`` runs on every decision bar, so per-bar cost grows
# linearly with the count; blend memory is a per-alpha score row per instrument and does not
# grow with bars (tests/rivus/test_inline_alpha_scores_scale.py). The per-alpha timings in the
# run report remain the evidence for any change.
MAX_INLINE_ALPHAS_PER_BLEND: Final[int] = 50

# File name of the pin map under the staged pool-alpha source root.
ALPHA_SOURCE_PINS_FILENAME: Final[str] = "pins.json"

# Decimal context precision ``TopNConstructor`` splits a budget at when the per-leg
# weight is >= 1: room for the integer digits plus ``WEIGHT_QUANTUM``'s 28 places, so
# the out-of-range weight survives to the unit clamp that reports it.
OUT_OF_RANGE_WEIGHT_PRECISION: Final[int] = 60

# Longest "still waiting on" list BookNeverFormedError spells out; the rest is counted.
WARMUP_ERROR_MAX_WAITING_SHOWN: Final[int] = 5

#: A pool alpha ``code_hash``: sha256 hex digest; also the staged file name, so it must not
#: carry a path separator.
ALPHA_CODE_HASH_PATTERN: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")

#: Longest reason ``AlphaInlineComputeError`` quotes from the error of a signal.
INLINE_ERROR_REASON_MAX_CHARS: Final[int] = 300

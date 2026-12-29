"""Constants of ``rivus.core.market_data.bar_stream.vendor``."""

from __future__ import annotations

from typing import Final

TIINGO_IEX_FEED: Final[str] = "tiingo_iex"
TIINGO_IEX_STREAM: Final[str] = "BARS_TIINGO_IEX"
# The one frequency a vendor feed publishes.
VENDOR_BAR_FREQUENCY: Final[str] = "1m"

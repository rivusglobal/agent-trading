"""Small value types and enums of ``rivus.core.market_data.clients``."""

from __future__ import annotations

from typing import NamedTuple, SupportsFloat


class OhlcvValues(NamedTuple):
    open_value: SupportsFloat | str
    high_value: SupportsFloat | str
    low_value: SupportsFloat | str
    close_value: SupportsFloat | str
    volume_value: SupportsFloat | str

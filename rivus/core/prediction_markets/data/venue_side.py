"""``VenueSide`` — the BUY/SELL side of a prediction-venue fill."""

from __future__ import annotations

from enum import StrEnum


class VenueSide(StrEnum):
    """Side of a fill on the token it was traded in (the Data API's ``side``)."""

    BUY = "BUY"
    SELL = "SELL"

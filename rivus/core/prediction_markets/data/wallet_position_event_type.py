"""The non-TRADE ``/activity`` types that change a wallet's token holdings."""

from __future__ import annotations

from enum import StrEnum


class WalletPositionEventType(StrEnum):
    """``SPLIT`` mints one YES and one NO per share, ``MERGE`` burns one of each; a
    ``CONVERSION`` (neg-risk NO -> other outcomes) names no legs on the wire; they are read from
    its transaction receipt."""

    SPLIT = "SPLIT"
    MERGE = "MERGE"
    CONVERSION = "CONVERSION"

"""How a book is collateralized for pre-trade admission."""

from enum import StrEnum


class CollateralMode(StrEnum):
    """FULLY_COLLATERALIZED: every increase must be paid in cash (cash never negative).
    MARGIN: cash may go negative; only the gross-leverage cap limits the book."""

    FULLY_COLLATERALIZED = "fully_collateralized"
    MARGIN = "margin"

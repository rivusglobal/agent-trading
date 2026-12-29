"""The construction options ``check_selection_options`` validates."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class SelectionOptionsInput:
    selection: str
    entry_z: Decimal | None
    exit_z: Decimal | None
    max_net_exposure: Decimal | None
    no_trade_band: Decimal
    n_long: int
    n_short: int
    gross_exposure: Decimal
    net_exposure: Decimal | None
    mode: str
    weighting: str
    neutrality: str
    target_vol: Decimal | None

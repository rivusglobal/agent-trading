"""What one background positions read returns to the engine tick."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Mapping

from rivus.core.market_data.fields.ingestion.wallet.types import WalletPositionsSnapshot
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec


@dataclass(frozen=True)
class WalletPositionsRead:
    """The ``snapshot``, the specs Gamma newly resolved for it (by lowercase condition id) and
    the held conditions Gamma could not map (undated, not returned, skipped), so the next read
    does not ask Gamma about them again. ``n_asked`` is how many conditions this read asked Gamma
    about: asking and resolving none counts toward the producer's failure latch."""

    snapshot: WalletPositionsSnapshot
    new_specs: tuple[tuple[str, PredictionContractSpec], ...]
    new_unmappable: frozenset[str]
    n_asked: int


WalletPositionsReader = Callable[
    [datetime, Mapping[str, PredictionContractSpec], frozenset[str]], WalletPositionsRead
]

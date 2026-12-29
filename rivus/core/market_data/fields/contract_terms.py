"""ContractTerms — contract-timing metadata for one prediction-market instrument.

A projection of :class:`~rivus.core.prediction_markets.contracts.
prediction_contract_spec.PredictionContractSpec` onto the small set of fields a
pipeline ``Strategy`` needs for expiry-aware, second-level-precision gating
(entry-window cutoffs, thin-margin-veto reference instants). ``None`` on
:attr:`InstrumentMeta.contract` means "not a dated contract" -- never
"unknown".

``PredictionContractSpec`` remains the sole source of truth; this is a
read-only projection built by exactly one adapter,
``rivus.core.trading.engine.contract.terms_adapter.contract_terms_from_spec``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class ContractTerms:
    """Contract-timing metadata for one dated (expiring) instrument.

    ``expiry`` and ``market_start`` are timezone-aware. ``subtype`` is mirrored verbatim
    from ``PredictionContractSpec.contract_subtype``, deliberately a plain ``str``: the
    narrower ``PredictionContractSubtype`` enum would misclassify every other subtype.
    ``duration_minutes`` is the question window of "direction" contracts, ``None`` where
    not applicable.
    """

    expiry: datetime
    market_start: datetime
    underlying: str
    subtype: str
    duration_minutes: int | None = None

    def __post_init__(self) -> None:
        if self.expiry.tzinfo is None:
            raise ValueError("ContractTerms.expiry must be timezone-aware")
        if self.market_start.tzinfo is None:
            raise ValueError("ContractTerms.market_start must be timezone-aware")

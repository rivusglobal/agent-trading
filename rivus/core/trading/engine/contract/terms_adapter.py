"""Projects a ``PredictionContractSpec`` onto ``ContractTerms``.

``PredictionContractSpec`` remains the single source of truth for a
prediction-market contract's identity. This module is the ONE place that
projects it down to the small set of fields ``InstrumentMeta.contract`` (and
therefore a pipeline ``Strategy``) needs. Lives in ``engine/``, not
``fields/``, so ``fields/`` never imports ``prediction/``.
"""

from __future__ import annotations

from rivus.core.market_data.fields.contract_terms import ContractTerms
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec


def contract_terms_from_spec(spec: PredictionContractSpec) -> ContractTerms:
    """Return the ``ContractTerms`` projection of ``spec``.

    Total for every valid ``PredictionContractSpec`` -- if a spec exists for an
    instrument, this must succeed or raise, never silently substitute
    ``None``. ``None`` on ``InstrumentMeta.contract`` is only legitimate for
    instruments that have no spec at all (non-prediction-market instruments).
    """
    return ContractTerms(
        expiry=spec.expiry,
        market_start=spec.market_start,
        underlying=spec.underlying,
        subtype=spec.contract_subtype,
        duration_minutes=spec.duration_minutes,
    )

"""The resolved contract spec of every prediction-market bar requirement's instrument."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rivus.core.prediction_markets.discovery.prediction_contract_serialization import row_to_spec

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rivus.core.infra.config.rivus_config import RivusConfig
    from rivus.core.market_data.closure.types import BarRequirement
    from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
        PredictionContractSpec,
    )


def resolved_contract_specs(
    config: "RivusConfig", requirements: "Sequence[BarRequirement]"
) -> "dict[str, PredictionContractSpec]":
    """The resolved contract spec of every requirement's instrument; a missing one fails loud."""
    instrument_ids = list(dict.fromkeys(req.instrument_id for req in requirements))
    specs_by_instrument = {
        row["instrument_id"]: row_to_spec(row) for row in config.resolved_contract_specs
    }
    missing = [inst for inst in instrument_ids if inst not in specs_by_instrument]
    if missing:
        raise RuntimeError(
            "Polymarket prewarm requires a resolved contract spec for every polymarket "
            f"instrument (contract resolution should have produced them); missing {sorted(missing)}"
        )
    resolved = {inst: specs_by_instrument[inst] for inst in instrument_ids}
    return resolved

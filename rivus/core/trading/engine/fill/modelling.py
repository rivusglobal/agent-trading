"""The ONE place a backtest's thin-bar fill modelling is resolved from its declarations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, Mapping, Optional, Union

from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.infra.storage.block_field import read_block_field, stored_money
from rivus.core.infra.wire_adapter import is_mapping, is_str
from rivus.core.trading.engine.constant import DEFAULT_BACKTEST_PARTICIPATION_RATE
from rivus.core.trading.engine.fee.model import FeeModelConfig
from rivus.core.trading.engine.fill.allowance import validate_participation_rate
from rivus.core.trading.engine.fill.types import FillCounts
from rivus.core.trading.engine.participation_rate_source import ParticipationRateSource

FILL_MODELLING_BLOCK = "fill_modelling"

# Basis-point ceiling: 10000 bps == 100%. Fees or slippage at or above this
# level are economically impossible and almost certainly a unit-conversion bug.
BPS_CEILING = 10000.0


def instrument_prefix(instrument_id: str) -> Optional[str]:
    """Return the venue prefix before ``:`` for a prefixed instrument id, else ``None``."""
    if ":" not in instrument_id:
        return None
    return instrument_id.split(":", 1)[0]


def validate_prefix_key(prefix: object, field_name: str) -> str:
    """Validate a single instrument-prefix key (non-blank string without ``:``)."""
    if not is_str(prefix):
        raise ValueError(
            f"{field_name} keys must be non-empty strings, got {type(prefix).__name__}"
        )
    if not prefix or not prefix.strip() or prefix != prefix.strip() or ":" in prefix:
        raise ValueError(
            f"{field_name} keys must be non-blank prefix strings without ':', got {prefix!r}"
        )
    return prefix


def normalize_fee_model_by_prefix(
    overrides: Optional[Mapping[str, FeeModelConfig]],
) -> Dict[str, FeeModelConfig]:
    """Validate and copy ``fee_model_by_prefix`` into a fresh dict."""
    if overrides is None:
        return {}
    if not is_mapping(overrides):
        raise ValueError(
            f"fee_model_by_prefix must be a mapping of prefix to FeeModelConfig, "
            f"got {type(overrides).__name__}"
        )
    normalized: Dict[str, FeeModelConfig] = {}
    for raw_prefix, model in overrides.items():
        prefix = validate_prefix_key(raw_prefix, "fee_model_by_prefix")
        if type(model) is not FeeModelConfig:
            raise ValueError(
                f"fee_model_by_prefix[{prefix!r}] must be a FeeModelConfig, "
                f"got {type(model).__name__}"
            )
        normalized[prefix] = model
    return normalized


def normalize_slippage_bps_by_prefix(
    overrides: Optional[Mapping[str, float]],
) -> Dict[str, float]:
    """Validate and copy ``slippage_bps_by_prefix`` (finite values in ``[0, 10000)``)."""
    if overrides is None:
        return {}
    if not is_mapping(overrides):
        raise ValueError(
            f"slippage_bps_by_prefix must be a mapping of prefix to float, "
            f"got {type(overrides).__name__}"
        )
    normalized: Dict[str, float] = {}
    for raw_prefix, raw_value in overrides.items():
        prefix = validate_prefix_key(raw_prefix, "slippage_bps_by_prefix")
        if type(raw_value) not in (int, float):
            raise ValueError(
                f"slippage_bps_by_prefix[{prefix!r}] must be a finite number in "
                f"[0, {BPS_CEILING}), got {type(raw_value).__name__}"
            )
        value = float(raw_value)
        if not math.isfinite(value) or value < 0.0 or value >= BPS_CEILING:
            raise ValueError(
                f"slippage_bps_by_prefix[{prefix!r}] must satisfy 0 <= slippage_bps < "
                f"{BPS_CEILING}, got {raw_value}"
            )
        normalized[prefix] = value
    return normalized


def normalize_max_participation_rate_by_prefix(
    overrides: Optional[Mapping[str, Union[Decimal, float]]],
) -> Dict[str, Decimal]:
    """Validate and copy ``max_participation_rate_by_prefix`` (finite values in ``(0, 1]``)."""
    if overrides is None:
        return {}
    if not is_mapping(overrides):
        raise ValueError(
            f"max_participation_rate_by_prefix must be a mapping of prefix to rate in (0, 1], "
            f"got {type(overrides).__name__}"
        )
    normalized: Dict[str, Decimal] = {}
    for raw_prefix, raw_value in overrides.items():
        prefix = validate_prefix_key(raw_prefix, "max_participation_rate_by_prefix")
        if type(raw_value) is Decimal:
            rate = raw_value
        elif type(raw_value) in (int, float):
            float_value = float(raw_value)
            if not math.isfinite(float_value):
                raise ValueError(
                    f"max_participation_rate_by_prefix[{prefix!r}] must be finite in (0, 1], "
                    f"got {raw_value}"
                )
            rate = Decimal(str(float_value))
        else:
            raise ValueError(
                f"max_participation_rate_by_prefix[{prefix!r}] must be a finite number in "
                f"(0, 1], got {type(raw_value).__name__}"
            )
        validate_participation_rate(rate)
        normalized[prefix] = rate
    return normalized


@dataclass(frozen=True)
class FillModelling:
    """Resolved participation rate, its source, and the thin flat bar threshold (0 = off)."""

    max_participation_rate: Decimal
    rate_source: ParticipationRateSource
    thin_bar_min_volume: Decimal

    def __post_init__(self) -> None:
        """Range rules hold for every instance, including one parsed back from a stored block."""
        validate_participation_rate(self.max_participation_rate)
        if not self.thin_bar_min_volume >= 0:
            raise ValueError(f"thin_bar_min_volume must be >= 0, got {self.thin_bar_min_volume}")

    def to_block(self, counts: FillCounts) -> dict:
        """The summary stamp: the resolved settings plus what they did to this run's fills."""
        return {
            "max_participation_rate": str(self.max_participation_rate),
            "max_participation_rate_source": self.rate_source.value,
            "thin_bar_min_volume": str(self.thin_bar_min_volume),
            "fills_blocked_thin_flat_bar": counts.blocked_thin_flat_bar,
            "fills_capped_by_participation": counts.capped_by_participation,
            "fills_declined_slip_to_payout_bound": counts.declined_slip_to_payout_bound,
            "fills_declined_binary_reference_out_of_range": (
                counts.declined_binary_reference_out_of_range
            ),
        }

    @classmethod
    def from_block(cls, block: Mapping[str, object]) -> FillModelling:  # summary boundary
        """Parse the settings half of :meth:`to_block`; a missing or malformed field raises."""
        return cls(
            max_participation_rate=read_block_field(
                block, "max_participation_rate", FILL_MODELLING_BLOCK, stored_money
            ),
            rate_source=read_block_field(
                block,
                "max_participation_rate_source",
                FILL_MODELLING_BLOCK,
                ParticipationRateSource,
            ),
            thin_bar_min_volume=read_block_field(
                block, "thin_bar_min_volume", FILL_MODELLING_BLOCK, stored_money
            ),
        )


def resolve_fill_modelling(
    exchange: str,
    declared_rate: Optional[Decimal],
    declared_min_volume: Optional[Decimal],
) -> FillModelling:
    """A declared value wins; an undeclared rate is 1 on every exchange; an undeclared thin
    flat bar minimum is the exchange's venue default (off when it declares none)."""
    if declared_rate is None:
        rate = DEFAULT_BACKTEST_PARTICIPATION_RATE
        source = ParticipationRateSource.DEFAULT
    else:
        rate = declared_rate
        source = ParticipationRateSource.DECLARED
    validate_participation_rate(rate)
    if declared_min_volume is None:
        min_volume = require_venue_descriptors().thin_flat_bar_min_volume(exchange)
    else:
        min_volume = declared_min_volume
    return FillModelling(rate, source, min_volume)

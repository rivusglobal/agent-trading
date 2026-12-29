"""Classify the unit of a stored OKX derivative daily volume.

A daily bar sums its 24 hourly bars and hourly volume is contracts before the cutover, so the day's
own 1h sum decides whether a stored 1d value is contracts or base units.
"""

from __future__ import annotations

from enum import Enum
from typing import Final

import numpy as np
import numpy.typing as npt


class OkxDailyVolumeUnit(str, Enum):
    """Unit of a stored OKX derivative 1d volume, judged against that day's 24 stored 1h bars."""

    BASE = "base"  # daily == sum(1h contracts) x ctVal
    CONTRACT = "contract"  # daily == sum(1h contracts)
    UNEXPLAINED = "unexplained"  # matches neither (or ctVal == 1, where the two are the same)


# Relative tolerance for matching a daily volume to the 1h sum: the two are the same candles
# aggregated, measured within 0.1% (AAVE 2021-10 max ratio 1.000944).
OKX_DAILY_VOLUME_MATCH_RTOL: Final[float] = 2e-3


def classify_okx_daily_volume_units(
    daily_volumes: npt.NDArray[np.float64],
    hourly_contract_sums: npt.NDArray[np.float64],
    ct_val: float,
) -> list[OkxDailyVolumeUnit]:
    """Per-day unit of ``daily_volumes`` given the same days' summed hourly contract counts."""
    if daily_volumes.shape != hourly_contract_sums.shape:
        raise ValueError(
            f"daily_volumes {daily_volumes.shape} and hourly_contract_sums "
            f"{hourly_contract_sums.shape} must align per day"
        )
    # Both hypotheses predict the same value when ctVal is ~1, and a zero hourly sum predicts
    # zero under either: the evidence cannot separate the units, so never guess.
    indistinct = np.isclose(ct_val, 1.0, rtol=OKX_DAILY_VOLUME_MATCH_RTOL, atol=0.0)
    informative = hourly_contract_sums > 0.0
    as_contract = np.isclose(
        daily_volumes, hourly_contract_sums, rtol=OKX_DAILY_VOLUME_MATCH_RTOL, atol=0.0
    )
    as_base = np.isclose(
        daily_volumes, hourly_contract_sums * ct_val, rtol=OKX_DAILY_VOLUME_MATCH_RTOL, atol=0.0
    )
    return [
        (
            OkxDailyVolumeUnit.UNEXPLAINED
            if indistinct or not i
            else (
                OkxDailyVolumeUnit.CONTRACT
                if c
                else OkxDailyVolumeUnit.BASE
                if b
                else OkxDailyVolumeUnit.UNEXPLAINED
            )
        )
        for i, c, b in zip(informative, as_contract, as_base, strict=False)
    ]

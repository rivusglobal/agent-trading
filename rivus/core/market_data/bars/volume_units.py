"""Stored-bar volume units: the reference columns, the unit error and the installed converter.

A venue whose stored volumes are not always base units installs a converter
(:func:`set_bar_volume_converter`); bar loaders call :func:`base_unit_volumes`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd


class BarVolumeUnitError(ValueError):
    """A stored bar needs a volume-unit conversion that cannot be made."""


@dataclass(frozen=True)
class VolumeReferenceColumns:
    """The per-bar columns a volume-unit conversion reads beside ``volume``.

    Each array is aligned to the bars, or ``None`` when the shard lacks that column.
    ``base_volumes`` is the exchange's own base-unit volume; ``closes`` and ``quote_volumes``
    cross-check a contract-size conversion.
    """

    base_volumes: Optional[npt.NDArray[np.float64]] = None
    closes: Optional[npt.NDArray[np.float64]] = None
    quote_volumes: Optional[npt.NDArray[np.float64]] = None


class BarVolumeConverter(Protocol):
    def __call__(
        self,
        instrument_id: str,
        timestamps: Sequence[datetime],
        volumes: npt.NDArray[np.float64],
        *,
        frequency: str,
        reference: VolumeReferenceColumns,
    ) -> npt.NDArray[np.float64]: ...


_converter: BarVolumeConverter | None = None


def set_bar_volume_converter(converter: BarVolumeConverter) -> None:
    """Install the process's stored-volume to base-unit conversion."""
    global _converter
    _converter = converter


def numeric_column_or_none(frame: pd.DataFrame, column: str) -> Optional[npt.NDArray[np.float64]]:
    """``frame[column]`` as floats (unparseable -> NaN), or ``None`` when the shard lacks it."""
    if column not in frame.columns:
        return None
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)


def base_unit_volumes(
    instrument_id: str,
    timestamps: Sequence[datetime],
    volumes: npt.NDArray[np.float64],
    *,
    frequency: str,
    reference: VolumeReferenceColumns,
) -> npt.NDArray[np.float64]:
    """Stored bar ``volumes`` in BASE units, converted by the installed venue converter."""
    if _converter is None:
        raise RuntimeError(
            "bar volume converter is not installed; "
            "the program's start-up code must install it "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _converter(instrument_id, timestamps, volumes, frequency=frequency, reference=reference)

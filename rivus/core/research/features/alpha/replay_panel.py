"""AlphaReplayPanel: the per-run array form of an AlphaIcRunner replay (all instruments
at the panel frequency).

No lookahead: window ``j`` ends at ``positions[i, j]``, the bar stamped
``timestamps[j]``, and no later index is formed. Positions index each instrument's own
bar list, so bridged gaps behave as on the per-timestamp path.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Dict, Final, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.market_data.fields.constant import BAR_EVAL_CARRY_MAX_GAP_BARS
from rivus.core.research.features.alpha.lookback import (
    MAX_REPLAY_PANEL_BYTES,
    AlphaReplayPanelTooLargeError,
)
from rivus.core.research.features.bar.utils import bars_to_arrays

if TYPE_CHECKING:
    from rivus.core.research.features.alpha.columnar_bar_loader import ColumnarInstrumentBars

#: Numeric bar fields held in ``data`` (axis 0), named like the formula panel fields.
REPLAY_FIELDS: Final[Tuple[str, ...]] = (
    "close",
    "high",
    "low",
    "open",
    "volume",
    "quote_volume",
    "base_volume",
    "vwap",
)
_BAR_ARRAY_ATTRS: Final[Tuple[str, ...]] = (
    "closes",
    "highs",
    "lows",
    "opens",
    "volumes",
    "quote_volumes",
    "base_volumes",
    "vwaps",
)


def panel_bytes(n_inst: int, n_ts: int, n_max: int) -> int:
    """Bytes ``AlphaReplayPanel.build`` allocates: two bool and two int32 grids plus the fields."""
    grids = n_inst * n_ts * (2 * np.dtype(bool).itemsize + 2 * np.dtype(np.int32).itemsize)
    return grids + len(REPLAY_FIELDS) * n_inst * n_max * np.dtype(np.float64).itemsize


def _align_instrument_series(
    inst: str,
    inst_ns: np.ndarray,
    ts_ns: np.ndarray,
    lookback: int,
    limit_ns: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Align one instrument's sorted nanosecond bar timestamps onto the replay timestamp grid."""
    steps = np.diff(inst_ns)
    if np.any(steps <= 0):
        raise ValueError(
            f"{inst}: bar timestamps must be strictly increasing for the batch "
            "replay panel (duplicate or unsorted bars)"
        )
    pos = np.searchsorted(inst_ns, ts_ns, side="right") - 1
    safe = np.maximum(pos, 0)
    present = (pos >= 0) & (inst_ns[safe] == ts_ns)
    started = inst_ns[0] <= ts_ns
    first = pos + 1 - lookback
    if limit_ns is not None:
        marks = np.zeros(len(inst_ns), dtype=np.int64)
        breaks = np.flatnonzero(steps > limit_ns) + 1
        marks[breaks] = breaks
        first = np.maximum(first, np.maximum.accumulate(marks)[safe])
    trail_len = np.where(present, pos + 1 - np.maximum(first, 0), 0)
    return present, started, safe, trail_len


@dataclass(frozen=True)
class ColumnarReplaySpec:
    """Grid specification for :meth:`AlphaReplayPanel.build_from_columnar`."""

    reference_instrument_ids: frozenset[str]
    timestamps: Sequence[datetime]
    timestamps_ns: Optional[np.ndarray]
    lookback: int
    bridge_bar_delta: Optional[timedelta]


@dataclass(frozen=True)
class AlphaReplayPanel:
    """Arrays for one replay. ``instruments`` is sorted and includes reference ids."""

    instruments: Tuple[str, ...]
    scored: np.ndarray  # (n_inst,) bool: False for reference (data-only) instruments
    timestamps: Tuple[datetime, ...]
    lookback: int
    present: np.ndarray  # (n_inst, n_ts) bool: a bar stamped exactly at the timestamp
    started: np.ndarray  # (n_inst, n_ts) bool: the instrument's first bar is <= timestamp
    positions: np.ndarray  # (n_inst, n_ts) int32: index of that bar in the instrument's bars
    trail_len: np.ndarray  # (n_inst, n_ts) int32: 0 where not present
    data: np.ndarray  # (n_fields, n_inst, n_max) float64, NaN padded
    field_names: Tuple[str, ...]

    @classmethod
    def _allocate_grids(
        cls, n_inst: int, n_ts: int, n_max: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        estimate = panel_bytes(n_inst, n_ts, n_max)
        if estimate > MAX_REPLAY_PANEL_BYTES:
            raise AlphaReplayPanelTooLargeError(
                instruments=n_inst,
                timestamps=n_ts,
                estimate_bytes=estimate,
                limit=MAX_REPLAY_PANEL_BYTES,
            )
        return (
            np.zeros((n_inst, n_ts), dtype=bool),
            np.zeros((n_inst, n_ts), dtype=bool),
            np.zeros((n_inst, n_ts), dtype=np.int32),
            np.zeros((n_inst, n_ts), dtype=np.int32),
            np.full((len(REPLAY_FIELDS), n_inst, n_max), np.nan, dtype=np.float64),
        )

    @classmethod
    def build(
        cls,
        all_bars: Dict[str, List[Bar]],
        reference_instrument_ids: frozenset[str],
        timestamps: Sequence[datetime],
        lookback: int,
        bridge_bar_delta: Optional[timedelta],
    ) -> "AlphaReplayPanel":
        """``bridge_bar_delta`` is the bar spacing on a continuous grid (trails then end
        at the newest hole wider than ``BAR_EVAL_CARRY_MAX_GAP_BARS`` bars), ``None`` otherwise."""
        instruments = tuple(sorted(all_bars))
        # utc=True: instants, not wall-clock strings -- equal instants in different fixed
        # offsets are one timestamp, exactly as the per-timestamp path's datetime
        # comparison treats them.
        # as_unit("ns"): asi8 follows the index unit, and limit_ns below is nanoseconds.
        ts_ns = pd.to_datetime(list(timestamps), utc=True).as_unit("ns").asi8
        n_inst, n_ts = len(instruments), len(ts_ns)
        n_max = max(len(all_bars[i]) for i in instruments)
        present, started, positions, trail_len, data = cls._allocate_grids(n_inst, n_ts, n_max)
        limit_ns = (
            None
            if bridge_bar_delta is None
            else pd.Timedelta(bridge_bar_delta).value * (BAR_EVAL_CARRY_MAX_GAP_BARS + 1)
        )
        for i, inst in enumerate(instruments):
            arrays = bars_to_arrays(all_bars[inst])
            inst_ns = pd.to_datetime(list(arrays.timestamps), utc=True).as_unit("ns").asi8
            present[i], started[i], positions[i], trail_len[i] = _align_instrument_series(
                inst, inst_ns, ts_ns, lookback, limit_ns
            )
            for f, attr in enumerate(_BAR_ARRAY_ATTRS):
                data[f, i, : len(inst_ns)] = getattr(arrays, attr)
        return cls(
            instruments=instruments,
            scored=np.array([i not in reference_instrument_ids for i in instruments]),
            timestamps=tuple(timestamps),
            lookback=lookback,
            present=present,
            started=started,
            positions=positions,
            trail_len=trail_len,
            data=data,
            field_names=REPLAY_FIELDS,
        )

    @classmethod
    def build_from_columnar(
        cls,
        all_bars: Mapping[str, "ColumnarInstrumentBars"],
        spec: ColumnarReplaySpec,
    ) -> "AlphaReplayPanel":
        """Direct columnar builder bypassing ``Bar`` boxing and ``bars_to_arrays``."""
        instruments = tuple(sorted(all_bars))
        ts_ns = (
            spec.timestamps_ns
            if spec.timestamps_ns is not None
            else pd.to_datetime(list(spec.timestamps), utc=True).as_unit("ns").asi8
        )
        n_inst, n_ts = len(instruments), len(ts_ns)
        n_max = max(int(all_bars[i].timestamps_ns.size) for i in instruments)
        present, started, positions, trail_len, data = cls._allocate_grids(n_inst, n_ts, n_max)
        limit_ns = (
            None
            if spec.bridge_bar_delta is None
            else pd.Timedelta(spec.bridge_bar_delta).value * (BAR_EVAL_CARRY_MAX_GAP_BARS + 1)
        )
        for i, inst in enumerate(instruments):
            col = all_bars[inst]
            inst_ns = col.timestamps_ns
            present[i], started[i], positions[i], trail_len[i] = _align_instrument_series(
                inst, inst_ns, ts_ns, spec.lookback, limit_ns
            )
            data[:, i, : inst_ns.size] = col.data
        return cls(
            instruments=instruments,
            scored=np.array([i not in spec.reference_instrument_ids for i in instruments]),
            timestamps=tuple(spec.timestamps),
            lookback=spec.lookback,
            present=present,
            started=started,
            positions=positions,
            trail_len=trail_len,
            data=data,
            field_names=REPLAY_FIELDS,
        )

    def windows(self, timestamp_index: int, rows: np.ndarray) -> np.ndarray:
        """``(n_fields, len(rows), lookback)`` trailing windows ending at the timestamp.

        No lookahead holds only if every row has ``trail_len >= lookback`` at this timestamp.
        """
        end = self.positions[rows, timestamp_index]
        cols = end[:, None] + np.arange(1 - self.lookback, 1)
        return self.data[:, rows[:, None], cols]

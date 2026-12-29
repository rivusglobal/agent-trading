"""Provenance for a signal artifact write: which bars and which evaluator code.

:class:`RecordingBarProvider` records the bars actually served (not a re-read that
could race a refresh); the evaluator code is digested because the Batch image has no
build SHA. Both digests are recorded on the artifact for whoever investigates a divergence.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from rivus.core.infra.numeric_coerce import to_int
from rivus.core.infra.process.state import ProcessCache
from rivus.core.infra.simulation_source import (
    simulation_source_files,
    simulation_source_repo_root,
)
from rivus.core.infra.storage.block_field import require_mapping, stored_list, stored_text
from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.research.analysis.lineage_window import LineageWindow

if TYPE_CHECKING:
    from rivus.core.market_data.bars.provider import BarProvider

#: Meta field holding one entry per ``save_signal_scores`` call, oldest first.
#: The parquet is a cell-wise union of every write, so one top-level stamp can
#: not describe it; the lineage can.
WRITE_LINEAGE_FIELD = "write_lineage"


@dataclass(frozen=True)
class SignalWriteProvenance:
    evaluator_code_sha256: str
    bar_inputs_sha256: str
    bar_inputs_through: str
    bar_inputs_n_instruments: int
    bar_inputs_n_bars: int
    bar_inputs_first: str


class RecordingBarProvider:
    """Delegating bar provider that keeps every distinct bar request it served."""

    def __init__(self, inner: BarProvider) -> None:
        self._inner = inner
        # Keyed by the whole request: FieldStore may ask one instrument for two
        # lookbacks, and both tails were served. Kept as (int64 ns timestamps,
        # 6 x n float64 columns): 56 bytes a bar instead of retaining the Bar
        # objects. ponytail: still O(bars served) memory for the run; stream the
        # digest per request if a 4 GiB eval pod ever feels it.
        self._served: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}

    def get_bars(self, instrument_id: str, lookback: int, frequency: str):
        bars = self._inner.get_bars(instrument_id, lookback, frequency)
        self._served[(instrument_id, frequency, lookback)] = _bar_arrays(bars)
        return bars

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)

    def served(self) -> Mapping[tuple[str, str, int], tuple[np.ndarray, np.ndarray]]:
        return self._served


def _bar_arrays(bars: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    # as_unit("ns"): compared against Timestamp.value (always ns); pandas 3 may
    # infer a coarser unit, and a us-valued asi8 would pass every post-end bar.
    ts = (
        pd.DatetimeIndex([b.timestamp for b in bars]).as_unit("ns").asi8
        if bars
        else np.empty(0, np.int64)
    )
    columns = np.array(
        [
            [b.open for b in bars],
            [b.high for b in bars],
            [b.low for b in bars],
            [b.close for b in bars],
            [b.volume for b in bars],
            [b.trade_count for b in bars],
        ],
        dtype=np.float64,
    ).reshape(6, len(bars))
    return ts, columns


_EVALUATOR_CODE_SHA256: ProcessCache[str, str] = ProcessCache(
    "rivus.core.research.analysis.signal_provenance._EVALUATOR_CODE_SHA256"
)
_EVALUATOR_CODE_KEY = "evaluator"


def evaluator_code_sha256() -> str:
    cached = _EVALUATOR_CODE_SHA256.get(_EVALUATOR_CODE_KEY)
    if cached is not None:
        return cached
    file_port = require_local_file_io()
    digest = hashlib.sha256()
    repo_root = simulation_source_repo_root()
    for path in simulation_source_files(file_port.glob):
        digest.update(path.relative_to(repo_root).as_posix().encode())
        digest.update(hashlib.sha256(file_port.read_bytes(path)).digest())
    _EVALUATOR_CODE_SHA256[_EVALUATOR_CODE_KEY] = digest.hexdigest()
    return _EVALUATOR_CODE_SHA256[_EVALUATOR_CODE_KEY]


def signal_write_provenance(
    provider: RecordingBarProvider, *, end: datetime
) -> SignalWriteProvenance:
    """Digest every served bar with ``timestamp <= end`` (zero bars is a true empty digest).

    ponytail: bars before the warmup window are digested too, so unread history revisions
    report BAR_INPUTS_CHANGED (errs toward "inputs moved"). DATA_CONTEXT field parquets
    are not covered (see DIVERGED_SAME_RECORDED_INPUTS).
    """
    served = provider.served()
    end_ns = pd.Timestamp(end).value
    digest = hashlib.sha256()
    n_bars = 0
    first_ns: Optional[int] = None
    for (instrument_id, frequency, lookback), (ts, all_columns) in sorted(served.items()):
        keep = ts <= end_ns
        columns = all_columns[:, keep]
        kept_ts = ts[keep]
        digest.update(f"{instrument_id}|{frequency}|{lookback}|{kept_ts.size}".encode())
        digest.update(np.ascontiguousarray(kept_ts).tobytes())
        digest.update(np.ascontiguousarray(columns).tobytes())
        n_bars += int(kept_ts.size)
        if kept_ts.size:
            head = int(kept_ts.min())
            first_ns = head if first_ns is None else min(first_ns, head)
    return SignalWriteProvenance(
        evaluator_code_sha256=evaluator_code_sha256(),
        bar_inputs_sha256=digest.hexdigest(),
        bar_inputs_through=pd.Timestamp(end).isoformat(),
        bar_inputs_n_instruments=len({key[0] for key in served}),
        bar_inputs_n_bars=n_bars,
        bar_inputs_first=pd.Timestamp(first_ns, tz="UTC").isoformat()
        if first_ns is not None
        else "",
    )


def lineage_entry(
    provenance: Optional[SignalWriteProvenance],
    *,
    written_at: datetime,
    code_version: Optional[str],
    window: LineageWindow,
) -> dict[str, object]:
    """One write's lineage record. ``provenance=None`` records nulls, never the previous write's."""
    recorded = (
        asdict(provenance)
        if provenance is not None
        else {f.name: None for f in fields(SignalWriteProvenance)}
    )
    return {
        "written_at": written_at.isoformat(),
        "code_version": code_version,
        "evaluated_start": (
            window.evaluated_start.isoformat() if window.evaluated_start is not None else None
        ),
        "evaluated_end": (
            window.evaluated_end.isoformat() if window.evaluated_end is not None else None
        ),
        # THIS write's cross-section (the meta's top-level field is the union).
        "requested_instruments": (
            sorted(str(i) for i in window.requested_instruments)
            if window.requested_instruments is not None
            else None
        ),
        **recorded,
    }


def latest_write_provenance(meta: Mapping[str, object]) -> Optional[SignalWriteProvenance]:
    """The newest write's provenance, or ``None`` when that write recorded none / predates
    lineage."""
    lineage = stored_list(meta.get(WRITE_LINEAGE_FIELD) or [])
    if not lineage:
        return None
    last = require_mapping(lineage[-1], WRITE_LINEAGE_FIELD)
    if last.get("bar_inputs_sha256") is None:
        return None
    return SignalWriteProvenance(
        evaluator_code_sha256=stored_text(last["evaluator_code_sha256"]),
        bar_inputs_sha256=stored_text(last["bar_inputs_sha256"]),
        bar_inputs_through=stored_text(last["bar_inputs_through"]),
        bar_inputs_n_instruments=to_int(last["bar_inputs_n_instruments"]),
        bar_inputs_n_bars=to_int(last["bar_inputs_n_bars"]),
        bar_inputs_first=stored_text(last["bar_inputs_first"]),
    )

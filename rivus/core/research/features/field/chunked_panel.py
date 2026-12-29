"""ChunkedPanel and ChunkedPanels — time-chunked wide panels for sparse multi-instrument runs.

Keeping short-lived contracts in consecutive time chunks (each holding only its live instruments)
avoids materialising a dense ``(timestamps x instruments)`` DataFrame across the entire window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import pandas as pd


@dataclass(frozen=True)
class ChunkedPanel:
    """Consecutive time chunks of one wide panel; an empty frame is a chunk with no rows."""

    chunks: tuple[pd.DataFrame, ...]

    @property
    def n_rows(self) -> int:
        return sum(len(chunk) for chunk in self.chunks)

    @property
    def empty(self) -> bool:
        return self.n_rows == 0

    def columns(self) -> pd.Index:
        """Every instrument that has a value in any chunk."""
        cols = [chunk.columns for chunk in self.chunks if len(chunk)]
        return cols[0].append(cols[1:]).unique() if cols else pd.Index([])

    def negated(self) -> "ChunkedPanel":
        """Sign-flipped chunks without materialising a dense whole-window frame."""
        return ChunkedPanel(tuple(-chunk if len(chunk) else chunk for chunk in self.chunks))

    def index_bounds(self) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        """Earliest and latest timestamp with at least one non-NaN value across chunks."""
        first: pd.Timestamp | None = None
        last: pd.Timestamp | None = None
        for chunk in self.chunks:
            if not len(chunk):
                continue
            row_ok = chunk.notna().any(axis=1)
            if not bool(row_ok.any()):
                continue
            populated = chunk.index[row_ok]
            lo = pd.Timestamp(populated.min())
            hi = pd.Timestamp(populated.max())
            first = lo if first is None or lo < first else first
            last = hi if last is None or hi > last else last
        if first is None or last is None:
            return None
        return first, last

    def evaluated_columns(self, excluded: frozenset[str] = frozenset()) -> list[str]:
        """Columns with at least one non-NaN value across chunks, in first-seen order."""
        seen: dict[str, None] = {}
        for chunk in self.chunks:
            if not len(chunk):
                continue
            has_val = chunk.notna().any(axis=0)
            for col in chunk.columns[has_val]:
                name = str(col)
                if name not in excluded and name not in seen:
                    seen[name] = None
        return list(seen)

    def first_valid_by_column(self) -> dict[str, pd.Timestamp]:
        """Earliest timestamp with a non-NaN value for every column across chunks."""
        earliest: dict[str, pd.Timestamp] = {}
        for chunk in self.chunks:
            if not len(chunk):
                continue
            for col in chunk.columns:
                name = str(col)
                first_idx = chunk[col].first_valid_index()
                if first_idx is None:
                    continue
                ts = pd.Timestamp(first_idx)
                prev = earliest.get(name)
                if prev is None or ts < prev:
                    earliest[name] = ts
        return earliest

    @classmethod
    def concat_panels(cls, *panels: "ChunkedPanel | None") -> "ChunkedPanel":
        """Concatenate consecutive/overlapping panels cleanly without dense materialisation."""
        raw_chunks: list[pd.DataFrame] = []
        for panel in panels:
            if panel is None:
                continue
            for chunk in panel.chunks:
                if len(chunk):
                    raw_chunks.append(chunk)
        if not raw_chunks:
            return cls(())
        ordered = all(
            raw_chunks[i - 1].index.is_monotonic_increasing
            and raw_chunks[i].index.is_monotonic_increasing
            and raw_chunks[i - 1].index[-1] < raw_chunks[i].index[0]
            for i in range(1, len(raw_chunks))
        )
        if ordered and raw_chunks[0].index.is_monotonic_increasing:
            return cls(tuple(raw_chunks))
        tagged = sorted(
            ((chunk.sort_index(kind="stable"), order) for order, chunk in enumerate(raw_chunks)),
            key=lambda item: (item[0].index[0], item[1]),
        )
        merged: list[pd.DataFrame] = []
        group: list[tuple[pd.DataFrame, int]] = []
        group_max: pd.Timestamp | None = None
        for chunk, order in tagged:
            if group and group_max is not None and chunk.index[0] > group_max:
                merged.append(_merge_overlapping_chunks(group))
                group = []
                group_max = None
            group.append((chunk, order))
            end = pd.Timestamp(chunk.index[-1])
            group_max = end if group_max is None or end > group_max else group_max
        if group:
            merged.append(_merge_overlapping_chunks(group))
        return cls(tuple(merged))

    def to_frame(self) -> pd.DataFrame:
        """The dense whole-window frame: only for callers that return or inspect the panel."""
        present = [chunk for chunk in self.chunks if len(chunk)]
        return pd.concat(present).sort_index() if present else pd.DataFrame()


def _merge_overlapping_chunks(group: Sequence[tuple[pd.DataFrame, int]]) -> pd.DataFrame:
    if len(group) == 1:
        chunk = group[0][0]
        return chunk.loc[~chunk.index.duplicated(keep="last")]
    ordered = [chunk for chunk, _ in sorted(group, key=lambda item: item[1])]
    combined = pd.concat(ordered).sort_index(kind="stable")
    return combined.loc[~combined.index.duplicated(keep="last")]


@dataclass(frozen=True)
class ChunkedPanels:
    """The score and close panels of one run, split into the same time chunks."""

    signal: ChunkedPanel
    close: ChunkedPanel

    @classmethod
    def concat(cls, *pairs: "ChunkedPanels") -> "ChunkedPanels":
        """Concatenate consecutive/overlapping panel pairs keeping 1-to-1 chunk alignment."""
        raw: list[tuple[pd.DataFrame, pd.DataFrame]] = []
        for pair in pairs:
            for sig, close in zip(pair.signal.chunks, pair.close.chunks, strict=True):
                if len(sig) or len(close):
                    raw.append((sig, close))
        if not raw:
            return cls(ChunkedPanel(()), ChunkedPanel(()))

        def _bounds(sig: pd.DataFrame, close: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
            lo_parts = [pd.Timestamp(df.index[0]) for df in (sig, close) if len(df)]
            hi_parts = [pd.Timestamp(df.index[-1]) for df in (sig, close) if len(df)]
            return min(lo_parts), max(hi_parts)

        ordered = all(
            (not len(s) or s.index.is_monotonic_increasing)
            and (not len(c) or c.index.is_monotonic_increasing)
            for s, c in raw
        ) and all(_bounds(*raw[i - 1])[1] < _bounds(*raw[i])[0] for i in range(1, len(raw)))
        if ordered:
            return cls(
                ChunkedPanel(tuple(s for s, _ in raw)),
                ChunkedPanel(tuple(c for _, c in raw)),
            )

        tagged = sorted(
            (
                (
                    s.sort_index(kind="stable") if len(s) else s,
                    c.sort_index(kind="stable") if len(c) else c,
                    order,
                )
                for order, (s, c) in enumerate(raw)
            ),
            key=lambda item: (_bounds(item[0], item[1])[0], item[2]),
        )
        sig_out: list[pd.DataFrame] = []
        close_out: list[pd.DataFrame] = []
        group: list[tuple[pd.DataFrame, pd.DataFrame, int]] = []
        group_max: pd.Timestamp | None = None
        for sig, close, order in tagged:
            lo, hi = _bounds(sig, close)
            if group and group_max is not None and lo > group_max:
                s_m, c_m = _merge_overlapping_pair_group(group)
                sig_out.append(s_m)
                close_out.append(c_m)
                group = []
                group_max = None
            group.append((sig, close, order))
            group_max = hi if group_max is None or hi > group_max else group_max
        if group:
            s_m, c_m = _merge_overlapping_pair_group(group)
            sig_out.append(s_m)
            close_out.append(c_m)
        return cls(ChunkedPanel(tuple(sig_out)), ChunkedPanel(tuple(close_out)))


def _merge_overlapping_pair_group(
    group: Sequence[tuple[pd.DataFrame, pd.DataFrame, int]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sig_parts = [(s, order) for s, _, order in group if len(s)]
    close_parts = [(c, order) for _, c, order in group if len(c)]
    sig_merged = _merge_overlapping_chunks(sig_parts) if sig_parts else pd.DataFrame()
    close_merged = _merge_overlapping_chunks(close_parts) if close_parts else pd.DataFrame()
    return sig_merged, close_merged


def forward_block(panel: ChunkedPanel, i: int, horizon: int) -> pd.DataFrame:
    """Chunk ``i``'s rows plus the next ``horizon`` rows from subsequent chunks."""
    parts = [panel.chunks[i]]
    need = horizon
    for later in panel.chunks[i + 1 :]:
        if need <= 0:
            break
        if not len(later):
            continue
        head = later.iloc[:need]
        parts.append(head)
        need -= len(head)
    return pd.concat(parts) if len(parts) > 1 else parts[0]


def backward_block(panel: ChunkedPanel, i: int, lookback: int) -> tuple[pd.DataFrame, int]:
    """Up to ``lookback`` rows immediately preceding chunk ``i``, followed by chunk ``i``.

    Returns ``(combined_frame, prefix_len)`` where ``prefix_len`` is the number of leading
    warmup rows before chunk ``i``.
    """
    if lookback <= 0:
        return panel.chunks[i], 0
    prefix_parts: list[pd.DataFrame] = []
    need = lookback
    for earlier in reversed(panel.chunks[:i]):
        if need <= 0:
            break
        if not len(earlier):
            continue
        tail = earlier.iloc[-need:]
        prefix_parts.append(tail)
        need -= len(tail)
    if not prefix_parts:
        return panel.chunks[i], 0
    prefix_parts.reverse()
    prefix_len = sum(len(part) for part in prefix_parts)
    return pd.concat([*prefix_parts, panel.chunks[i]]), prefix_len

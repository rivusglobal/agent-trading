"""Arrow codec for ``ScoreRow``."""

from typing import List, Sequence

import pyarrow as pa

from rivus.core.trading.recording.codec import RecordingCodec
from rivus.core.trading.recording.timeline_encoder import ensure_utc
from rivus.core.trading.recording.types import InstrumentScore, ScoreRow

INSTRUMENT_SCORE_STRUCT = pa.struct(
    [
        pa.field("instrument_id", pa.string()),
        pa.field("score", pa.float64()),
    ]
)

SCORE_ROW_SCHEMA = pa.schema(
    [
        pa.field("timestamp", pa.timestamp("us", tz="UTC")),
        pa.field("scores", pa.list_(INSTRUMENT_SCORE_STRUCT)),
    ]
)


class ScoreSpillCodec(RecordingCodec[ScoreRow]):
    """One row per bar, scores nested as a list of structs (long triples cost far more).

    Shared by SIGNAL_SCORES and REBALANCE_RANKINGS; the caller supplies ``filename``.
    """

    def __init__(self, filename: str) -> None:
        self._filename = filename

    @property
    def filename(self) -> str:
        return self._filename

    @property
    def schema(self) -> pa.Schema:
        return SCORE_ROW_SCHEMA

    def encode(self, rows: Sequence[ScoreRow]) -> pa.Table:
        timestamps = [ensure_utc(row.timestamp) for row in rows]
        scores = [
            [{"instrument_id": s.instrument_id, "score": s.score} for s in row.scores]
            for row in rows
        ]
        return pa.table(
            {
                "timestamp": pa.array(timestamps, type=pa.timestamp("us", tz="UTC")),
                "scores": pa.array(scores, type=pa.list_(INSTRUMENT_SCORE_STRUCT)),
            },
            schema=SCORE_ROW_SCHEMA,
        )

    def decode(self, table: pa.Table) -> List[ScoreRow]:
        timestamps = table.column("timestamp").to_pylist()
        score_lists = table.column("scores").to_pylist()
        return [
            ScoreRow(
                timestamp=timestamp,
                scores=tuple(
                    InstrumentScore(instrument_id=item["instrument_id"], score=item["score"])
                    for item in items
                ),
            )
            for timestamp, items in zip(timestamps, score_lists, strict=False)
        ]

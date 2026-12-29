"""Publishing the timeline artifact from recorded snapshots.

The published artifact is the four Parquet files of ``BacktestTimeline.to_parquet``,
plus the two order tables when the run asked for them.
Promotion re-encodes them from decoded snapshots: the private spill schema differs
and cannot be copied byte-for-byte.
"""

import logging
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

import pyarrow as pa

from rivus.core.backtesting.bar_snapshot import BarSnapshot
from rivus.core.infra.failures.capture import failure_of
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.trading.recording.buffer_timeline_writer import BufferTimelineWriter
from rivus.core.trading.recording.io import require_recording_io
from rivus.core.trading.recording.recorded_stream import RecordedStream
from rivus.core.trading.recording.timeline_encoder import (
    EQUITY_CURVE_SCHEMA,
    ORDERS_SCHEMA,
    PORTFOLIO_SNAPSHOTS_SCHEMA,
    PROTECTIVE_STOPS_SCHEMA,
    SIGNALS_SCHEMA,
    TRADES_SCHEMA,
    build_equity_curve_table,
    build_orders_table,
    build_portfolio_snapshots_table,
    build_protective_stops_table,
    build_signals_table,
    build_trades_table,
)
from rivus.core.trading.recording.timeline_writer import SnapshotTableBuilder, TimelineWriter

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend

logger = logging.getLogger(__name__)

# The four published files, in the order ``to_parquet`` has always written them.
PUBLISHED_TIMELINE_SPECS: tuple[tuple[str, pa.Schema, SnapshotTableBuilder], ...] = (
    ("equity_curve.parquet", EQUITY_CURVE_SCHEMA, build_equity_curve_table),
    ("signals.parquet", SIGNALS_SCHEMA, build_signals_table),
    ("trades.parquet", TRADES_SCHEMA, build_trades_table),
    (
        "portfolio_snapshots.parquet",
        PORTFOLIO_SNAPSHOTS_SCHEMA,
        build_portfolio_snapshots_table,
    ),
)
ORDER_TABLE_SPECS: tuple[tuple[str, pa.Schema, SnapshotTableBuilder], ...] = (
    ("orders.parquet", ORDERS_SCHEMA, build_orders_table),
    ("protective_stops.parquet", PROTECTIVE_STOPS_SCHEMA, build_protective_stops_table),
)


def chunk_snapshots(
    snapshots: Iterable[BarSnapshot], chunk_rows: int
) -> Iterator[List[BarSnapshot]]:
    """Yield successive fixed-size chunks, holding at most one chunk at a time."""
    if chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be positive, got {chunk_rows}")
    chunk: List[BarSnapshot] = []
    for snapshot in snapshots:
        chunk.append(snapshot)
        if len(chunk) == chunk_rows:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def publish_timeline_writers(
    factories: Sequence[Callable[[], TimelineWriter]],
    chunks: Iterable[Sequence[BarSnapshot]],
) -> None:
    """Feed every chunk to every writer, then close all, then commit all.

    Closing every writer before the first commit leaves only the commit loop as a
    failure window: a failed commit removes every temp and already-committed file,
    but a process crash there can leave a partial set.
    Every writer is aborted even if an earlier abort raises; abort failures are
    attached to the original error as notes, which stays the raised exception.

    Re-promoting over a previous result is not protected (a failure leaves a mix of
    old and missing files); production keys each run uniquely.
    The single row-group writer for ``BacktestTimeline`` and ``promote_timeline``, so
    the two cannot produce different bytes.
    """
    writers: List[TimelineWriter] = []
    try:
        for factory in factories:
            writers.append(factory())
        for chunk in chunks:
            for writer in writers:
                writer.write_chunk(chunk)
        for writer in writers:
            writer.close()
        for writer in writers:
            writer.commit()
    except BaseException as error:
        for writer in writers:
            abort_failure = failure_of(
                "timeline_promoter.abort", writer.abort, project=stored_class_name
            )
            if abort_failure is not None:
                error.add_note(f"timeline writer abort failed: {abort_failure.detail}")
        raise


def promote_timeline(
    timeline: RecordedStream[BarSnapshot],
    directory: Path | str,
    *,
    backend: Optional["StorageBackend"] = None,
    chunk_rows: int,
    order_tables: bool = False,
) -> None:
    """Publish a recorded timeline as the four canonical Parquet files, and the two of
    ``ORDER_TABLE_SPECS`` with ``order_tables``.

    The stream is decoded once, one chunk at a time, so peak memory stays O(chunk).
    Files are committed only after the whole stream is consumed; on failure all temp
    and committed files are removed (caveat: :func:`publish_timeline_writers`).
    """
    total = len(timeline)
    specs = PUBLISHED_TIMELINE_SPECS + (ORDER_TABLE_SPECS if order_tables else ())
    factories: List[Callable[[], TimelineWriter]] = []
    if backend is None:
        directory = Path(directory)
        for filename, schema, build in specs:
            factories.append(
                partial(
                    require_recording_io().open_timeline_writer, schema, build, directory / filename
                )
            )
    else:
        for filename, schema, build in specs:
            factories.append(
                partial(
                    BufferTimelineWriter,
                    schema,
                    build,
                    backend,
                    f"{directory}/{filename}",
                )
            )
    publish_timeline_writers(factories, chunk_snapshots(timeline, chunk_rows))

    logger.info(
        "timeline_promoted",
        extra={"destination": str(directory), "bars": total},
    )

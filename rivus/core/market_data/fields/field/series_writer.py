"""Write one field series file: read what is there, derive the new frame, rename it into place.

A canonical series also has an identity in the coverage ledger (content digest, rows, last
stamp). The writer records it around the rename and refuses to write over a file that is not the
recorded one (:class:`FieldSeriesDivergedError`); a reader compares with
:func:`series_file_state`.

The canonical series lives on a share replicas mount over the network, so file locks are not
relied on. One TTL claim per series (``fetch_claim``, keyed ``<field>:<instrument>``) serializes
the whole read-derive-rename section across processes, so a peer's rows are read before they can
be overwritten. A store private to one process (scratch cache, per-run event root) skips the claim.

The identity is also compare-and-set, so a writer that stalls past the claim TTL cannot write over
a successor. Before its pending record it names its temp file by the file's content; a writer that
finds a pending record renames that file into place first (the writer died, or stalled), derives
from it, and the stalled writer then has nothing left to rename. The stalled writer renames only
while the identity is still its own pending one: a successor whose directory listing missed the
staged file (NFS close-to-open consistency) has moved the identity on, and the stalled write then
fails as contention instead of landing on top of it.
"""

from __future__ import annotations

import glob
import hashlib
import io
import logging
import os
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pandas as pd

from rivus.core.contracts.constant import FeedId
from rivus.core.contracts.feed_delays import check_feed_delay_seconds
from rivus.core.market_data.coverage_ledger import ABSENT_CONTENT, SeriesContent, field_series_key
from rivus.core.market_data.coverage_ledger_hook import require_coverage_ledger
from rivus.core.market_data.fetch.coalescer import (
    ClaimOutcome,
    FetchClaimUnavailableError,
    fetch_claim,
)
from rivus.core.market_data.fields.constant import (
    FIELD_PARQUET_TIMESTAMP_COL,
    FIELD_SERIES_CLAIM_MAX_WAIT_SECONDS,
    FIELD_SERIES_CLAIM_PK,
    FIELD_SERIES_CLAIM_POLL_SECONDS,
    FIELD_SERIES_TEMP_MAX_AGE_SECONDS,
)
from rivus.core.market_data.fields.field.errors import (
    FieldSeriesDivergedError,
    FieldSeriesWriteContentionError,
)
from rivus.core.market_data.local_file_io import require_local_file_io

logger = logging.getLogger(__name__)

DeriveFrame = Callable[["pd.DataFrame | None"], "pd.DataFrame | None"]


def read_series_frame_bytes(body: bytes) -> pd.DataFrame:
    """Parquet bytes as a UTC-stamped, oldest-first frame (same normalization as
    :func:`read_series_frame`, without touching the filesystem)."""
    frame = pd.read_parquet(io.BytesIO(body))
    stamps = pd.to_datetime(frame[FIELD_PARQUET_TIMESTAMP_COL], utc=True)
    return frame.assign(**{FIELD_PARQUET_TIMESTAMP_COL: stamps}).sort_values(
        FIELD_PARQUET_TIMESTAMP_COL
    )


def read_series_frame(path: Path) -> pd.DataFrame | None:
    """The series file as a UTC-stamped, oldest-first frame; ``None`` when absent."""
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    stamps = pd.to_datetime(frame[FIELD_PARQUET_TIMESTAMP_COL], utc=True)
    return frame.assign(**{FIELD_PARQUET_TIMESTAMP_COL: stamps}).sort_values(
        FIELD_PARQUET_TIMESTAMP_COL
    )


def series_content_sha256(frame: pd.DataFrame) -> str:
    """SHA-256 over the column names, dtypes and per-row hashes of a frame as read back.

    ``hash_pandas_object`` sees row values only, so the schema is folded in separately: a column
    renamed or retyped with identical values must not hash the same. The row index is ignored.
    """
    schema = repr([(str(name), str(dtype)) for name, dtype in frame.dtypes.items()])
    digest = hashlib.sha256(schema.encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def series_file_state(frame: pd.DataFrame | None) -> str:
    """What :class:`SeriesContent.accepted` is compared with."""
    return ABSENT_CONTENT if frame is None else series_content_sha256(frame)


def series_matches(content: SeriesContent, frame: pd.DataFrame | None) -> bool:
    """Whether ``frame`` is the file ``content`` describes.

    An identity with no digest (carried from a series head written before heads held one) is
    compared on rows and last stamp only, until the series' next write records its digest.
    """
    if content.accepted:
        return series_file_state(frame) in content.accepted
    return (
        frame is not None
        and len(frame) == content.rows
        and frame[FIELD_PARQUET_TIMESTAMP_COL].iloc[-1].to_pydatetime() == content.last_ts
    )


def describe_series_frame(frame: pd.DataFrame | None) -> str:
    """What is on disk: ``file absent``, or the file's rows and last stamp.

    Lets one log line tell a missing file (share not mounted or wrong root) from a damaged
    or replaced one.
    """
    if frame is None:
        return "file absent"
    if frame.empty:
        return "file rows=0"
    last = frame[FIELD_PARQUET_TIMESTAMP_COL].iloc[-1].to_pydatetime().isoformat()
    return f"file rows={len(frame)}, last={last}"


def series_content_of(frame: pd.DataFrame) -> SeriesContent:
    """The identity of a file read back as ``frame`` (non-empty)."""
    return SeriesContent(
        (series_content_sha256(frame),),
        len(frame),
        frame[FIELD_PARQUET_TIMESTAMP_COL].iloc[-1].to_pydatetime(),
    )


@contextmanager
def _staged_file(path: Path, frame: pd.DataFrame) -> Iterator[Path]:
    """``frame`` written to a temp file beside ``path``, removed unless the caller renamed it."""
    file_io = require_local_file_io()
    file_io.make_parent_dir(path)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        frame.to_parquet(tmp, index=False)
        yield tmp
    finally:
        file_io.remove_file(tmp)


def write_series_file(path: Path, derive: DeriveFrame) -> bool:
    """Rename ``derive(current frame)`` over ``path``; ``False`` (nothing written) on ``None``.

    No claim is taken and no identity kept: only a store no other process writes may call this.
    """
    combined = derive(read_series_frame(path))
    if combined is None:
        return False
    with _staged_file(path, combined) as tmp:
        tmp.replace(path)
    return True


def stage_series_file_with_delay(source: Path, dest: Path, delay_seconds: int) -> None:
    """Copy a canonical field series parquet to ``dest``, shifting timestamps by ``delay_seconds``.

    Runs on the trusted parent when staging raw event-time field feeds into a sandboxed child's
    scratch cache so observations stamped at event wallclock stay hidden until ``ts + delay``.
    """
    check_feed_delay_seconds(FeedId(str(source)), delay_seconds)
    frame = read_series_frame(source)
    if frame is None:
        raise FileNotFoundError(source)
    staged = (
        frame
        if delay_seconds == 0
        else frame.assign(
            **{
                FIELD_PARQUET_TIMESTAMP_COL: frame[FIELD_PARQUET_TIMESTAMP_COL]
                + pd.Timedelta(seconds=delay_seconds)
            }
        )
    )
    with _staged_file(dest, staged) as tmp:
        tmp.replace(dest)


def remove_series_file(path: Path) -> bool:
    """Remove ``path`` if present; ``True`` when a file was removed.

    No claim is taken and no identity kept: only a store no other process writes may call this.
    """
    existed = path.exists()
    if existed:
        require_local_file_io().remove_file(path)
    return existed


def _staged_tag(digest: str) -> str:
    """The part of a staged file's name that says what it holds."""
    return f".{digest[:32]}."


def _finish_pending_write(path: Path, digest: str) -> None:
    """Rename into place the file a pending write staged and has not renamed."""
    pattern = f"{glob.escape(path.name)}{_staged_tag(digest)}*.tmp"
    file_port = require_local_file_io()
    for staged in file_port.glob(path.parent, pattern):
        if file_port.rename_if_present(staged, path):
            logger.info("field_series_rolled_forward", extra={"path": str(path)})


def sweep_orphan_series_temp_files(root: Path, now: float) -> tuple[Path, ...]:
    """Delete the series temp files under ``root`` older than ``FIELD_SERIES_TEMP_MAX_AGE_SECONDS``
    at ``now`` (epoch seconds), keeping every file a pending write still has to rename.

    Returns the deleted paths.
    """
    contents = require_coverage_ledger().all_content().values()
    pending = [_staged_tag(c.accepted[1]) for c in contents if len(c.accepted) == 2]
    file_port = require_local_file_io()
    deleted = []
    for tmp in file_port.glob(root, "*/*.parquet.*.tmp"):
        modified = file_port.modified_at(tmp)
        if modified is None or now - modified <= FIELD_SERIES_TEMP_MAX_AGE_SECONDS:
            continue
        if any(tag in tmp.name for tag in pending):
            continue
        file_port.remove_file(tmp)
        deleted.append(tmp)
        logger.info("field_series_orphan_temp_deleted", extra={"path": str(tmp)})
    return tuple(deleted)


def _write_identified(path: Path, field_name: str, instrument_id: str, derive: DeriveFrame) -> bool:
    """:func:`write_series_file` against the series' ledger identity. The caller holds the claim."""
    started = time.monotonic()
    ledger = require_coverage_ledger()
    series_key = field_series_key(field_name, instrument_id)
    held = ledger.content_of((series_key,)).get(series_key)
    if held is not None and len(held.accepted) == 2:
        _finish_pending_write(path, held.accepted[1])
    frame = read_series_frame(path)
    if held is not None and not series_matches(held, frame):
        raise FieldSeriesDivergedError(field_name, instrument_id, describe_series_frame(frame))
    combined = derive(frame)
    if combined is None:
        return False
    with _staged_file(path, combined) as tmp:
        # Hashed from the file as a later reader will see it, not from ``combined``.
        written = series_content_of(read_series_frame(tmp))
        name = f"{path.name}{_staged_tag(written.accepted[0])}{uuid.uuid4().hex}.tmp"
        staged = tmp.replace(path.with_name(name))
    try:
        pending = replace(written, accepted=(series_file_state(frame), *written.accepted))
        if not ledger.swap_content(series_key, held, pending):
            raise FieldSeriesWriteContentionError(
                field_name, instrument_id, time.monotonic() - started
            )
        if ledger.content_of((series_key,)).get(series_key) == pending:
            require_local_file_io().rename_if_present(staged, path)
        elif staged.exists():
            # A successor moved the identity on without this file: it wrote from the old state.
            raise FieldSeriesWriteContentionError(
                field_name, instrument_id, time.monotonic() - started
            )
    finally:
        require_local_file_io().remove_file(staged)
    # Fails only when a successor has already moved on from this file, which it kept.
    ledger.swap_content(series_key, pending, written)
    return True


def _remove_identified(path: Path, field_name: str, instrument_id: str) -> bool:
    """Remove ``path`` and drop its ledger identity under the series claim."""
    ledger = require_coverage_ledger()
    series_key = field_series_key(field_name, instrument_id)
    held = ledger.content_of((series_key,)).get(series_key)
    if held is not None and len(held.accepted) == 2:
        _finish_pending_write(path, held.accepted[1])
    frame = read_series_frame(path)
    if held is not None and not series_matches(held, frame):
        raise FieldSeriesDivergedError(field_name, instrument_id, describe_series_frame(frame))
    existed = path.exists()
    if existed:
        require_local_file_io().remove_file(path)
    if held is not None:
        ledger.forget_content(series_key)
    return existed


def remove_series_under_claim(path: Path, field_name: str, instrument_id: str) -> bool:
    """Remove ``path`` under the series' claim and forget its ledger identity.

    Operator rebuild only. Waits for the claim like :func:`write_series_under_claim` and raises
    :class:`FieldSeriesDivergedError` if the file on disk does not match its ledger identity.
    """
    sort_key = f"{field_name}:{instrument_id}"
    started = time.monotonic()
    while True:
        with fetch_claim(FIELD_SERIES_CLAIM_PK, sort_key) as outcome:
            if outcome is ClaimOutcome.ACQUIRED:
                return _remove_identified(path, field_name, instrument_id)
            if outcome is ClaimOutcome.STORE_UNREACHABLE:
                raise FetchClaimUnavailableError(
                    FIELD_SERIES_CLAIM_PK, sort_key, "the claim store did not answer"
                )
        waited = time.monotonic() - started
        if waited >= FIELD_SERIES_CLAIM_MAX_WAIT_SECONDS:
            raise FieldSeriesWriteContentionError(field_name, instrument_id, waited)
        require_local_file_io().sleep(FIELD_SERIES_CLAIM_POLL_SECONDS)


def write_series_under_claim(
    path: Path, field_name: str, instrument_id: str, derive: DeriveFrame
) -> bool:
    """Write under the series' claim and ledger identity; the shared canonical root's form.

    A held claim is polled for up to ``FIELD_SERIES_CLAIM_MAX_WAIT_SECONDS``, then
    :class:`FieldSeriesWriteContentionError` (retryable, nothing written). A claim store that does
    not answer raises :class:`FetchClaimUnavailableError` at once.
    """
    sort_key = f"{field_name}:{instrument_id}"
    started = time.monotonic()
    while True:
        with fetch_claim(FIELD_SERIES_CLAIM_PK, sort_key) as outcome:
            if outcome is ClaimOutcome.ACQUIRED:
                return _write_identified(path, field_name, instrument_id, derive)
            if outcome is ClaimOutcome.STORE_UNREACHABLE:
                raise FetchClaimUnavailableError(
                    FIELD_SERIES_CLAIM_PK, sort_key, "the claim store did not answer"
                )
        waited = time.monotonic() - started
        if waited >= FIELD_SERIES_CLAIM_MAX_WAIT_SECONDS:
            raise FieldSeriesWriteContentionError(field_name, instrument_id, waited)
        require_local_file_io().sleep(FIELD_SERIES_CLAIM_POLL_SECONDS)

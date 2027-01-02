"""Timestamp-convention versioning for bar artifacts.

Canonical bar timestamps flipped from bucket-END to bucket-START (see
``rivus.core.market_data.bars.bar_builder``). Artifacts written under the
old convention are end-labeled; artifacts written under the new convention are
start-labeled. The convention is part of the artifact itself: a writer stamps it into the
Parquet/Feather schema key-value metadata in the same bytes as the rows
(:func:`stamped_feather_bytes`, :func:`stamped_parquet_bytes`), so the data and its
convention are one atomic object and cannot be separated, copied apart or left behind.
A reader asks the bytes (:func:`read_convention`); an artifact without the current
convention is refused.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS
from rivus.core.market_data.clients.constant import SESSION_DATED_FREQUENCIES
from rivus.core.market_data.constant import ET_MIDNIGHT_ZONE

if TYPE_CHECKING:
    import pandas as pd
    import pyarrow as pa

    from rivus.core.market_data.client import Bar as MarketDataBar
    from rivus.core.research.features.bar.grid import BarGrid

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MICROSECOND = timedelta(microseconds=1)
_INTRADAY_ALIGNMENT_MICROS: dict[str, int] = {
    **{
        freq.value: int(delta // _MICROSECOND)
        for freq, delta in FREQUENCY_DELTAS.items()
        if freq.value not in SESSION_DATED_FREQUENCIES
    },
    "2m": 2 * 60 * 1_000_000,
    "10m": 10 * 60 * 1_000_000,
}

#: The current convention version. ``"1"`` is the start-aligned convention.
BAR_TIMESTAMP_CONVENTION_VERSION = "start-aligned-1"

#: The schema key-value metadata key that carries an artifact's convention.
CONVENTION_METADATA_KEY = b"rivus.bar_timestamp_convention"

#: The schema key-value metadata key that carries the coverage-ledger epoch a shard was written in.
#: A shard whose epoch differs from its series pin's epoch is stale (written before a basis
#: break) and is read as absent. A shard with no stamp predates epochs and belongs to epoch 0.
SERIES_EPOCH_METADATA_KEY = b"rivus.series_epoch"

#: Instrument-name prefixes whose venue trades every calendar day. On a 24/7 venue the
#: session proof below cannot speak — every timestamp is on-grid, so it would pass
#: end-labeled data as readily as start-labeled data.
#:
#: Lives here, beside the proof whose applicability it decides: the one-time verify-or-reseed
#: operation (``rivus.entry.jobs.market_data.bar_convention_verify``) gates on it.
CONTINUOUS_VENUE_INSTRUMENT_PREFIXES: tuple[str, ...] = (
    "okx_",
    "binance_",
    "coinbase_",
    "bybit_",
)


def is_continuous_venue_artifact(name: str) -> bool:
    """True when an artifact's file/key name identifies a 24/7 venue."""
    return name.rsplit("/", 1)[-1].startswith(CONTINUOUS_VENUE_INSTRUMENT_PREFIXES)


def timestamps_are_start_aligned_sessions(data: bytes, suffix: str, grid: "BarGrid") -> bool:
    """Mechanical start-alignment proof for a calendar-bound daily bar artifact.

    A start-labeled daily bar is stamped at UTC midnight of its own trading
    session. An end-labeled one is stamped one day later, so Friday's session
    lands on Saturday — never a session on any exchange calendar. Requiring
    EVERY timestamp to be a real session's UTC midnight is therefore the first
    half of a mechanical proof, with no appeal to write times or heuristics,
    and — decisively — without reading a single byte the caller does not
    already have.

    It is only half, because on its own it is bypassable. Tuesday, Wednesday
    and Thursday are each a session AND each one day after a session, so a
    shard holding only those three rows lands entirely on sessions whether it
    is start-labeled or an end-labeled Monday-to-Wednesday. Landing on sessions
    is evidence only where the alternative would NOT have. So the second half
    requires the shard to actually carry that evidence: at least one timestamp
    whose preceding day is not a session, which no end-labeled series could
    produce there. Dense monthly shards satisfy it on their first Monday; a
    sparse shard that cannot is genuinely ambiguous and returns False, to be
    refused or quarantined rather than stamped on a coin flip.

    Known and accepted residual: this proves alignment against the END-labeling
    convention the repo flipped away from, which offsets by one CALENDAR day.
    A series offset by a whole SESSION index instead — every bar carrying the
    next real session's date, as an off-by-one join would produce — is
    structurally indistinguishable from correct start-aligned data: same
    session-contiguous gap pattern, every row a real session, Monday still
    preceded by Sunday. No timestamp-only test can separate those two, this one
    included, so it does not claim to. Nothing in this repo is known to produce
    a session-index shift; if that changes, the discriminator has to come from
    outside the timestamp column (prices against a second source), not from a
    stronger reading of the same dates.

    ``grid`` must be calendar-bound: :class:`~rivus.core.research.features.bar.grid.BarGrid`
    already refuses a calendar-bound intraday frequency at construction, and on
    a ``CONTINUOUS`` 24/7 calendar every timestamp is on-grid, so the proof
    would pass end-labeled data as readily as start-labeled data. Callers gate
    on that before asking.

    Lives here, next to the marker it licenses, rather than in its consumer, the one-time
    verify-or-reseed job (``rivus.application.market_data.bars.convention_verify``), so a
    second copy of the proof cannot disagree with it about the same bytes.

    ``BarGrid`` is imported only under ``TYPE_CHECKING`` and taken as a
    parameter: this module sits under ``v3/data`` and its consumer under
    ``v3/features``, so a real module-level import would invert that direction.
    """
    import io

    import pandas as pd

    frame = (
        pd.read_parquet(io.BytesIO(data), engine="pyarrow")
        if suffix == ".parquet"
        else pd.read_feather(io.BytesIO(data))
    )
    if "timestamp" not in frame.columns:
        return False
    stamps = pd.to_datetime(frame["timestamp"], utc=True)
    if stamps.empty:
        return False
    # Ranged from one day BEFORE the earliest timestamp so the ambiguity test
    # below can ask about each timestamp's preceding day without that day
    # falling outside the window and reading as "not a session" for free.
    earliest = stamps.min().to_pydatetime()
    sessions = set(grid.points_in_range(earliest - timedelta(days=1), stamps.max().to_pydatetime()))
    moments = [stamp.to_pydatetime() for stamp in stamps]
    if not all(moment in sessions for moment in moments):
        return False
    return any(moment - timedelta(days=1) not in sessions for moment in moments)


class DailyStampClass(StrEnum):
    """What a daily shard's ``timestamp`` column actually holds, marker aside."""

    CLEAN = "clean"  # every stamp is UTC midnight (the start-aligned daily convention)
    ET_MIDNIGHT = "et_midnight"  # every stamp is US-Eastern midnight (legacy yfinance stamping)
    MIXED = "mixed"  # both kinds present and nothing else
    UNRECOGNIZED = "unrecognized"  # any other time of day, or no/empty timestamp column


def classify_stamps(stamps: "pd.Series") -> DailyStampClass:
    """Classify tz-aware ``stamps`` by time of day (see :func:`classify_daily_stamps`)."""
    if stamps.empty:
        return DailyStampClass.UNRECOGNIZED
    utc_midnight = stamps == stamps.dt.normalize()
    local = stamps.dt.tz_convert(ET_MIDNIGHT_ZONE)
    et_midnight = local == local.dt.normalize()
    if not (utc_midnight | et_midnight).all():
        return DailyStampClass.UNRECOGNIZED
    if utc_midnight.all():
        return DailyStampClass.CLEAN
    if et_midnight.all():
        return DailyStampClass.ET_MIDNIGHT
    return DailyStampClass.MIXED


def classify_daily_stamps(data: bytes) -> DailyStampClass:
    """Classify a daily feather shard by its stamps' time of day, ignoring its marker.

    ET midnight is defined by zone conversion, never by a fixed offset: it is
    05:00Z in winter and 04:00Z in summer, and one shard spans both. This is a
    time-of-day test only; whether each date is a real session is
    :func:`timestamps_are_start_aligned_sessions`'s job.
    """
    import io

    import pandas as pd
    import pyarrow as pa

    try:
        frame = pd.read_feather(io.BytesIO(data))
    except pa.ArrowException:
        # An undecodable shard is a finding to report, not a reason to abort a scan.
        return DailyStampClass.UNRECOGNIZED
    if "timestamp" not in frame.columns:
        return DailyStampClass.UNRECOGNIZED
    return classify_stamps(pd.to_datetime(frame["timestamp"], utc=True))


def stamped_feather_bytes(
    frame: "pd.DataFrame",
    convention: str = BAR_TIMESTAMP_CONVENTION_VERSION,
    epoch: Optional[int] = None,
) -> bytes:
    """Feather bytes of ``frame`` with ``convention`` (and ``epoch``, when given) in the schema
    metadata (atomic with rows)."""
    import io

    import pyarrow.feather as pa_feather

    buf = io.BytesIO()
    pa_feather.write_feather(_stamped_table(frame, convention, epoch), buf)
    return buf.getvalue()


def stamped_feather_table_bytes(
    table: "pa.Table",
    convention: str = BAR_TIMESTAMP_CONVENTION_VERSION,
    epoch: Optional[int] = None,
) -> bytes:
    """Feather bytes of an Arrow ``table`` with ``convention`` (and ``epoch``) schema metadata."""
    import io

    import pyarrow.feather as pa_feather

    buf = io.BytesIO()
    pa_feather.write_feather(_stamp_table_metadata(table, convention, epoch), buf)
    return buf.getvalue()


def stamped_parquet_bytes(
    frame: "pd.DataFrame", convention: str = BAR_TIMESTAMP_CONVENTION_VERSION
) -> bytes:
    """Parquet bytes of ``frame`` with ``convention`` in the schema metadata (atomic with rows)."""
    import io

    import pyarrow.parquet as pq

    buf = io.BytesIO()
    pq.write_table(_stamped_table(frame, convention, None), buf)
    return buf.getvalue()


def parquet_bytes_like(frame: "pd.DataFrame", like: bytes) -> bytes:
    """Parquet bytes of ``frame`` carrying the convention ``like`` (parquet bytes) carries, and
    none when ``like`` carries none: a rewrite of an artifact never changes what it vouches for."""
    convention = read_convention(like, ".parquet")
    if convention is None:
        import io

        buf = io.BytesIO()
        frame.to_parquet(buf, engine="pyarrow", index=False)
        return buf.getvalue()
    return stamped_parquet_bytes(frame, convention)


def _stamp_table_metadata(table: "pa.Table", convention: str, epoch: Optional[int]) -> "pa.Table":
    stamps = {CONVENTION_METADATA_KEY: convention.encode("utf-8")}
    if epoch is not None:
        stamps[SERIES_EPOCH_METADATA_KEY] = str(epoch).encode("utf-8")
    return table.replace_schema_metadata({**(table.schema.metadata or {}), **stamps})


def _stamped_table(frame: "pd.DataFrame", convention: str, epoch: Optional[int]) -> "pa.Table":
    import pyarrow as pa

    return _stamp_table_metadata(
        pa.Table.from_pandas(frame, preserve_index=False), convention, epoch
    )


def read_convention(data: bytes, suffix: str) -> Optional[str]:
    """The convention stamped in an artifact's schema metadata, or ``None`` for one that was
    never stamped. ``suffix`` is ``.feather`` or ``.parquet``. Reads the schema/footer only,
    never the rows. Undecodable bytes raise."""
    import pyarrow as pa

    return _convention_of(pa.BufferReader(data), suffix)


def read_convention_file(path: Path) -> Optional[str]:
    """:func:`read_convention` of the local file at ``path`` (memory-mapped, footer only)."""
    import pyarrow as pa

    return _convention_of(pa.memory_map(str(path)), path.suffix)


def read_series_epoch(data: bytes) -> int:
    """The ledger epoch stamped in a feather shard's schema metadata; 0 for a shard written before
    epochs existed. Reads the schema only, never the rows."""
    import pyarrow as pa

    return _epoch_of(pa.BufferReader(data))


def read_series_epoch_file(path: Path) -> int:
    """:func:`read_series_epoch` of the local feather file at ``path`` (memory-mapped)."""
    import pyarrow as pa

    return _epoch_of(pa.memory_map(str(path)))


def read_schema_convention(schema: "pa.Schema") -> Optional[str]:
    """The convention stamped in an already-loaded Arrow schema's metadata, or ``None``."""
    return _convention_from_metadata(schema.metadata or {})


def read_schema_series_epoch(schema: "pa.Schema") -> int:
    """The ledger epoch stamped in an already-loaded Arrow schema's metadata; 0 if unstamped."""
    return _epoch_from_metadata(schema.metadata or {})


def _epoch_from_metadata(metadata: dict[bytes, bytes]) -> int:
    value = metadata.get(SERIES_EPOCH_METADATA_KEY)
    return int(value.decode("utf-8")) if value else 0


def _convention_from_metadata(metadata: dict[bytes, bytes]) -> Optional[str]:
    value = metadata.get(CONVENTION_METADATA_KEY)
    return value.decode("utf-8").strip() if value else None


def _epoch_of(opened: "pa.NativeFile") -> int:
    return _epoch_from_metadata(_schema_metadata(opened, ".feather"))


def _convention_of(opened: "pa.NativeFile", suffix: str) -> Optional[str]:
    return _convention_from_metadata(_schema_metadata(opened, suffix))


def _schema_metadata(opened: "pa.NativeFile", suffix: str) -> dict[bytes, bytes]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if suffix == ".parquet":
        return pq.read_schema(opened).metadata or {}
    if suffix == ".feather":
        return pa.ipc.open_file(opened).schema.metadata or {}
    raise ValueError(f"no schema metadata in a {suffix!r} artifact")


class BarTimestampConventionError(ValueError):
    """Raised when an artifact's bar-timestamp-convention marker is missing or stale."""


class BarEpochAlignmentError(BarTimestampConventionError):
    """Raised when an intraday bar timestamp is not epoch-aligned to its bar frequency."""

    def __init__(
        self,
        instrument_id: str,
        frequency: str,
        timestamp: datetime,
        expected_bucket_start: datetime | None,
    ) -> None:
        self.instrument_id = instrument_id
        self.frequency = frequency
        self.timestamp = timestamp
        self.expected_bucket_start = expected_bucket_start
        if expected_bucket_start is None:
            detail = (
                f"intraday bar timestamp is not timezone-aware: "
                f"instrument_id={instrument_id!r} frequency={frequency!r} "
                f"timestamp={timestamp.isoformat()}"
            )
        else:
            detail = (
                f"intraday bar timestamp is not epoch-aligned to its frequency: "
                f"instrument_id={instrument_id!r} frequency={frequency!r} "
                f"timestamp={timestamp.isoformat()} "
                f"expected_bucket_start={expected_bucket_start.isoformat()}"
            )
        super().__init__(detail)


def find_misaligned_bar(
    bars: Sequence[MarketDataBar], instrument_id: str, frequency: str
) -> BarEpochAlignmentError | None:
    """Return the first intraday bar not aligned to the UTC epoch grid, or ``None``.

    Session-dated (``1d``, ``1w``) and calendar-period frequencies (e.g. ``1mo``) are outside
    the fixed-duration epoch grid and return ``None``.
    """
    if frequency in SESSION_DATED_FREQUENCIES:
        return None
    step_us = _INTRADAY_ALIGNMENT_MICROS.get(frequency)
    if step_us is None:
        return None
    for bar in bars:
        ts = bar.timestamp
        if ts.tzinfo is None or ts.utcoffset() is None:
            return BarEpochAlignmentError(instrument_id, frequency, ts, None)
        ts_utc = ts if ts.tzinfo is timezone.utc else ts.astimezone(timezone.utc)
        delta_td = ts_utc - _EPOCH_UTC
        total_us = (delta_td.days * 86_400 + delta_td.seconds) * 1_000_000 + delta_td.microseconds
        if total_us % step_us != 0:
            aligned_start = _EPOCH_UTC + timedelta(microseconds=(total_us // step_us) * step_us)
            return BarEpochAlignmentError(instrument_id, frequency, ts_utc, aligned_start)
    return None


def ensure_bars_epoch_aligned(
    bars: Sequence[MarketDataBar], instrument_id: str, frequency: str
) -> None:
    """Raise :class:`BarEpochAlignmentError` if any intraday bar is off the UTC epoch grid."""
    error = find_misaligned_bar(bars, instrument_id, frequency)
    if error is not None:
        raise error


class StampSide(StrEnum):
    """Which side of a write-back merge carried the unclean stamps."""

    EXISTING = "existing"  # the shard already in the store
    INCOMING = "incoming"  # the rows being merged into it


class BarShardStampClassError(BarTimestampConventionError):
    """A daily/weekly shard merge was refused because stamps are not all UTC midnight.

    The ``start-aligned-1`` marker only says the shard is start-labeled; it does not
    say its daily stamps are UTC midnight. Merging ET-midnight rows with UTC-midnight
    rows leaves two rows per session, still certified clean. Remediate with the
    ``bar_convention_verify`` job (it moves such a shard aside) and re-fetch.
    """

    def __init__(self, shard_key: str, side: StampSide, stamp_class: DailyStampClass) -> None:
        self.shard_key = shard_key
        self.side = side
        self.stamp_class = stamp_class
        super().__init__(
            f"refusing to merge into {shard_key}: {side.value} stamps are "
            f"{stamp_class.value}, not {DailyStampClass.CLEAN.value} (UTC midnight). "
            "Move ET-midnight shards aside with the bar_convention_verify job and re-fetch."
        )


def ensure_stamps_clean(shard_key: str, side: StampSide, stamp_class: DailyStampClass) -> None:
    """Raise :class:`BarShardStampClassError` unless ``stamp_class`` is CLEAN."""
    if stamp_class is not DailyStampClass.CLEAN:
        raise BarShardStampClassError(shard_key, side, stamp_class)


def marker_is_current(version: Optional[str]) -> bool:
    """True when ``version`` is the current start-aligned convention marker.

    The one predicate behind :func:`ensure_marker_matches` and
    :func:`ensure_marker_present_and_matches`, so a caller that must decide
    without raising — the convention read-side rollout gate in
    ``bar_provider.HistoricalBarProvider.get_bars``, which warns instead of
    raising while the gate is off — asks exactly the question the raising
    helpers ask, never a second hand-synced copy of it.
    """
    return version == BAR_TIMESTAMP_CONVENTION_VERSION


def ensure_marker_matches(version: Optional[str], artifact: str) -> None:
    """Fail loud when an artifact's convention marker is missing or stale.

    ``None`` (unversioned) and any version other than the current one mean the
    artifact may be end-labeled (legacy provenance) — refuse to read it
    silently mixed with start-labeled data.
    """
    if not marker_is_current(version):
        raise BarTimestampConventionError(
            f"{artifact} carries bar timestamp convention {version!r}; expected "
            f"{BAR_TIMESTAMP_CONVENTION_VERSION!r} (start-aligned). "
            "Old end-labeled artifacts must "
            "not be read alongside new start-labeled data."
        )


def ensure_marker_present_and_matches(version: Optional[str], artifact: str) -> None:
    """Fail loud unless ``artifact`` carries the current convention marker.

    ``version`` is ``None`` when no marker exists at all (as opposed to
    ``ensure_marker_matches``'s "present but stale" case).
    """
    if version is None:
        raise BarTimestampConventionError(
            f"{artifact} carries no bar timestamp convention marker; expected "
            f"{BAR_TIMESTAMP_CONVENTION_VERSION!r} (start-aligned). "
            "Old end-labeled artifacts must "
            "not be read alongside new start-labeled data."
        )
    ensure_marker_matches(version, artifact)


def ensure_data_convention(data: bytes, suffix: str, artifact: str) -> None:
    """Fail loud unless ``data`` carries the current convention in its own metadata."""
    ensure_marker_present_and_matches(read_convention(data, suffix), artifact)


def utcnow() -> datetime:
    """Timezone-aware UTC now (for script logs)."""
    return datetime.now(timezone.utc)

"""FieldStore — the single canonical field data plane.

One store, used identically by IC evaluation, backtest, and paper/live. It
serves two kinds of fields behind the same read methods:

- **External fields** — sparse availability-stamped rows persisted as parquet at
  ``${RIVUS_DATA_ROOT}/rivus-database/fields/<field_name>/<safe_instrument>.parquet``
  with columns ``timestamp`` (tz-aware UTC) and ``value`` (float).
- **Built-in BAR fields**
  (``close``/``high``/``low``/``open``/``volume``/``trade_count``) — served from
  existing bar shards through the same
  :class:`~rivus.core.market_data.bars.provider.HistoricalBarProvider`, so
  ``$close`` read here equals the legacy bar path.

Reads are as-of. For an external field each row's ``timestamp`` IS its
availability stamp, so it is visible only if ``timestamp <= asof``. For a
built-in BAR field ``timestamp`` is the interval START, so a bar is visible only
once it has SEALED — ``timestamp + bar_duration <= asof`` — the same end-instant
rule the engine's own bar index applies. The as-of cut lives here in
the store's read path; strategy/family code has no
parameter with which to express lookahead. Per-series timestamps
are kept sorted and queried with :func:`bisect.bisect_right`. Alignment onto a
grid is governed by each field's registered
:class:`~rivus.core.market_data.fields.types.AlignmentPolicy` — never by
the caller. WHICH points that grid has is governed by the
:class:`~rivus.core.research.features.bar.grid.BarGrid` the caller passes to
:meth:`FieldStore.read_aligned`, never by local calendar-day
arithmetic here. ``append`` rejects out-of-order timestamps per series loudly; a
bounded retention config trims only the oldest observations (for live engines).
"""

from __future__ import annotations

import bisect
import hashlib
import logging
import math
import re
from array import array
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Collection, Final, Mapping, Sequence

import pandas as pd

from rivus.core.infra.process.env_hook import read_process_env
from rivus.core.infra.tenancy_partition import encode_user_id_for_pk
from rivus.core.infra.wire_adapter import is_str
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Bar, Frequency
from rivus.core.market_data.bars.provider import BarProvider, HistoricalBarProvider
from rivus.core.market_data.catalog.canonical import canonical_field_instrument_id
from rivus.core.market_data.coverage_ledger import field_series_key
from rivus.core.market_data.coverage_ledger_hook import require_coverage_ledger
from rivus.core.market_data.equity_adjustment_resync import DAILY_FREQUENCY
from rivus.core.market_data.fields.bar_field_venue import require_bar_field_available
from rivus.core.market_data.fields.constant import (
    BAR_FIELD_BACKFILL_HINT,
    BUILTIN_BAR_FIELD_NAMES,
    FIELD_BACKFILL_HINT,
    FIELD_CACHE_ROOT_ENV,
    FIELD_PARQUET_TIMESTAMP_COL,
    FIELD_PARQUET_VALUE_COL,
    FIELDS_DIRNAME,
    MAX_MISSING_SHARE_QUOTE_VOLUME,
    NAN_COVERAGE_CHECKED_BAR_FIELDS,
    QUOTE_VOLUME_BACKFILL_HINT,
    RIVUS_DATABASE_DIRNAME,
    USER_FIELDS_DIRNAME,
)
from rivus.core.market_data.fields.errors import FieldCoverageError, UnknownFieldError
from rivus.core.market_data.fields.field.series_view import (
    BarViews,
    ExternalViews,
    LiveBarViews,
    ProviderBarViews,
    SeriesView,
)
from rivus.core.market_data.fields.field.series_writer import (
    BufferedSeriesMeta,
    DeriveFrame,
    FieldObservationBuffer,
    FlushResult,
    StrictAppendGuard,
    merge_series_columns,
    read_series_frame,
    remove_series_file,
    remove_series_under_claim,
    series_matches,
    write_series_file,
    write_series_under_claim,
)
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.constant import (
    FIELD_READ_STORAGE_NAMES,
    SPLIT_ADJUSTED_FIELD_NAMES,
    SPLIT_MULTIPLIED_FIELD_NAMES,
)
from rivus.core.market_data.fields.node_local_series_root_error import NodeLocalSeriesRootError
from rivus.core.market_data.fields.series_root import series_root_is_shared
from rivus.core.market_data.fields.split_adjustment import (
    SplitFactors,
    asof_bar_day,
    off_share_basis,
    split_factors,
    split_reference_day,
)
from rivus.core.market_data.fields.types import AlignmentPolicy, CarryRoute
from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.market_data.paths import get_rivus_database_dir
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid

if TYPE_CHECKING:
    # Annotation-only: importing at runtime creates a cycle
    # (catalog.field_definition -> fields.__init__ -> field.store -> catalog.field_definition).
    from rivus.core.market_data.catalog.field_definition import FieldDefinition

logger = logging.getLogger(__name__)

_UNSAFE_PATH_CHARS = re.compile(r"[^A-Za-z0-9_\-]")
_SAFE_USER_SEGMENT_RE = re.compile(r"\A[A-Za-z0-9._%|+-]+\Z")
_USER_FIELD_DIR_RE = re.compile(r"\Au_[0-9a-f]{64}\Z")
_MAX_PATH_SEGMENT_BYTES: Final = 255
_RESERVED_USER_NAMES_LOWER: Final = frozenset(
    {"system", "backtest_results", "news_status", "confirm-settlement-sweeper"}
)


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _validate_storage_segment(segment: str, *, label: str) -> str:
    """Ensure ``segment`` is a single safe path component (no traversal, separators, or NUL)."""
    if not is_str(segment):
        raise ValueError(f"{label} must be a non-empty string")
    if not segment or segment != segment.strip():
        raise ValueError(f"{label} must be a non-empty string without surrounding whitespace")
    if segment in (".", "..") or Path(segment).is_absolute():
        raise ValueError(f"{label} is not a safe single path segment: {segment!r}")
    if _has_control_chars(segment) or any(bad in segment for bad in ("/", "\\", "\x00", "..")):
        raise ValueError(f"{label} contains forbidden path characters: {segment!r}")
    if len(segment.encode("utf-8")) > _MAX_PATH_SEGMENT_BYTES:
        raise ValueError(f"{label} exceeds {_MAX_PATH_SEGMENT_BYTES} UTF-8 bytes: {segment!r}")
    return segment


def _safe_instrument(instrument_id: str) -> str:
    """Filesystem-safe slug for an instrument id (mirrors bar_provider._safe_id)."""
    return _UNSAFE_PATH_CHARS.sub("_", instrument_id)


def _grid_delta(grid: str) -> timedelta:
    """Return the timedelta for a grid frequency string (e.g. ``"1h"``).

    Raises :class:`ValueError` for an unknown grid — there is no default grid.
    """
    frequency = Frequency(grid)
    return FREQUENCY_DELTAS[frequency]


def canonical_field_root() -> Path:
    """The canonical field parquet root, ``get_rivus_database_dir()/rivus-database/fields``.

    The one store whose contents the shared field catalog describes:
    only a store rooted here may publish catalog availability.
    """
    return get_rivus_database_dir() / RIVUS_DATABASE_DIRNAME / FIELDS_DIRNAME


def user_fields_base_root() -> Path:
    """Parent directory holding all per-user private field roots."""
    return get_rivus_database_dir() / RIVUS_DATABASE_DIRNAME / USER_FIELDS_DIRNAME


def _validate_encoded_user_segment(encoded: str, *, label: str) -> str:
    if not is_str(encoded) or not encoded or encoded != encoded.strip():
        raise ValueError(f"{label} must be a non-empty string without surrounding whitespace")
    if encoded in (".", "..") or encoded.startswith(".") or encoded.endswith("."):
        raise ValueError(f"{label} is not a safe single path segment: {encoded!r}")
    if _has_control_chars(encoded) or any(bad in encoded for bad in ("/", "\\", "\x00", "..")):
        raise ValueError(f"{label} contains forbidden path characters: {encoded!r}")
    if encoded.lower() in _RESERVED_USER_NAMES_LOWER:
        raise ValueError(f"{label} may not be a reserved partition name: {encoded!r}")
    if len(encoded.encode("utf-8")) > _MAX_PATH_SEGMENT_BYTES:
        raise ValueError(f"{label} exceeds {_MAX_PATH_SEGMENT_BYTES} UTF-8 bytes: {encoded!r}")
    if _SAFE_USER_SEGMENT_RE.fullmatch(encoded) is None:
        raise ValueError(f"{label} is not a safe single path segment: {encoded!r}")
    return encoded


def _user_field_dir_name(encoded_user_id: str) -> str:
    """Strictly lowercase, case-insensitive collision-free tenant directory name."""
    digest = hashlib.sha256(encoded_user_id.encode("utf-8")).hexdigest()
    return f"u_{digest}"


def user_field_root(user_id: str) -> Path:
    """Per-user private field parquet root, ``.../rivus-database/user_fields/u_<sha256>``.

    Strictly validates ``user_id`` as a single safe path segment after
    :func:`encode_user_id_for_pk` so path traversal (``..``, slashes, backslashes, NUL bytes,
    symlinks, overlong names, reserved partition names) fails closed with :class:`ValueError`,
    then derives a lowercase SHA-256 directory name so case-variant tenant IDs (e.g. ``Alice``
    vs ``alice``) never collide on case-insensitive filesystems.
    """
    if not is_str(user_id):
        raise ValueError("user_id must be a non-empty string")
    if not user_id or user_id != user_id.strip():
        raise ValueError("user_id must be a non-empty string without surrounding whitespace")
    if user_id.startswith(".") or user_id.endswith("."):
        raise ValueError(f"user_id may not start or end with '.': {user_id!r}")
    if _has_control_chars(user_id) or any(bad in user_id for bad in ("/", "\\", "\x00", "..")):
        raise ValueError(f"user_id contains forbidden path characters: {user_id!r}")
    if user_id.lower() in _RESERVED_USER_NAMES_LOWER:
        raise ValueError(f"user_id may not be a reserved partition name: {user_id!r}")
    encoded = _validate_encoded_user_segment(
        encode_user_id_for_pk(user_id), label="encoded user_id"
    )
    dir_name = _user_field_dir_name(encoded)
    base = user_fields_base_root()
    if base.is_symlink():
        raise ValueError(f"user_fields base root may not be a symlink: {base}")
    resolved_base = base.resolve()
    target = base / dir_name
    if target.is_symlink():
        raise ValueError(f"user_field_root may not be a symlink: {target}")
    resolved_target = target.resolve()
    if resolved_target != resolved_base / dir_name:
        raise ValueError(f"user_field_root escapes {resolved_base}: {user_id!r}")
    return target


def _is_under_user_fields_root(root: Path) -> bool:
    base = user_fields_base_root()
    resolved_base = base.resolve()
    resolved = root.resolve()
    return (
        resolved == resolved_base
        or resolved.is_relative_to(resolved_base)
        or root == base
        or root.is_relative_to(base)
    )


def _require_single_user_private_root(root: Path, *, label: str) -> Path:
    """Require ``root`` to be an exact direct non-symlink child of ``user_fields_base_root()``."""
    base = user_fields_base_root()
    if base.is_symlink():
        raise ValueError(f"user_fields base root may not be a symlink: {base}")
    resolved_base = base.resolve()
    if root.is_symlink():
        raise ValueError(f"FieldStore {label} may not be a symlink: {root}")
    resolved = root.resolve()
    if resolved == resolved_base:
        raise ValueError(
            f"FieldStore {label} may not mount the shared user_fields parent directory: {root}"
        )
    if resolved.parent != resolved_base or root.parent.resolve() != resolved_base:
        raise ValueError(
            f"FieldStore {label} must be a direct single-user child of {resolved_base}, got {root}"
        )
    segment = root.name
    if _USER_FIELD_DIR_RE.fullmatch(segment) is None:
        raise ValueError(
            f"FieldStore {label} must be produced by user_field_root(), got invalid segment "
            f"{segment!r}"
        )
    if resolved != resolved_base / segment:
        raise ValueError(f"FieldStore {label} resolves outside its single-user directory: {root}")
    return root


def _require_bool_flag(value: object, *, label: str) -> bool:
    if value is True:
        return True
    if value is False:
        return False
    raise TypeError(f"{label} must be a bool")


def _validated_field_dir(base: Path, storage_name: str, *, label: str) -> tuple[Path, Path, str]:
    """Validate ``base`` and ``base / storage_name`` against traversal, symlinks, and escapes."""
    segment = _validate_storage_segment(storage_name, label=f"{label} field storage name")
    if base.is_symlink():
        raise ValueError(f"{label} root may not be a symlink: {base}")
    resolved_base = base.resolve()
    field_dir = base / segment
    if field_dir.is_symlink():
        raise ValueError(f"{label} field directory may not be a symlink: {field_dir}")
    resolved_field_dir = field_dir.resolve()
    if resolved_field_dir != resolved_base / segment:
        raise ValueError(f"{label} field directory {field_dir} escapes {resolved_base}")
    return resolved_base, field_dir, segment


def _validated_series_path_for_read(
    base: Path, storage_name: str, instrument_id: str, *, label: str
) -> Path | None:
    """Verify a read/presence series path, or return ``None`` for an empty ``instrument_id``."""
    resolved_base, field_dir, segment = _validated_field_dir(base, storage_name, label=label)
    if not is_str(instrument_id):
        raise ValueError(f"{label} instrument_id must be a string")
    if _has_control_chars(instrument_id):
        raise ValueError(f"{label} instrument_id contains control characters: {instrument_id!r}")
    canonical_id = canonical_field_instrument_id(instrument_id)
    if not canonical_id.strip():
        return None
    safe_inst = _safe_instrument(canonical_id)
    if not safe_inst:
        return None
    filename = f"{safe_inst}.parquet"
    if len(filename.encode("utf-8")) > _MAX_PATH_SEGMENT_BYTES:
        raise ValueError(f"{label} filename exceeds {_MAX_PATH_SEGMENT_BYTES} bytes: {filename!r}")
    candidate = field_dir / filename
    if candidate.is_symlink():
        raise ValueError(f"{label} series file may not be a symlink: {candidate}")
    resolved_candidate = candidate.resolve()
    if (
        resolved_candidate != resolved_base / segment / filename
        or not resolved_candidate.is_relative_to(resolved_base)
    ):
        raise ValueError(f"{label} series path {candidate} escapes {resolved_base}")
    return candidate


def _validated_series_path(
    base: Path, storage_name: str, instrument_id: str, *, label: str
) -> Path:
    """Build and verify ``<base>/<storage_name>/<safe_instrument>.parquet`` inside ``base``."""
    candidate = _validated_series_path_for_read(base, storage_name, instrument_id, label=label)
    if candidate is None:
        raise ValueError(f"{label} instrument_id produces empty filename: {instrument_id!r}")
    return candidate


def field_store_default_root() -> Path:
    """The root a store built without ``root`` reads and appends under.

    A sandboxed finite-run child names its run-private staged field root through
    ``RIVUS_FIELD_CACHE_ROOT``; every other process resolves the
    canonical root. The ONE place a default root is chosen.
    """
    explicit = (read_process_env(FIELD_CACHE_ROOT_ENV) or "").strip()
    if not explicit:
        return canonical_field_root()
    root = Path(explicit)
    if not root.is_absolute():
        raise ValueError(f"{FIELD_CACHE_ROOT_ENV} must be an absolute path, got {explicit!r}")
    return root


@dataclass(frozen=True)
class FieldStoreLocation:
    """Where a :class:`FieldStore` reads and writes; see its docstring for each field."""

    root: Path | None = None
    event_root: Path | None = None
    event_field_names: frozenset[str] | None = None
    storage_names: Mapping[str, str] | None = None
    private_root: Path | None = None
    allow_private_root: bool = False

    def __post_init__(self) -> None:
        _require_bool_flag(self.allow_private_root, label="FieldStoreLocation.allow_private_root")


def _resolve_validated_roots(
    location: FieldStoreLocation,
    allow_private_root: bool,
) -> tuple[Path, Path | None, Path | None, bool]:
    """Validate and return ``(root, event_root, private_root, effective_allow_private)``."""
    loc_allow = _require_bool_flag(
        location.allow_private_root, label="FieldStoreLocation.allow_private_root"
    )
    arg_allow = _require_bool_flag(allow_private_root, label="FieldStore allow_private_root")
    effective_allow = loc_allow or arg_allow
    root = Path(location.root) if location.root is not None else field_store_default_root()
    if location.private_root is not None and not effective_allow:
        raise ValueError("FieldStore private_root requires explicit allow_private_root=True")
    if _is_under_user_fields_root(root):
        if not effective_allow:
            raise ValueError(
                f"Private user_fields root {root} requires explicit allow_private_root=True"
            )
        _require_single_user_private_root(root, label="root")
    private_root = (
        _require_single_user_private_root(Path(location.private_root), label="private_root")
        if location.private_root is not None
        else None
    )
    event_root = Path(location.event_root) if location.event_root is not None else None
    if event_root is not None and _is_under_user_fields_root(event_root):
        if not effective_allow:
            raise ValueError(
                f"Private user_fields event_root {event_root} requires explicit "
                "allow_private_root=True"
            )
        _require_single_user_private_root(event_root, label="event_root")
    private_roots = {
        p.resolve()
        for p in (root, event_root, private_root)
        if p is not None and _is_under_user_fields_root(p)
    }
    if len(private_roots) > 1:
        raise ValueError(
            "FieldStore may not combine different user_fields tenant directories across "
            "root, event_root, and private_root"
        )
    return root, event_root, private_root, effective_allow


@dataclass(frozen=True)
class FieldSeriesPolicy:
    """How a :class:`FieldStore` serves and retains series; see its docstring for each field."""

    bar_provider: BarProvider | None = None
    live_bars: Mapping[str, Mapping[str, list[Bar]]] | None = None
    retention: int | None = None
    frozen_history: bool = False
    carry_route: CarryRoute | None = None
    interior_hole_fill: Callable[[str], bool] | None = None
    observation_buffer: FieldObservationBuffer | None = None


_DEFAULT_LOCATION = FieldStoreLocation()
_DEFAULT_POLICY = FieldSeriesPolicy()


@dataclass(frozen=True)
class _AlignedReadRequest:
    """Inputs for :meth:`FieldStore._read_aligned` with an explicit share-basis frequency."""

    instrument_id: str
    name: str
    lookback: int
    grid: BarGrid
    asof: datetime
    basis_frequency: str


class FieldStore:
    """Canonical read/append store for fields.

    A write to the canonical root takes the series' claim (:mod:`series_writer`); every other root
    is private to one process (scratch cache, event root, tests) and is written directly.

    Parameters
    ----------
    definitions:
        Every registered :class:`FieldDefinition`, keyed by name. This is the
        registry the store resolves alignment policy from and validates field
        names against. Built-in BAR field definitions must be included.
    location.root:
        Override the CANONICAL field parquet root
        (``.../rivus-database/fields``). Defaults to
        ``get_rivus_database_dir()/rivus-database/fields``. Every durable,
        ingestion-owned external field (``funding_rate``, ``roe``, ``xbrl_roe``,
        ORATS IV, …) resolves here — the stable on-disk path its ingestion job
        writes to and reads from forever.
    location.event_root:
        Optional SECOND root for per-run-ephemeral EVENT fields (the fields named
        in ``event_field_names``). The engine points this at a run-unique uuid4
        subdirectory so gamestate observations appended in-memory during one
        paper-trading session never leak into the next sequential session, while
        the durable external fields above keep resolving to the shared canonical
        ``root``. Required whenever ``event_field_names`` is non-empty; ``None``
        (default) means no field is ephemeral and only ``root`` is ever used.
    location.event_field_names:
        The EXPLICIT allowlist of field names routed to ``event_root`` — the
        per-run-ephemeral fields (gamestate EVENT fields today). Rooting is keyed
        off this explicit set, NOT off a field's ``cadence``: cadence
        (:class:`FieldCadence`) is a *reporting-frequency* concept driving
        alignment policy, whereas rooting is a *storage-lifecycle* concept
        (ephemeral-per-run vs durable-canonical). Those are different concerns,
    and conflating them mis-routes ``funding_rate``, which
    carries ``cadence=EVENT`` for its ~8-hour irregular settlement cadence yet
    is durable ingested data exactly like ``roe``, to the ephemeral root.
        ``None``/empty (default) ⇒ nothing is ephemeral (byte-identical to a
        single-root store).
    policy.bar_provider:
        Any structural :class:`BarProvider` for built-in BAR fields. Defaults to a
        :class:`HistoricalBarProvider` at the standard bar root.
    policy.live_bars:
        The engine's live ``{instrument: {frequency: [Bar, ...]}}`` cache, served in place
        (never copied) so built-in fields reflect the bars the engine has sealed so far.
        Mutually exclusive with ``bar_provider``.
    policy.carry_route:
        Which consumer this store serves (:class:`CarryRoute`): each field's
        :class:`~rivus.core.market_data.fields.types.Carry` bounds how many missing grid bars
        its forward fill crosses on that route. Required by :meth:`read_aligned`; a store that
        only ingests or reads raw leaves it ``None``.
    policy.retention:
        Optional maximum number of observations to keep per external series on
        ``append`` (bounded live retention). ``None`` (default) is unbounded
        (replay). Trims the OLDEST observations only.
    """

    def __init__(
        self,
        definitions: dict[str, FieldDefinition],
        *,
        location: FieldStoreLocation = _DEFAULT_LOCATION,
        policy: FieldSeriesPolicy = _DEFAULT_POLICY,
        allow_private_root: bool = False,
    ) -> None:
        if policy.bar_provider is not None and policy.live_bars is not None:
            raise ValueError("policy.bar_provider and policy.live_bars are mutually exclusive")
        self._policy = policy
        self._carry_route = policy.carry_route
        # Instruments for which a hole BETWEEN two visible bars is carried regardless of
        # the carry bound (sparse tape bars: a hole is "no trade"). Never before the
        # first bar, never past the last visible one, never from a later value.
        self._interior_hole_fill = policy.interior_hole_fill
        if policy.retention is not None and policy.retention < 1:
            raise ValueError(f"retention must be >= 1 when set, got {policy.retention}")
        self._definitions = dict(definitions)
        self._event_field_names: frozenset[str] = (
            frozenset(location.event_field_names) if location.event_field_names else frozenset()
        )
        if self._event_field_names and location.event_root is None:
            raise ValueError(
                "event_root must be provided when event_field_names is non-empty; got "
                f"event_field_names={sorted(self._event_field_names)} with event_root=None"
            )
        self._root, self._event_root, self._private_root, self._allow_private_root = (
            _resolve_validated_roots(location, allow_private_root)
        )
        self._storage_names: Mapping[str, str] = (
            FIELD_READ_STORAGE_NAMES
            if location.storage_names is None
            else dict(location.storage_names)
        )
        for field_key, storage_segment in self._storage_names.items():
            _validate_storage_segment(storage_segment, label=f"storage_names[{field_key!r}]")
        bar_views: BarViews
        if policy.live_bars is not None:
            bar_views = LiveBarViews(policy.live_bars)
        else:
            provider = (
                policy.bar_provider if policy.bar_provider is not None else HistoricalBarProvider()
            )
            bar_views = ProviderBarViews(provider, policy.frozen_history)
        self._bar_views = bar_views
        # Split factors come from stored history even on an engine serving live bars.
        self._history = policy.bar_provider
        self._frozen = policy.frozen_history
        self._split_factors_cache: dict[str, SplitFactors] = {}
        # (instrument, field) -> (asof, had_unknown) recorded by the most recent read.
        self._last_split_unknown: dict[tuple[str, str], tuple[datetime, bool]] = {}
        # (instrument, field) -> first filing timestamp already warned as split_factor_unknown.
        self._warned_split_gaps: dict[tuple[str, str], datetime] = {}
        self._asof_bar_day_cache: tuple[datetime, date] | None = None
        self._external_views = ExternalViews(policy.frozen_history)
        self._observation_buffer = policy.observation_buffer
        self._retention = policy.retention
        # Single-step cache for grid points shared across instruments/fields at one ``asof``.
        self._step_points_asof: datetime | None = None
        self._step_points_cache: dict[
            tuple[Frequency, MarketCalendar, int, bool], tuple[datetime, ...]
        ] = {}

    # ------------------------------------------------------------------
    # Registry
    # ------------------------------------------------------------------

    def _definition(self, name: str) -> FieldDefinition:
        definition = self._definitions.get(name)
        if definition is None:
            raise UnknownFieldError(name, list(self._definitions))
        return definition

    def registered_field_names(self) -> list[str]:
        """Return every registered field name."""
        return list(self._definitions)

    # ------------------------------------------------------------------
    # Storage paths
    # ------------------------------------------------------------------

    @property
    def root(self) -> Path:
        """The durable (non-event) parquet root this store reads and appends under."""
        return self._root

    @property
    def private_root(self) -> Path | None:
        """Optional per-user private fallback root for reads when ``allow_private_root=True``."""
        return self._private_root

    @property
    def allow_private_root(self) -> bool:
        """Whether this store was explicitly opted into reading/writing a per-user private root."""
        return self._allow_private_root

    def _has_buffered_series(self, path: Path) -> bool:
        return self._observation_buffer is not None and self._observation_buffer.has_pending(path)

    def _is_canonical_write(self, name: str) -> bool:
        return (
            name not in self._event_field_names
            and self._root.resolve() == canonical_field_root().resolve()
        )

    def _read_external_view(self, path: Path) -> SeriesView | None:
        buffer = self._observation_buffer
        if buffer is None:
            return self._external_views.view(path)
        while True:
            snap = buffer.snapshot(path)
            disk_view = self._external_views.view(path)
            if not snap.observations:
                return disk_view
            if buffer.generation(path) == snap.generation:
                disk_ts = [] if disk_view is None else disk_view.timestamps
                disk_vals: Sequence[float] = [] if disk_view is None else disk_view.values
                timestamps, values = merge_series_columns(
                    disk_ts,
                    disk_vals,
                    snap.observations,
                    retention=snap.retention,
                )
                return SeriesView(timestamps, array("d", values), 0, 0)

    def series_exists(self, name: str, instrument_id: str) -> bool:
        """Whether a series file exists for ``(name, instrument_id)`` under this store's root."""
        path = self._read_series_path(name, instrument_id)
        return path is not None and (self._has_buffered_series(path) or path.exists())

    def existing_series_keys(self, pairs: Sequence[tuple[str, str]]) -> set[tuple[str, str]]:
        """Subset of ``pairs`` whose series file exists, via one directory scan per field dir."""
        if not pairs:
            return set()
        unique_pairs = list(dict.fromkeys(pairs))
        file_port = require_local_file_io()

        def _scan(
            target_pairs: Sequence[tuple[str, str]],
            path_fn: Callable[[str, str], Path | None],
        ) -> set[tuple[str, str]]:
            by_dir: dict[Path, list[tuple[str, str, str]]] = {}
            for name, instrument_id in target_pairs:
                path = path_fn(name, instrument_id)
                if path is None:
                    continue
                by_dir.setdefault(path.parent, []).append((name, instrument_id, path.name))
            found: set[tuple[str, str]] = set()
            for field_dir, items in by_dir.items():
                if not field_dir.is_dir() or field_dir.is_symlink():
                    continue
                names = {
                    entry.name
                    for entry in file_port.glob(field_dir, "*.parquet")
                    if not entry.is_symlink()
                }
                for name, instrument_id, filename in items:
                    if filename in names:
                        found.add((name, instrument_id))
            return found

        existing = _scan(unique_pairs, self._series_path_for_read)
        if self._private_root is not None and self._allow_private_root:
            remaining = [
                pair
                for pair in unique_pairs
                if pair not in existing and pair[0] not in self._event_field_names
            ]
            if remaining:
                existing |= _scan(remaining, self._private_series_path)
        if self._observation_buffer is not None:
            for name, instrument_id in unique_pairs:
                if (name, instrument_id) in existing:
                    continue
                path = self._series_path_for_read(name, instrument_id)
                if path is not None and self._observation_buffer.has_pending(path):
                    existing.add((name, instrument_id))
        return existing

    def _storage_name(self, name: str) -> str:
        return self._storage_names[name] if name in self._storage_names else name

    def with_literal_storage_names(self) -> FieldStore:
        """Return a view of this store that maps every field name to its literal folder."""
        if not self._storage_names:
            return self
        return FieldStore(
            dict(self._definitions),
            location=FieldStoreLocation(
                root=self._root,
                event_root=self._event_root,
                event_field_names=self._event_field_names or None,
                storage_names={},
                private_root=self._private_root,
                allow_private_root=self._allow_private_root,
            ),
            policy=self._policy,
        )

    def series_path(self, name: str, instrument_id: str) -> Path:
        """The parquet file of ``(name, instrument_id)`` under this store (it may not exist)."""
        return self._series_path(name, instrument_id)

    def _private_series_path(self, name: str, instrument_id: str) -> Path | None:
        assert self._private_root is not None
        _require_single_user_private_root(self._private_root, label="private_root")
        return _validated_series_path_for_read(
            self._private_root,
            self._storage_name(name),
            instrument_id,
            label="private",
        )

    def _read_series_path(self, name: str, instrument_id: str) -> Path | None:
        primary = self._series_path_for_read(name, instrument_id)
        if (
            (primary is not None and (self._has_buffered_series(primary) or primary.exists()))
            or self._private_root is None
            or not self._allow_private_root
            or name in self._event_field_names
        ):
            return primary
        private_candidate = self._private_series_path(name, instrument_id)
        if private_candidate is not None and private_candidate.exists():
            return private_candidate
        return primary

    def _series_base_and_label(self, name: str) -> tuple[Path, str]:
        # Rooting is keyed off the explicit ``event_field_names`` allowlist, never
        # off the field's cadence: a durable ingested field may legitimately carry
        # ``cadence=EVENT`` (e.g. ``funding_rate``, whose settlements arrive at
        # irregular ~8-hour intervals) yet must still resolve to the canonical
        # ``root``. Only names the caller explicitly declared ephemeral route to
        # ``event_root``. Both ``append`` and ``_load_external_series`` route
        # through here, so read and write always agree on the same root.
        if name in self._event_field_names:
            # ``__init__`` rejects a non-empty ``event_field_names`` with a
            # ``None`` ``event_root``, so this is guaranteed non-None here.
            assert self._event_root is not None
            base = self._event_root
            label = "event"
        else:
            base = self._root
            label = "primary"
        if _is_under_user_fields_root(base):
            _require_single_user_private_root(base, label=label)
        return base, label

    def _series_path_for_read(self, name: str, instrument_id: str) -> Path | None:
        base, label = self._series_base_and_label(name)
        return _validated_series_path_for_read(
            base,
            self._storage_name(name),
            instrument_id,
            label=label,
        )

    def _series_path(self, name: str, instrument_id: str) -> Path:
        base, label = self._series_base_and_label(name)
        return _validated_series_path(
            base,
            self._storage_name(name),
            instrument_id,
            label=label,
        )

    # ------------------------------------------------------------------
    # Native series views (timestamps sorted ascending)
    # ------------------------------------------------------------------

    def _native_view(self, instrument_id: str, name: str, frequency: str) -> SeriesView:
        """Return the full native series of ``name``, oldest-first.

        A built-in BAR field is read from bar shards or the engine's live bars, an external
        field from its field parquet. Timestamps are tz-aware UTC and sorted ascending.
        Missing coverage raises :class:`FieldCoverageError` (never fabricated). ``frequency``
        selects which bar cadence is read for a BAR field and is ignored for external fields
        (:meth:`read_raw` never reaches a BAR field; it rejects them first).

        Views are built once per series source (see :mod:`series_view`), so a read costs the
        caller's declared window, not the length of history.
        """
        if name in BUILTIN_BAR_FIELD_NAMES:
            require_bar_field_available(name, (instrument_id,))
            view = self._bar_views.view(instrument_id, frequency, name)
            if view is None:
                raise FieldCoverageError(name, instrument_id, BAR_FIELD_BACKFILL_HINT)
            if name in NAN_COVERAGE_CHECKED_BAR_FIELDS:
                self._assert_quote_volume_covered(instrument_id, name, view)
            return view
        path = self._read_series_path(name, instrument_id)
        view = None if path is None else self._read_external_view(path)
        if view is None:
            raise FieldCoverageError(name, instrument_id, FIELD_BACKFILL_HINT)
        return view

    def _factors_for(self, instrument_id: str) -> SplitFactors:
        if self._frozen and instrument_id in self._split_factors_cache:
            return self._split_factors_cache[instrument_id]
        # shortcut: a store that is not frozen re-reads the daily history on every read, so a
        # resynced basis is seen at once; cache per bar-shard version if a live tick gets slow.
        history = self._history or HistoricalBarProvider(fetch_missing=False)
        factors = split_factors(self._root, history, instrument_id)
        if self._frozen:
            self._split_factors_cache[instrument_id] = factors
        return factors

    def _asof_bar_day(self, asof: datetime) -> date:
        cached = self._asof_bar_day_cache
        if cached is not None and cached[0] == asof:
            return cached[1]
        day = asof_bar_day(asof)
        self._asof_bar_day_cache = (asof, day)
        return day

    def _record_split_read(
        self,
        instrument_id: str,
        name: str,
        asof: datetime,
        unknown_filings: list[datetime],
    ) -> None:
        key = (instrument_id, name)
        had_unknown = bool(unknown_filings)
        self._last_split_unknown[key] = (asof, had_unknown)
        if had_unknown and (
            key not in self._warned_split_gaps or self._warned_split_gaps[key] != unknown_filings[0]
        ):
            self._warned_split_gaps[key] = unknown_filings[0]
            logger.warning(
                "split_factor_unknown",
                extra={
                    "field_name": name,
                    "instrument_id": instrument_id,
                    "first_filing": unknown_filings[0].isoformat(),
                    "filings": len(set(unknown_filings)),
                },
            )

    def split_factor_unknown(
        self, instrument_id: str, name: str, asof: datetime, frequency: str
    ) -> bool:
        """Whether reading ``name`` at ``asof`` encounters an unknown split factor.

        Reflects the exact read window just served at ``asof`` when called after
        :meth:`read_aligned` or :meth:`read_raw`; for a standalone query at another
        ``asof``, checks whether the latest filing visible at ``asof`` has verified
        split factors across ``[filing_day, asof_bar_day]``.
        """
        if off_share_basis(name, frequency):
            return True
        if name not in SPLIT_ADJUSTED_FIELD_NAMES:
            return False
        key = (instrument_id, name)
        if key in self._last_split_unknown:
            recorded_asof, had_unknown = self._last_split_unknown[key]
            if recorded_asof == asof:
                return had_unknown
        path = self._read_series_path(name, instrument_id)
        view = None if path is None else self._read_external_view(path)
        if view is None:
            return False
        cut = _availability_cut(view.timestamps, asof)
        if cut == 0:
            return False
        ref_day = split_reference_day(name, view.timestamps[cut - 1])
        factors = self._factors_for(instrument_id)
        return math.isnan(factors.factor_for_field(name, ref_day, self._asof_bar_day(asof)))

    @staticmethod
    def _assert_quote_volume_covered(instrument_id: str, name: str, view: SeriesView) -> None:
        """Raise ``FieldCoverageError`` when ``quote_volume`` / ``vwap`` is missing.

        Shards written before ``quote_volume`` existed have no ``quote_volume`` column and read NaN
        by design; a NaN here is missing data, not a value, and must not pass as
        covered (a ``$vwap`` alpha would score a window of NaN). A bar with zero
        volume legitimately has a NaN ``vwap`` (0/0) and is not counted.
        """
        traded, missing = view.traded_bars, view.uncovered_traded_bars
        if _quote_volume_gap(view):
            raise FieldCoverageError(
                name,
                instrument_id,
                f"{missing}/{traded} traded bars have no quote/base volume (shard written "
                f"before quote/base volume was captured, or a source that does not carry it); "
                f"{QUOTE_VOLUME_BACKFILL_HINT}",
            )

    def _session_projected_view(self, view: SeriesView, grid: BarGrid) -> SeriesView:
        """Project a calendar-bound BAR series onto the grid's session stamps.

        A daily shard may stamp the session CLOSE (a US session's 21:00 UTC)
        instead of the nominal midnight, while every slot/bisect in
        :meth:`read_aligned` is a grid midnight. A series that is already
        start-aligned (UTC midnight per session) is the common case and
        costs one arithmetic comparison per row -- no calendar lookup, no dict.
        Only an intraday-stamped series pays a projection, and that projection
        asks the calendar ONCE for the whole span, not once per bar.

        A duplicated session (a shard mixing conventions) keeps the LATER row,
        which is the close -- the value a read should use. Deliberately laxer
        than ``AlphaIcRunner``, which RAISES for the same shape: a duplicate row
        corrupts a panel, but a read only needs one value per session.

        The projection is kept on the view per calendar and rebuilt only when the view's
        rows change, so the ~76,800 reads of one IC evaluation project once and the rest stay
        O(lookback x log n).
        """
        memo_key = grid.market_calendar.value
        cached = view.projections.get(memo_key)
        rows = len(view.timestamps)
        if cached is not None and cached[0] == rows:
            return cached[1]
        checked = cached[0] if cached is not None and cached[1] is view else 0
        timestamps, values = view.timestamps, view.values
        # Every stamp here is tz-aware: the view localises a naive shard timestamp to UTC
        # before it reaches this method, so no second guard pass is needed (BarGrid.nominal_stamp
        # keeps its own guard for callers that hand it a stamp directly).
        # Stamp-convention vocabulary is owned by
        # bar_timestamp_convention.DailyStampClass / timestamps_are_start_aligned_sessions;
        # this is only the "is this row on the grid's midnight" test.
        intraday = any(
            (utc := timestamp.astimezone(timezone.utc)).hour
            or utc.minute
            or utc.second
            or utc.microsecond
            for timestamp in timestamps[checked:]
        )
        if intraday:
            first, last = (
                timestamps[0].astimezone(timezone.utc),
                timestamps[-1].astimezone(timezone.utc),
            )
            by_date = grid.session_points_by_date(first, last)
            projected: dict[datetime, float] = {}
            for timestamp, value in zip(timestamps, values, strict=False):
                utc = timestamp.astimezone(timezone.utc)
                projected[by_date.get(utc.date(), timestamp)] = value
            ordered = sorted(projected.items())
            result = SeriesView(
                [stamp for stamp, _ in ordered], [value for _, value in ordered], 0, 0
            )
        else:
            result = view
        view.projections[memo_key] = (rows, result)
        return result

    def bar_span(self, instrument_id: str, frequency: str) -> tuple[datetime, datetime]:
        """First and last bar timestamp of ``instrument_id`` (``FieldCoverageError`` when none)."""
        timestamps = self._native_view(instrument_id, "close", frequency).timestamps
        return timestamps[0], timestamps[-1]

    def covered_points(
        self, instrument_id: str, name: str, grid: BarGrid, points: Sequence[datetime]
    ) -> list[int] | None:
        """Indexes of the sorted grid ``points`` at which :meth:`read_aligned` can end in a value.

        At every other point its last slot is NaN. Costs the bars near ``points``, not the points.
        ``None`` when that cannot be told without reading (not a carry-bounded built-in BAR
        field on a continuous grid, or the read would raise): read every point.
        """
        definition = self._definitions.get(name)
        if (
            definition is None
            or name not in BUILTIN_BAR_FIELD_NAMES
            or definition.alignment_policy is not AlignmentPolicy.FFILL
            or self._carry_route is None
            or grid.market_calendar is not MarketCalendar.CONTINUOUS
            or grid.instrument_window(instrument_id, points[0])[0] is not grid
        ):
            return None
        max_gap_bars = definition.carry.max_gap_bars(self._carry_route)
        require_bar_field_available(name, (instrument_id,))
        view = self._bar_views.view(instrument_id, grid.bar_frequency.value, name)
        if (
            max_gap_bars is None
            or view is None
            or (name in NAN_COVERAGE_CHECKED_BAR_FIELDS and _quote_volume_gap(view))
        ):
            return None
        # A bar stamped ``s`` is the last slot at points in ``[s + delta, s + delta + max_age)``.
        delta = grid.bar_delta
        max_age = delta * (max_gap_bars + 1)
        stamps = view.timestamps
        first = bisect.bisect_right(stamps, points[0] - delta - max_age)
        last = bisect.bisect_right(stamps, points[-1] - delta)
        covered: list[int] = []
        done = 0
        for stamp in stamps[first:last]:
            sealed = stamp + delta
            lo = bisect.bisect_left(points, sealed, done)
            done = bisect.bisect_left(points, sealed + max_age, lo)
            covered.extend(range(lo, done))
        return covered

    # ------------------------------------------------------------------
    # Read: raw (native cadence, as-of cut)
    # ------------------------------------------------------------------

    def read_raw(
        self,
        instrument_id: str,
        name: str,
        window: int | None,
        asof: datetime,
    ) -> list[FieldObservation]:
        """Return native-cadence observations at or before ``asof``, oldest-first.

        Parameters
        ----------
        window:
            Maximum number of trailing observations to return (the most-recent
            ``window`` as-of ``asof``). ``None`` returns all as-of observations.
        asof:
            The clock. Only observations with ``timestamp <= asof`` are visible.

        Raises
        ------
        UnknownFieldError:
            ``name`` is not registered.
        FieldCoverageError:
            ``name`` is registered but no data exists for ``instrument_id``.
        NotImplementedError:
            ``name`` is a built-in BAR field. ``read_raw``/``get_raw_field`` has no
            cadence parameter, so there is no caller-supplied frequency to read a
            BAR field at — use ``read_aligned``/``get_field`` with an explicit
            ``grid`` instead.
        """
        self._definition(name)  # validates registration (raises UnknownFieldError)
        _require_utc(asof, "asof")
        if name in BUILTIN_BAR_FIELD_NAMES:
            raise NotImplementedError(
                f"read_raw/get_raw_field has no cadence parameter, so built-in BAR "
                f"field {name!r} cannot be read natively — use "
                f"read_aligned/get_field with an explicit grid instead."
            )
        if window is not None and window < 1:
            # Python's list[-0:] is list[0:] (the WHOLE list, not empty) since
            # -0 == 0 -- a window=0 (or negative) caller would otherwise silently
            # get unbounded history instead of a loud failure. read_aligned's
            # lookback and read_raw_bars's window have the equivalent guard;
            # mirror it here.
            raise ValueError(f"window must be >= 1 when set, got {window}")
        # frequency is unreachable-for-BAR here (the guard above already rejected
        # BUILTIN_BAR_FIELD_NAMES) and ignored for external fields — passed only
        # to satisfy the required parameter.
        view = self._native_view(instrument_id, name, Frequency.H_1.value)
        timestamps, values = view.timestamps, view.values
        cut = _availability_cut(timestamps, asof)
        # Slice ONE bounded window, never the full as-of prefix: ``[:cut][-window:]``
        # is exactly ``[cut - window:cut]`` but copies the whole prefix first, so its
        # cost is O(where ``asof`` sits in history) rather than O(window) — the
        # read-cost invariant. ``window is None`` is the caller declaring
        # no bound at all, so O(cut) there is the caller's own declared window.
        lo = 0 if window is None else max(0, cut - window)
        if name in SPLIT_ADJUSTED_FIELD_NAMES:
            factors = self._factors_for(instrument_id)
            asof_end = self._asof_bar_day(asof)
            multiply = name in SPLIT_MULTIPLIED_FIELD_NAMES
            out: list[FieldObservation] = []
            unknown_filings: list[datetime] = []
            for t, raw_v in zip(timestamps[lo:cut], values[lo:cut], strict=False):
                ref_day = split_reference_day(name, t)
                factor = (
                    factors.share_count_factor_for_interval(ref_day, asof_end)
                    if multiply
                    else factors.factor_for_interval(ref_day, asof_end)
                )
                if math.isnan(factor):
                    unknown_filings.append(t)
                    continue
                out.append(
                    FieldObservation(
                        timestamp=t,
                        value=raw_v * factor if multiply else raw_v / factor,
                    )
                )
            self._record_split_read(instrument_id, name, asof, unknown_filings)
            return out
        return [
            FieldObservation(timestamp=t, value=v)
            for t, v in zip(timestamps[lo:cut], values[lo:cut], strict=False)
        ]

    def read_stored(self, instrument_id: str, name: str) -> list[FieldObservation]:
        """Every row exactly as stored (no split adjustment): for writers and series copies."""
        self._definition(name)
        path = self._read_series_path(name, instrument_id)
        view = None if path is None else self._read_external_view(path)
        if view is None:
            raise FieldCoverageError(name, instrument_id, FIELD_BACKFILL_HINT)
        return [
            FieldObservation(timestamp=t, value=v)
            for t, v in zip(view.timestamps, view.values, strict=True)
        ]

    # ------------------------------------------------------------------
    # Read: raw bars (built-in BAR field, native cadence at an explicit grid)
    # ------------------------------------------------------------------

    def read_raw_bars(
        self,
        instrument_id: str,
        name: str,
        window: int | None,
        grid: str,
        asof: datetime,
    ) -> list[FieldObservation]:
        """Return real native-cadence observations of a built-in BAR field.

        Real observations of ``name`` at the explicit ``grid`` cadence, oldest-first,
        as-of ``asof``, trailing-bounded by ``window`` (``None`` = all). This is a
        cadence-aware RAW view: unlike :meth:`read_aligned`/``get_field`` it applies
        NO grid projection and NO forward-fill, so an interior gap (a bucket with no
        sealed bar — e.g. :meth:`BucketState.to_bar` returned ``None`` for a period
        with zero trades) drops out as a genuinely SHORTER list rather than a stale
        duplicate of the prior bar's value.

        Cadence-aware raw view because ``get_field``'s FFILL alignment
        fills an interior gap slot with the previous bar's value (a finite,
        non-NaN duplicate), so a "sufficient real history" gate that checks NaN is blind
        to interior gaps and over-counts. This matches
        the ``MarketContext.get_bars`` bar-count view (which compacts gaps
        away), so an interior gap reads as fewer real bars.

        Scope: built-in BAR fields ONLY (``close``/``high``/``low``/``open``/
        ``volume``/``trade_count``). External fields are already sparse, native, and
        cadence-free — they are served by :meth:`read_raw`/``get_raw_field`` and are
        rejected here loudly.

        Parameters
        ----------
        window:
            Maximum number of trailing observations to return (the most-recent
            ``window`` as-of ``asof``). ``None`` returns all as-of observations.
        grid:
            The explicit BAR cadence to read (e.g. ``"1h"``, ``"15m"``). Validated
            as a real :class:`Frequency`; there is no default grid.
        asof:
            The clock. Only bars that have SEALED by ``asof`` are visible — a bar
            stamped ``T`` covers ``[T, T + grid)`` and is visible only once
            ``T + grid <= asof``, never merely ``T <= asof``.

        Raises
        ------
        UnknownFieldError:
            ``name`` is not registered.
        ValueError:
            ``name`` is a registered EXTERNAL field (use :meth:`read_raw`/
            ``get_raw_field`` instead), or ``grid`` is not a real frequency.
        FieldCoverageError:
            ``name`` is a built-in BAR field but no bar data exists for
            ``instrument_id`` at ``grid``.
        """
        self._definition(name)  # validates registration (raises UnknownFieldError)
        if name not in BUILTIN_BAR_FIELD_NAMES:
            raise ValueError(
                f"read_raw_bars/get_raw_bar_field serves only built-in BAR fields "
                f"{BUILTIN_BAR_FIELD_NAMES!r}; {name!r} is an external field — use "
                f"read_raw/get_raw_field (native cadence, no grid) instead."
            )
        _require_utc(asof, "asof")
        if window is not None and window < 1:
            # Python's list[-0:] is list[0:] (the WHOLE list, not empty) since
            # -0 == 0 -- a window=0 (or negative) caller would otherwise silently
            # get unbounded history instead of a loud failure. read_aligned's
            # lookback has the equivalent guard; mirror it here.
            raise ValueError(f"window must be >= 1 when set, got {window}")
        # Validate ``grid`` is a real frequency exactly as read_aligned does (raises
        # ValueError loudly for an unknown grid before any provider read); the delta
        # is also the bar duration the as-of seal cut below needs.
        bar_duration = _grid_delta(grid)
        # Read the full native series at the requested cadence, then apply our own as-of
        # cut below: a count-bounded read anchors at the DATASET TAIL, not at ``asof``, so it
        # would leak future bars for a historical ``asof``.
        view = self._native_view(instrument_id, name, grid)
        timestamps, values = view.timestamps, view.values
        cut = _sealed_bar_cut(timestamps, asof, bar_duration)
        # One bounded slice rather than the full as-of prefix — see ``read_raw``.
        lo = 0 if window is None else max(0, cut - window)
        return [
            FieldObservation(timestamp=t, value=v)
            for t, v in zip(timestamps[lo:cut], values[lo:cut], strict=False)
        ]

    # ------------------------------------------------------------------
    # Read: aligned (grid view, per-field policy)
    # ------------------------------------------------------------------

    def _cached_points(
        self,
        grid: BarGrid,
        window_end: datetime,
        count: int,
        *,
        shift_bar_delta: bool,
    ) -> tuple[datetime, ...]:
        if self._step_points_asof != window_end:
            self._step_points_asof = window_end
            self._step_points_cache.clear()
        key = (grid.bar_frequency, grid.market_calendar, count, shift_bar_delta)
        cached = self._step_points_cache.get(key)
        if cached is not None:
            return cached
        points = grid.points_ending_at_tuple(window_end, count)
        if shift_bar_delta:
            delta = grid.bar_delta
            points = tuple(p - delta for p in points)
        self._step_points_cache[key] = points
        return points

    def read_aligned(
        self,
        instrument_id: str,
        name: str,
        lookback: int,
        grid: BarGrid,
        asof: datetime,
    ) -> list[float]:
        """Return exactly ``lookback`` grid-aligned floats ending at ``asof``.

        The window is the ``lookback`` points of ``grid`` ending at ``asof``
        (oldest-first), enumerated by :meth:`BarGrid.points_ending_at` — the
        SINGLE authority for what a grid point is. On a continuous
        grid those are ``asof - bar_delta * i``; on a calendar-bound grid they
        are the trailing ``lookback`` real exchange sessions, so a 20-bar
        lookback reads 20 real sessions rather than 20 calendar days of
        forward-filled duplicates. A daily read of an exchange-calendar instrument is
        calendar-bound even when ``grid`` is CONTINUOUS (:meth:`BarGrid.instrument_window`).

        Values are projected onto that window per the field's registered
        :class:`AlignmentPolicy`. Slot ``p`` may be influenced only by what was
        knowable at ``p`` (no lookahead): for an external field that is
        ``timestamp <= p``; for a built-in BAR field it is ``bar_start +
        bar_delta <= p`` — the bar covering ``p`` is still in progress at ``p``
        and its close is not knowable there. Slots before the first
        such observation stay NaN under FFILL — a leading NaN is never
        back-filled.

        ``grid`` is also the requested BAR cadence for built-in fields
        (``grid.bar_frequency``) — a caller asking for a 15m grid must read
        15m-native bars, not silently get 1h bars FFILL-stretched onto a 15m
        grid.

        On a calendar-bound grid a BAR series is first projected onto the grid's
        session stamps: a daily shard may carry the session CLOSE (a US session's
        21:00 UTC) instead of the nominal midnight, and reading it unprojected
        would serve the previous session's bar. The projection is by the stamp's
        UTC DATE (a local-midnight stamp east of UTC would project onto the
        previous session; no in-repo adapter stamps that way); a row whose date
        is not a real session is left off-grid as-is, and a session carried by
        two rows keeps the later one (the close). An already start-aligned
        series is returned untouched, and a ``frozen_history`` store memoises the
        projection per (instrument, field, frequency, calendar).

        Raises the same errors as :meth:`read_raw`, plus :class:`ValueError` for
        ``lookback < 1`` or (on a calendar-bound grid) an ``asof`` that is not a
        real trading session.
        """
        return self._read_aligned(
            _AlignedReadRequest(
                instrument_id=instrument_id,
                name=name,
                lookback=lookback,
                grid=grid,
                asof=asof,
                basis_frequency=grid.bar_frequency.value,
            )
        )

    def read_aligned_on_daily_basis(
        self,
        instrument_id: str,
        name: str,
        lookback: int,
        grid: BarGrid,
        asof: datetime,
    ) -> list[float]:
        """Like :meth:`read_aligned`, using daily split factors when ``grid`` is intraday."""
        return self._read_aligned(
            _AlignedReadRequest(
                instrument_id=instrument_id,
                name=name,
                lookback=lookback,
                grid=grid,
                asof=asof,
                basis_frequency=DAILY_FREQUENCY,
            )
        )

    def _read_aligned(self, req: _AlignedReadRequest) -> list[float]:
        instrument_id = req.instrument_id
        name = req.name
        lookback = req.lookback
        grid = req.grid
        asof = req.asof
        if lookback < 1:
            raise ValueError(f"lookback must be >= 1, got {lookback}")
        definition = self._definition(name)
        if self._carry_route is None:
            raise ValueError(
                "read_aligned needs FieldSeriesPolicy.carry_route: the store must declare "
                "whether it serves engine or evaluation reads"
            )
        _require_utc(asof, "asof")

        # Read the full native series: a count-bounded read anchors at the DATASET TAIL, not at
        # ``asof``, so for any historical ``asof`` it would return tail bars the as-of cut
        # below then discards (all leading-NaN). The view makes the full series free to hold.
        if off_share_basis(name, req.basis_frequency):
            self._last_split_unknown[(instrument_id, name)] = (asof, True)
            return [math.nan] * lookback
        view = self._native_view(instrument_id, name, grid.bar_frequency.value)
        grid, window_end = grid.instrument_window(instrument_id, asof)
        is_bar_field = name in BUILTIN_BAR_FIELD_NAMES
        if is_bar_field and grid.market_calendar is not MarketCalendar.CONTINUOUS:
            view = self._session_projected_view(view, grid)
        timestamps, values = view.timestamps, view.values
        # ``cut`` is the as-of visibility bound, passed to the alignment helpers as
        # each bisect's ``hi`` instead of materialising ``timestamps[:cut]``.
        # Bisecting a list under ``hi=cut`` is by definition the same search as
        # bisecting its ``[:cut]`` prefix, so every returned value is unchanged —
        # but the read now costs O(lookback x log n) instead of O(cut), i.e. the
        # caller's declared window rather than where ``asof`` sits in history.
        # A calendar-bound BAR series additionally projects onto the grid's session stamps
        # (see :meth:`_session_projected_view`).
        cut = (
            _sealed_bar_cut(timestamps, asof, grid.bar_delta)
            if is_bar_field
            else _availability_cut(timestamps, asof)
        )
        is_split_adjusted = name in SPLIT_ADJUSTED_FIELD_NAMES
        split_ctx = (
            _SplitAlignContext(
                series_ts=timestamps,
                series_val=values,
                asof_cut=cut,
                factors=self._factors_for(instrument_id),
                asof_end=self._asof_bar_day(asof),
                multiply=name in SPLIT_MULTIPLIED_FIELD_NAMES,
                field_name=name,
            )
            if is_split_adjusted
            else None
        )

        policy = definition.alignment_policy
        if policy is AlignmentPolicy.FFILL:
            max_gap_bars = definition.carry.max_gap_bars(self._carry_route)
            if (
                is_bar_field
                and grid.market_calendar is MarketCalendar.CONTINUOUS
                and (max_gap_bars is None or max_gap_bars >= 0)
            ):
                fast = _aligned_bar_ffill_fast_path(view, cut, lookback, window_end, grid.bar_delta)
                if fast is not None:
                    return fast
            points = self._cached_points(grid, window_end, lookback, shift_bar_delta=is_bar_field)
            max_age = (
                grid.bar_delta * (max_gap_bars + 1)
                if max_gap_bars is not None
                # Continuous grids only: on a session-bound grid a weekend is an
                # expected absence, not a hole (Monday would look 2 bars stale).
                and grid.market_calendar is MarketCalendar.CONTINUOUS
                else None
            )
            fill_interior = (
                is_bar_field
                and self._interior_hole_fill is not None
                and self._interior_hole_fill(instrument_id)
            )
            ffill_policy = FfillPolicy(
                max_age,
                fill_interior,
                grid.bar_delta if definition.carry.one_native_period else None,
            )
            if split_ctx is not None:
                aligned, unknown_filings = _align_split_ffill(points, ffill_policy, split_ctx)
                self._record_split_read(instrument_id, name, asof, unknown_filings)
                return aligned
            return _align_ffill(points, timestamps, values, cut, ffill_policy)
        # The bucket policies need each slot's lower bound, which is the PREVIOUS
        # grid point — one extra step back, asked of the same grid rather than
        # reconstructed as ``point - delta`` (which is only correct for a
        # continuous grid).
        window = self._cached_points(grid, window_end, lookback + 1, shift_bar_delta=False)
        if policy is AlignmentPolicy.LAST_IN_GRID:
            if split_ctx is not None:
                aligned, unknown_filings = _align_split_last_in_grid(
                    window[1:], window[:-1], split_ctx
                )
                self._record_split_read(instrument_id, name, asof, unknown_filings)
                return aligned
            return _align_last_in_grid(window[1:], window[:-1], timestamps, values, cut)
        if policy is AlignmentPolicy.SUM_IN_GRID:
            if split_ctx is not None:
                aligned, unknown_filings = _align_split_sum_in_grid(
                    window[1:], window[:-1], split_ctx
                )
                self._record_split_read(instrument_id, name, asof, unknown_filings)
                return aligned
            return _align_sum_in_grid(window[1:], window[:-1], timestamps, values, cut)
        raise ValueError(f"Unhandled alignment policy {policy!r} for field {name!r}")

    # ------------------------------------------------------------------
    # Append (external fields only; BAR fields come from bar shards)
    # ------------------------------------------------------------------

    def append(self, instrument_id: str, name: str, observation: FieldObservation) -> None:
        """Append one observation to an external field series.

        Rejects loudly (raises :class:`ValueError`) when:
        - ``name`` is a built-in BAR field (those are served from bar shards);
        - ``observation.timestamp`` is not strictly greater than the last stored
          timestamp for this series (out-of-order append).

        When a bounded ``retention`` is configured, trims the OLDEST observations
        so at most ``retention`` remain.
        """
        self.append_many(instrument_id, name, [observation])

    def _require_writable(self) -> None:
        """Refuse mutating operations on layered stores that combine shared + private roots."""
        if self._private_root is not None:
            raise ValueError(
                "Layered FieldStore with private_root is read-only; "
                "write through a dedicated single-root FieldStore instead"
            )

    def append_many(
        self, instrument_id: str, name: str, observations: Sequence[FieldObservation]
    ) -> None:
        """Append ``observations`` (oldest-first) to an external field series in ONE write.

        Same contract as :meth:`append`, applied to the whole batch: BAR fields are
        rejected, every timestamp must be strictly after the one before it (and after
        the last stored one), and ``retention`` trims the oldest. One parquet
        read/replace for the batch instead of one per observation, which is what lets a
        backtest seed a full game's gamestate series up front (the as-of cut on read,
        not the write order, is what prevents look-ahead).
        """
        self._require_writable()
        self._definition(name)  # validates registration (raises UnknownFieldError)
        if name in BUILTIN_BAR_FIELD_NAMES:
            raise ValueError(
                f"Cannot append to built-in BAR field {name!r}; built-in fields are "
                "served from bar shards, not the field store."
            )
        if not observations:
            raise ValueError(f"append_many requires at least one observation for {name!r}")
        for observation in observations:
            _require_utc(observation.timestamp, "observation.timestamp")

        buffer = self._observation_buffer
        if buffer is not None and not self._is_canonical_write(name):
            storage_name = self._storage_name(name)
            path = self._series_path(name, instrument_id)
            base, _label = self._series_base_and_label(name)
            meta = BufferedSeriesMeta(
                field_name=storage_name,
                root=base,
                retention=self._retention,
            )
            while True:
                expected_gen = buffer.generation(path)
                disk_view = self._external_views.view(path)
                disk_tail = (
                    disk_view.timestamps[-1]
                    if disk_view is not None and disk_view.timestamps
                    else None
                )
                if buffer.append_strict_many(
                    path,
                    observations,
                    meta=meta,
                    guard=StrictAppendGuard(min_after=disk_tail, expected_gen=expected_gen),
                ):
                    return

        new_rows = self._observation_frame(observations)
        retention = self._retention

        def derive(frame: pd.DataFrame | None) -> pd.DataFrame:
            last_ts: datetime | None = None
            if frame is not None:
                last_ts = frame[FIELD_PARQUET_TIMESTAMP_COL].iloc[-1].to_pydatetime()
            for observation in observations:
                if last_ts is not None and observation.timestamp <= last_ts:
                    raise ValueError(
                        f"Out-of-order append for field {name!r} on {instrument_id!r}: "
                        f"new timestamp {observation.timestamp.isoformat()} is not strictly "
                        f"after last stored timestamp {last_ts.isoformat()}."
                    )
                last_ts = observation.timestamp
            return _retained(_concat_sorted(frame, new_rows), retention)

        self._commit(name, instrument_id, derive)

    def append_newer_many(
        self, instrument_id: str, name: str, observations: Sequence[FieldObservation]
    ) -> int:
        """Append the ``observations`` strictly newer than the stored tail; return how many.

        The idempotent form of :meth:`append_many` for ingestion: observations at or before
        the tail are skipped instead of rejected. The tail is read inside the commit, so a
        peer that appended first changes what is skipped rather than making this write fail.
        ``observations`` must be oldest-first (non-decreasing UTC timestamps); adjacent
        identical ``(timestamp, value)`` duplicates are collapsed, while out-of-order
        timestamps or duplicate timestamps with conflicting values raise :class:`ValueError`
        without writing. Nothing is written when none is newer.
        """
        self._require_writable()
        self._definition(name)
        if name in BUILTIN_BAR_FIELD_NAMES:
            raise ValueError(
                f"Cannot append to built-in BAR field {name!r}; built-in fields are "
                "served from bar shards, not the field store."
            )
        if not observations:
            self._verify_empty_noop(name, instrument_id)
            return 0
        unique = _normalize_batch_observations(instrument_id, name, observations)
        retention = self._retention
        appended = 0

        def derive(frame: pd.DataFrame | None) -> pd.DataFrame | None:
            nonlocal appended
            tail = None if frame is None else frame[FIELD_PARQUET_TIMESTAMP_COL].iloc[-1]
            newer = [o for o in unique if tail is None or o.timestamp > tail.to_pydatetime()]
            appended = len(newer)
            if not newer:
                return None
            return _retained(_concat_sorted(frame, self._observation_frame(newer)), retention)

        self._commit(name, instrument_id, derive)
        return appended

    def insert_missing_many(
        self,
        instrument_id: str,
        name: str,
        observations: Sequence[FieldObservation],
        *,
        older_only: bool = False,
    ) -> int:
        """Insert the ``observations`` whose timestamps the series lacks, before or after its rows.

        The backfill form of :meth:`append_newer_many`: a row is added wherever its timestamp is
        absent (older than the head of the series, between rows, or newer than the tail); a row
        already stored at that timestamp is kept as stored, never overwritten, and nothing is
        deleted. ``observations`` must be oldest-first (non-decreasing UTC timestamps); adjacent
        identical ``(timestamp, value)`` duplicates are collapsed, while out-of-order
        timestamps or duplicate timestamps with conflicting values raise :class:`ValueError`
        without writing. Returns how many rows were added; nothing is written when none is missing.

        ``older_only`` adds only rows before the first stored one, and none to an absent
        series, so nothing a reader has seen at or after the first row can change.
        """
        self._require_writable()
        self._definition(name)
        if name in BUILTIN_BAR_FIELD_NAMES:
            raise ValueError(
                f"Cannot insert into built-in BAR field {name!r}; built-in fields are "
                "served from bar shards, not the field store."
            )
        if not observations:
            self._verify_empty_noop(name, instrument_id)
            return 0
        unique = _normalize_batch_observations(instrument_id, name, observations)
        retention = self._retention
        inserted = 0

        def derive(frame: pd.DataFrame | None) -> pd.DataFrame | None:
            nonlocal inserted
            held = (
                set()
                if frame is None
                else {ts.to_pydatetime() for ts in frame[FIELD_PARQUET_TIMESTAMP_COL]}
            )
            missing = [o for o in unique if o.timestamp not in held]
            if older_only:
                first = min(held, default=None)
                missing = [o for o in missing if first is not None and o.timestamp < first]
            inserted = len(missing)
            if not missing:
                return None
            return _retained(_concat_sorted(frame, self._observation_frame(missing)), retention)

        self._commit(name, instrument_id, derive)
        return inserted

    def delete_rows(self, instrument_id: str, name: str, timestamps: Collection[datetime]) -> int:
        """Delete the rows stamped ``timestamps``; return how many. Operator repair only.

        Never empties a series. The coverage ledger's observation days are not narrowed.
        """
        self._require_writable()
        self._definition(name)
        deleted = 0

        def derive(frame: pd.DataFrame | None) -> pd.DataFrame | None:
            nonlocal deleted
            if frame is None:
                return None
            doomed = frame[FIELD_PARQUET_TIMESTAMP_COL].isin(list(timestamps))
            deleted = int(doomed.sum())
            if not deleted:
                return None
            if deleted == len(frame):
                raise ValueError(f"refusing to empty {name!r} of {instrument_id!r}")
            return frame.loc[~doomed].reset_index(drop=True)

        self._commit(name, instrument_id, derive)
        return deleted

    def replace_series(
        self, instrument_id: str, name: str, observations: Sequence[FieldObservation]
    ) -> None:
        """Swap the whole series for ``observations`` in one rename. Operator rebuild only.

        Never empties a series. The caller narrows the coverage ledger's observation days.
        """
        self._require_writable()
        self._definition(name)
        for observation in observations:
            _require_utc(observation.timestamp, "observation.timestamp")
        stamps = [o.timestamp for o in observations]
        if not stamps or stamps != sorted(set(stamps)):
            raise ValueError(f"{name!r} of {instrument_id!r} needs strictly increasing rows")
        frame = self._observation_frame(observations)
        self._commit(name, instrument_id, lambda _stored: frame)

    def remove_series(self, instrument_id: str, name: str) -> bool:
        """Remove a stored series file and forget its ledger identity. Operator rebuild only.

        Used when a reviewed old-methodology series yields zero observations under the current
        methodology so future filings can write a clean series without mixing methodologies.
        The caller orphans the coverage ledger's observation days and updates catalog availability.
        """
        self._require_writable()
        self._definition(name)
        storage_name = self._storage_name(name)
        path = self._series_path(name, instrument_id)
        if self._is_canonical_write(name):
            if not series_root_is_shared(self._root):
                raise NodeLocalSeriesRootError(self._root, storage_name, instrument_id)
            removed = remove_series_under_claim(
                path, storage_name, canonical_field_instrument_id(instrument_id)
            )
        else:
            if self._observation_buffer is not None:
                self._observation_buffer.discard(path)
            removed = remove_series_file(path)
        self._external_views.invalidate(path)
        return removed

    def pending_observation_count(
        self, *, field_name: str | None = None, root: Path | None = None
    ) -> int:
        """Return total unflushed buffered observations (queued plus in-flight)."""
        if self._observation_buffer is None:
            return 0
        mapped_field = None if field_name is None else self._storage_name(field_name)
        return self._observation_buffer.pending_count(field_name=mapped_field, root=root)

    def flush_observations(
        self, *, field_name: str | None = None, root: Path | None = None
    ) -> FlushResult:
        """Flush buffered observations to parquet atomically (one write per target file)."""
        if self._observation_buffer is None:
            return FlushResult(flushed_paths=(), rows_written=0)
        mapped_field = None if field_name is None else self._storage_name(field_name)
        return self._observation_buffer.flush(
            field_name=mapped_field,
            root=root,
            on_flushed=self._external_views.invalidate,
        )

    @staticmethod
    def _observation_frame(observations: Sequence[FieldObservation]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                FIELD_PARQUET_TIMESTAMP_COL: pd.to_datetime(
                    [pd.Timestamp(o.timestamp) for o in observations], utc=True
                ),
                FIELD_PARQUET_VALUE_COL: [float(o.value) for o in observations],
            }
        )

    def _refuse_node_local_write(
        self, name: str, instrument_id: str, derive: DeriveFrame
    ) -> DeriveFrame:
        """``derive`` that raises :class:`NodeLocalSeriesRootError` once it would write a frame.

        A derive that returns ``None`` (nothing to write) passes, so a no-op never fails here.
        It raises before any file is written.
        """
        if series_root_is_shared(self._root):
            return derive

        def guarded(frame: pd.DataFrame | None) -> pd.DataFrame | None:
            combined = derive(frame)
            if combined is not None:
                raise NodeLocalSeriesRootError(self._root, name, instrument_id)
            return combined

        return guarded

    def _verify_empty_noop(self, name: str, instrument_id: str) -> None:
        """Preserve canonical divergence and pending-write checks on an empty write without
        taking a claim when the series is absent or matches its recorded identity."""
        self._require_writable()
        path = self._series_path(name, instrument_id)
        if (
            name in self._event_field_names
            or self._root.resolve() != canonical_field_root().resolve()
        ):
            return
        storage_name = self._storage_name(name)
        canonical_id = canonical_field_instrument_id(instrument_id)
        series_key = field_series_key(storage_name, canonical_id)
        held = require_coverage_ledger().content_of((series_key,)).get(series_key)
        if held is None:
            return
        if len(held.accepted) == 1 and series_matches(held, read_series_frame(path)):
            return
        write_series_under_claim(
            path,
            storage_name,
            canonical_id,
            self._refuse_node_local_write(storage_name, instrument_id, lambda _frame: None),
        )

    def _commit(self, name: str, instrument_id: str, derive: DeriveFrame) -> None:
        """Write ``derive(current series frame)``.

        Under the series claim and ledger identity on the shared canonical root; directly on a
        root private to this process (scratch cache, per-run event root).
        """
        self._require_writable()
        storage_name = self._storage_name(name)
        path = self._series_path(name, instrument_id)
        if self._is_canonical_write(name):
            write_series_under_claim(
                path,
                storage_name,
                canonical_field_instrument_id(instrument_id),
                self._refuse_node_local_write(storage_name, instrument_id, derive),
            )
        else:
            if self._observation_buffer is not None:
                self._observation_buffer.flush_paths(
                    (path,), on_flushed=self._external_views.invalidate
                )
            write_series_file(path, derive)
        self._external_views.invalidate(path)


def _concat_sorted(frame: pd.DataFrame | None, new_rows: pd.DataFrame) -> pd.DataFrame:
    combined = new_rows if frame is None else pd.concat([frame, new_rows], ignore_index=True)
    return combined.sort_values(FIELD_PARQUET_TIMESTAMP_COL).reset_index(drop=True)


def _retained(frame: pd.DataFrame, retention: int | None) -> pd.DataFrame:
    if retention is not None and len(frame) > retention:
        return frame.iloc[-retention:].reset_index(drop=True)
    return frame


def _values_equal(left: float, right: float) -> bool:
    return left == right or (math.isnan(left) and math.isnan(right))


def _normalize_batch_observations(
    instrument_id: str,
    name: str,
    observations: Sequence[FieldObservation],
) -> list[FieldObservation]:
    """Validate UTC + ascending order, collapse identical duplicates, reject conflicts."""
    unique: list[FieldObservation] = []
    for observation in observations:
        _require_utc(observation.timestamp, "observation.timestamp")
        value = float(observation.value)
        if not unique:
            unique.append(observation)
            continue
        prev = unique[-1]
        if observation.timestamp < prev.timestamp:
            raise ValueError(
                f"Out-of-order observations for field {name!r} on {instrument_id!r}: "
                f"{observation.timestamp.isoformat()} precedes {prev.timestamp.isoformat()}."
            )
        if observation.timestamp == prev.timestamp:
            prev_value = float(prev.value)
            if not _values_equal(value, prev_value):
                raise ValueError(
                    f"Conflicting duplicate timestamp for field {name!r} on "
                    f"{instrument_id!r} at {observation.timestamp.isoformat()}: "
                    f"{prev_value!r} vs {value!r}."
                )
            continue
        unique.append(observation)
    return unique


def _require_utc(ts: datetime, label: str) -> None:
    if ts.tzinfo is timezone.utc:
        return
    if ts.tzinfo is None:
        raise ValueError(f"{label} must be tz-aware UTC, got naive {ts!r}")
    if ts.utcoffset() != timedelta(0):
        raise ValueError(f"{label} must be UTC (offset {ts.utcoffset()!r}), got {ts!r}")


def _availability_cut(timestamps: list[datetime], asof: datetime) -> int:
    """Cut for a POINT-IN-TIME series (external fields).

    Each row's ``timestamp`` IS its availability stamp, so visibility is
    ``timestamp <= asof``. Contrast :func:`_sealed_bar_cut` — a BAR series is
    stamped with the interval START and must NOT use this cut.
    """
    if timestamps and timestamps[-1] <= asof:
        return len(timestamps)
    return bisect.bisect_right(timestamps, asof)


def _sealed_bar_cut(bar_starts: list[datetime], asof: datetime, bar_duration: timedelta) -> int:
    """Cut for a BAR series: only bars whose interval has fully ELAPSED at ``asof``.

    ``Bar.timestamp`` is the interval START: a bar stamped ``T`` samples
    ``[T, T + bar_duration)`` and its OHLCV is not knowable until
    ``T + bar_duration``. Visibility is therefore ``bar_end <= asof``, never
    ``bar_start <= asof`` — the same end-instant rule the engine's own bar
    index applies (``TradingEngine._bar_timestamps`` /
    ``bar_end_instant``). Equivalent to bisecting a shifted
    ``[t + bar_duration]`` list, without materialising it.
    """
    cutoff = asof - bar_duration
    if bar_starts and bar_starts[-1] <= cutoff:
        return len(bar_starts)
    return bisect.bisect_right(bar_starts, cutoff)


def _quote_volume_gap(view: SeriesView) -> bool:
    traded = view.traded_bars
    return bool(traded) and view.uncovered_traded_bars / traded > MAX_MISSING_SHARE_QUOTE_VOLUME


@dataclass(frozen=True)
class FfillPolicy:
    """How far ``_align_ffill`` carries an observation: ``max_age`` and ``fill_interior``."""

    max_age: timedelta | None
    fill_interior: bool
    native_period_floor: timedelta | None = None


def _aligned_bar_ffill_fast_path(
    view: SeriesView,
    cut: int,
    lookback: int,
    window_end: datetime,
    delta: timedelta,
) -> list[float] | None:
    """Return an exact O(1) slice when continuous BAR timestamps already match the grid."""
    if cut == 0:
        return [math.nan] * lookback
    if view.timestamps[cut - 1] != window_end - delta:
        return None
    if lookback == 1:
        return [view.values[cut - 1]]
    if cut >= lookback:
        start = cut - lookback
        if view.uniform_delta == delta and start >= view.uniform_start:
            return list(view.values[start:cut])
        return None
    if cut == 1 or (view.uniform_delta == delta and view.uniform_start == 0):
        return [math.nan] * (lookback - cut) + list(view.values[:cut])
    return None


def _align_ffill(
    grid_points: Sequence[datetime],
    series_ts: list[datetime],
    series_val: Sequence[float],
    asof_cut: int,
    policy: FfillPolicy,
) -> list[float]:
    """Forward-fill each observation onto grid points; leading slots stay NaN.

    ``policy.fill_interior`` carries an observation past ``max_age`` when a later VISIBLE
    observation (index below ``asof_cut``) exists, so only the past decides the value and
    nothing after the newest visible observation is filled beyond ``max_age``.

    ``policy.native_period_floor`` (set for ``Carry.one_native_period``) limits an observation to
    the gap that preceded it in the series (or the gap before that, if shorter), at least the floor.

    ``policy.max_age`` bounds how stale a carried observation may be (``slot - observation
    timestamp``); an older one yields NaN. ``None`` is unbounded.

    ``series_ts``/``series_val`` are the FULL native series and ``asof_cut`` is the
    as-of visibility bound into them: every search is capped at ``asof_cut``, which
    is the same search as bisecting the ``[:asof_cut]`` prefix without copying it.
    """
    max_age = policy.max_age
    out: list[float] = []
    floor = policy.native_period_floor
    for point in grid_points:
        idx = bisect.bisect_right(series_ts, point, 0, asof_cut)
        if idx > 0 and floor is not None:
            own_gap = series_ts[idx - 1] - series_ts[idx - 2] if idx > 1 else floor
            earlier_gap = series_ts[idx - 2] - series_ts[idx - 3] if idx > 2 else own_gap
            # A row after a hole carries as long as the cadence before the hole, not the hole.
            if point - series_ts[idx - 1] >= max(min(own_gap, earlier_gap), floor):
                idx = 0
        if idx > 0 and (
            max_age is None
            or point - series_ts[idx - 1] < max_age
            or (policy.fill_interior and idx < asof_cut)
        ):
            out.append(series_val[idx - 1])
        else:
            out.append(math.nan)
    return out


def _align_last_in_grid(
    grid_points: Sequence[datetime],
    lower_bounds: Sequence[datetime],
    series_ts: list[datetime],
    series_val: Sequence[float],
    asof_cut: int,
) -> list[float]:
    """Take the last observation strictly within each grid bucket ``(lower, point]``.

    ``lower_bounds[i]`` is the grid point preceding ``grid_points[i]``. Empty
    buckets are NaN and are NOT carried forward. ``asof_cut`` bounds every search
    exactly as it does in :func:`_align_ffill`.
    """
    out: list[float] = []
    for point, lower in zip(grid_points, lower_bounds, strict=False):
        hi = bisect.bisect_right(series_ts, point, 0, asof_cut)
        lo = bisect.bisect_right(series_ts, lower, 0, asof_cut)
        out.append(series_val[hi - 1] if hi > lo else math.nan)
    return out


def _align_sum_in_grid(
    grid_points: Sequence[datetime],
    lower_bounds: Sequence[datetime],
    series_ts: list[datetime],
    series_val: Sequence[float],
    asof_cut: int,
) -> list[float]:
    """Sum all observations within each grid bucket ``(lower, point]``.

    ``lower_bounds[i]`` is the grid point preceding ``grid_points[i]``. Empty
    buckets are ``0.0``. ``asof_cut`` bounds every search exactly as it does in
    :func:`_align_ffill`; the summed slice is one bucket wide, never the as-of
    prefix.
    """
    out: list[float] = []
    for point, lower in zip(grid_points, lower_bounds, strict=False):
        hi = bisect.bisect_right(series_ts, point, 0, asof_cut)
        lo = bisect.bisect_right(series_ts, lower, 0, asof_cut)
        out.append(float(sum(series_val[lo:hi])))
    return out


@dataclass(frozen=True)
class _SplitAlignContext:
    """Series and split-factor inputs for interval-verified aligned reads."""

    series_ts: list[datetime]
    series_val: Sequence[float]
    asof_cut: int
    factors: SplitFactors
    asof_end: date
    multiply: bool
    field_name: str = ""


def _split_slot_factor(ctx: _SplitAlignContext, filing_ts: datetime, point: datetime) -> float:
    ref_day = split_reference_day(ctx.field_name, filing_ts)
    point_day = point.date()
    slot_end = point_day if point_day < ctx.asof_end else ctx.asof_end
    if ctx.multiply:
        return ctx.factors.share_count_factor_for_interval(ref_day, slot_end)
    return ctx.factors.factor_for_interval(ref_day, slot_end)


def _align_split_ffill(
    grid_points: Sequence[datetime],
    policy: FfillPolicy,
    ctx: _SplitAlignContext,
) -> tuple[list[float], list[datetime]]:
    """Forward-fill a split-adjusted field, verifying factors across ``[filing, slot]``."""
    max_age = policy.max_age
    floor = policy.native_period_floor
    series_ts = ctx.series_ts
    series_val = ctx.series_val
    asof_cut = ctx.asof_cut
    out: list[float] = []
    unknown: list[datetime] = []
    for point in grid_points:
        idx = bisect.bisect_right(series_ts, point, 0, asof_cut)
        if idx > 0 and floor is not None:
            own_gap = series_ts[idx - 1] - series_ts[idx - 2] if idx > 1 else floor
            earlier_gap = series_ts[idx - 2] - series_ts[idx - 3] if idx > 2 else own_gap
            if point - series_ts[idx - 1] >= max(min(own_gap, earlier_gap), floor):
                idx = 0
        if idx > 0 and (
            max_age is None
            or point - series_ts[idx - 1] < max_age
            or (policy.fill_interior and idx < asof_cut)
        ):
            filing_ts = series_ts[idx - 1]
            factor = _split_slot_factor(ctx, filing_ts, point)
            if math.isnan(factor):
                unknown.append(filing_ts)
                out.append(math.nan)
            else:
                raw_v = series_val[idx - 1]
                out.append(raw_v * factor if ctx.multiply else raw_v / factor)
        else:
            out.append(math.nan)
    return out, unknown


def _align_split_last_in_grid(
    grid_points: Sequence[datetime],
    lower_bounds: Sequence[datetime],
    ctx: _SplitAlignContext,
) -> tuple[list[float], list[datetime]]:
    """``_align_last_in_grid`` with per-observation ``[filing, slot]`` split-factor verification."""
    out: list[float] = []
    unknown: list[datetime] = []
    for point, lower in zip(grid_points, lower_bounds, strict=False):
        hi = bisect.bisect_right(ctx.series_ts, point, 0, ctx.asof_cut)
        lo = bisect.bisect_right(ctx.series_ts, lower, 0, ctx.asof_cut)
        if hi <= lo:
            out.append(math.nan)
            continue
        filing_ts = ctx.series_ts[hi - 1]
        factor = _split_slot_factor(ctx, filing_ts, point)
        if math.isnan(factor):
            unknown.append(filing_ts)
            out.append(math.nan)
        else:
            raw_v = ctx.series_val[hi - 1]
            out.append(raw_v * factor if ctx.multiply else raw_v / factor)
    return out, unknown


def _align_split_sum_in_grid(
    grid_points: Sequence[datetime],
    lower_bounds: Sequence[datetime],
    ctx: _SplitAlignContext,
) -> tuple[list[float], list[datetime]]:
    """``_align_sum_in_grid`` with per-observation ``[filing, slot]`` split-factor verification."""
    out: list[float] = []
    unknown: list[datetime] = []
    for point, lower in zip(grid_points, lower_bounds, strict=False):
        hi = bisect.bisect_right(ctx.series_ts, point, 0, ctx.asof_cut)
        lo = bisect.bisect_right(ctx.series_ts, lower, 0, ctx.asof_cut)
        total = 0.0
        bucket_unknown = False
        for filing_ts, raw_v in zip(ctx.series_ts[lo:hi], ctx.series_val[lo:hi], strict=False):
            factor = _split_slot_factor(ctx, filing_ts, point)
            if math.isnan(factor):
                unknown.append(filing_ts)
                bucket_unknown = True
            else:
                total += raw_v * factor if ctx.multiply else raw_v / factor
        out.append(math.nan if bucket_unknown else total)
    return out, unknown

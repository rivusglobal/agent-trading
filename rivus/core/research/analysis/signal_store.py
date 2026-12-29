"""Signal Store

Product writes must provide a StorageBackend. In Rivus production that backend
is Postgres metadata with S3/object overflow, so signal persistence is durable
and visible to UI/chat workflows without a hidden local-filesystem fallback.
"""

import io
import json
import logging
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterator,
    List,
    Literal,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rivus.core.contracts.types import DatetimeSpan
from rivus.core.infra.numeric_coerce import to_int
from rivus.core.infra.storage.alpha_identity import (
    OwnerSegment,
    owned_alpha_storage_id,
    safe_alpha_component,
)
from rivus.core.infra.storage.backend_factory import StagedCache
from rivus.core.infra.storage.backend_hook import require_storage_backend_factory
from rivus.core.infra.storage.base import ConditionalWriteBackend, RangeReadBackend
from rivus.core.infra.storage.range_reads.file import (
    RangeReadFile,
    SparseParquetSource,
    SparseRangeFile,
    open_sparse_parquet_footer,
)
from rivus.core.market_data import paths as market_paths
from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.research.analysis.constant import (
    CALCULATION_RULES,
    COVERAGE_BATCH_ROWS,
    PAIR_CORRELATION_CHUNK_ROWS,
    PARQUET_COLUMN_BUFFER_BYTES,
    RANGE_READ_BUFFER_BYTES,
    SIGNAL_ROW_GROUP_CELLS,
)
from rivus.core.research.analysis.errors import SignalMetaMalformedError
from rivus.core.research.analysis.instrument_key import resolve_instrument_columns
from rivus.core.research.analysis.lineage_window import LineageWindow
from rivus.core.research.analysis.rank import average_ranks
from rivus.core.research.analysis.signal_artifact_identity import SignalArtifactIdentity
from rivus.core.research.analysis.signal_provenance import (
    WRITE_LINEAGE_FIELD,
    SignalWriteProvenance,
    latest_write_provenance,
    lineage_entry,
)
from rivus.core.research.analysis.signal_regeneration import (
    REGENERATION_META_FIELD,
    SignalRegeneration,
)
from rivus.core.research.analysis.signal_row_key import (
    SIGNAL_ROW_KEY_FIELD,
    SignalRowKey,
    SignalRowKeyConflictError,
    signal_row_key_from_meta,
)
from rivus.core.research.analysis.signal_score_coverage_view import SignalScoreCoverageView
from rivus.core.research.analysis.signal_write_hold import (
    WRITE_HOLD_META_FIELD,
    SignalWriteHeldError,
)
from rivus.core.research.features.family.registry import family_error, family_label
from rivus.core.research.features.field.chunked_panel import ChunkedPanel
from rivus.core.research.features.price_level import cross_sectional_spearman
from rivus.core.research.features.signal_definition import (
    SignalDefinition,
    SignalDefinitionMismatchError,
)
from rivus.core.research.features.signal_registry import SIGNAL_REGISTRY

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend

logger = logging.getLogger(__name__)

# <repo root>/data/signals
_DEFAULT_BASE_DIR = Path(__file__).parents[4] / "data" / "signals"

#: The two suffixes a signal artifact key may carry. Public because callers
#: outside this module need to name one (a backup copier, a rename tool) and
#: the alternative is a bare ``".meta.json"`` literal at each of them — which is
#: the replicated-convention defect this module now owns against.
SIGNAL_PARQUET_SUFFIX = ".parquet"
SIGNAL_META_SUFFIX = ".meta.json"
_SIGNALS_PREFIX = "signals"
#: The listing prefix every signal artifact key starts with — public for the
#: same reason as the suffixes (an inventory/migration tool must list it).
SIGNAL_KEY_PREFIX = f"{_SIGNALS_PREFIX}/"
#: Owned stems have exactly three segments after ``signals/``.
_OWNED_STEM_SEGMENTS = 3


class LegacySignalKeyError(ValueError):
    """A 2-segment (legacy) signal key was handed to an owned-key API."""


# Written together by one call, read back together — see RecordedEvaluation.
_EVALUATION_META_FIELDS: Tuple[str, ...] = (
    "evaluated_start",
    "evaluated_end",
    "produced_rows",
    "produced_first",
    "produced_last",
)
#: The INSTRUMENT axis of the same evaluated extent, written by the
#: same call from the same merged frame. Deliberately NOT folded into
#: ``_EVALUATION_META_FIELDS``: that tuple is validated all-or-nothing, and every
#: ``.meta.json`` written after the time fields but before these two carries the five time
#: fields and neither of these — folding them in would re-read those artifacts as
#: malformed.
_PRODUCED_INSTRUMENTS_FIELD = "produced_instruments"
_REQUESTED_INSTRUMENTS_FIELD = "requested_instruments"
#: The evaluator's declared ``lookback_bars``, so coverage can tell a
#: warm-up-late start from a real gap. Absent = written before the field existed.
_DECLARED_LOOKBACK_FIELD = "declared_lookback_bars"

#: The oldest ``CALCULATION_RULES`` any stored score was calculated with; absent = before 1.
_CALCULATION_RULES_FIELD = "calculation_rules"


class SignalCacheMissError(FileNotFoundError):
    """A signal artifact the child read is not in its staged cache.

    The parent stages exactly the keys a ``CombinedAlphaFamily`` declares AT
    CONSTRUCTION, so a family built lazily on first compute declares nothing and misses.
    Subclasses ``FileNotFoundError``.
    """


def _staged_cache_miss(key: str) -> SignalCacheMissError:
    """The one message: a staged-cache miss names the eager-construction rule."""
    return SignalCacheMissError(
        f"signal artifact {key!r} is not in the staged signal cache: for alpha-pool-entry "
        "sources the parent stages exactly the keys the strategy's CombinedAlphaFamily "
        "declares WHEN IT IS CONSTRUCTED. Construct the family in the strategy's __init__ "
        "(rivus.agents.research.strategy.templates does), never lazily on first "
        "compute()/target_intents()."
    )


def _signal_key(name: str) -> str:
    return f"{_SIGNALS_PREFIX}/{name}"


def signal_artifact_key(
    *,
    owner: OwnerSegment,
    worldview_id: str,
    alpha_id: str,
    suffix: str = SIGNAL_PARQUET_SUFFIX,
) -> str:
    """The full storage key for a signal artifact — the ONLY constructor."""
    return _signal_key(
        f"{_signal_artifact_stem(owner=owner, worldview_id=worldview_id, alpha_id=alpha_id)}{
            suffix
        }"
    )


def signal_stem_from_key(key: str) -> str:
    """Parse a full owned artifact key back to its storage stem — the ONLY parser.

    Exact inverse of :func:`signal_artifact_key`. Accepts only
    ``signals/<owner>/<worldview_id>/<alpha_id>`` with an optional known suffix.
    A 2-segment legacy key raises :class:`LegacySignalKeyError` (no dual-read).
    """
    prefix = f"{_SIGNALS_PREFIX}/"
    text = str(key)
    if not text.startswith(prefix):
        raise ValueError(
            f"signal artifact key {key!r} does not start with {prefix!r} — signal "
            "artifacts are keyed signals/<owner>/<worldview_id>/<alpha_id>"
        )
    stem = text[len(prefix) :]
    for suffix in (SIGNAL_PARQUET_SUFFIX, SIGNAL_META_SUFFIX):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    else:
        if "." in stem.rsplit("/", 1)[-1]:
            raise ValueError(
                f"signal artifact key {key!r} carries an unknown suffix — expected "
                f"{SIGNAL_PARQUET_SUFFIX!r}, {SIGNAL_META_SUFFIX!r} or none"
            )
    parts = stem.split("/")
    if len(parts) == 2 and all(parts):
        raise LegacySignalKeyError(
            f"signal artifact key {key!r} is a legacy stem "
            f"(got {stem!r}); owned keys have three segments"
        )
    if len(parts) != _OWNED_STEM_SEGMENTS or not all(parts):
        raise ValueError(
            f"signal artifact key {key!r} does not name an "
            f"<owner>/<worldview_id>/<alpha_id> stem (got {stem!r})"
        )
    return stem


def owned_signal_key_for_marker(
    *,
    owner: OwnerSegment,
    worldview_id: str,
    alpha_id: str,
    signal_store_path: str | None,
) -> str:
    """The owned key to read for a pool row, the ONLY place the stored marker is looked at.

    ``signal_store_path`` is a forgeable "was persisted" marker, never a location
    (legacy rows keep 2-segment values): the key comes from trusted owner, worldview and
    alpha. An empty marker raises.
    """
    if not signal_store_path:
        raise ValueError(
            f"alpha {alpha_id!r} in worldview {worldview_id!r} has no signal_store_path "
            "marker — no signal was persisted"
        )
    return signal_artifact_key(owner=owner, worldview_id=worldview_id, alpha_id=alpha_id)


def get_signal_storage_backend() -> "StorageBackend":
    """The backend alpha signal artifacts are read through: the ONLY resolver.

    The isolated strategy child has no credentials, so the parent pre-stages declared
    parquets and sets ``RIVUS_SIGNAL_CACHE_ROOT`` (not the re-uploaded artifacts
    subtree).
    """

    local_root = market_paths.signal_cache_local_root()
    if local_root is not None:
        return require_storage_backend_factory().staged_cache_backend(
            Path(local_root), _staged_cache_miss
        )
    return market_paths.get_storage_backend()


@dataclass(frozen=True)
class EvaluatedSpan:
    """The window an evaluation was ASKED to run over, as a recorded fact.

    Distinct from the frame's index bounds (late bars, grid points below
    ``MIN_INSTRUMENTS``), and not reconstructable from the parquet; only it answers
    "was this alpha evaluated over my window".
    """

    start: pd.Timestamp
    end: pd.Timestamp

    def contains(self, start: pd.Timestamp, end: pd.Timestamp) -> bool:
        return self.start <= _to_utc(start) and self.end >= _to_utc(end)


@dataclass(frozen=True)
class RecordedEvaluation:
    """One evaluation's record: the requested span and what it produced, written together in the
    same ``.meta.json`` from the same frame.

    A reader trusting ``span`` must first establish that the meta describes THIS parquet: bounds
    containment cannot (late start and destroyed history look alike), equality of row count and
    both bounds can. Not caught: an interior mutation preserving all three (no content hash).
    The parquet and meta are not written atomically, so a mismatched pair is reachable.
    """

    span: EvaluatedSpan
    produced_rows: int
    produced_first: pd.Timestamp
    produced_last: pd.Timestamp

    def describes(
        self,
        *,
        n_bars: int,
        coverage_start: Optional[pd.Timestamp],
        coverage_end: Optional[pd.Timestamp],
    ) -> bool:
        """Whether the parquet as it stands NOW is what this record produced."""
        if coverage_start is None or coverage_end is None:
            return False
        return (
            n_bars == self.produced_rows
            and _to_utc(coverage_start) == self.produced_first
            and _to_utc(coverage_end) == self.produced_last
        )


@dataclass(frozen=True)
class EvaluatedCrossSection:
    """The INSTRUMENT axis of one evaluation's extent (as :class:`RecordedEvaluation` is the
    time axis): the columns cannot say "asked for but unproducible" from "never asked".

    ``requested is None`` (backtest ``ReportWriter`` or older artifact) authorises
    nothing.
    """

    requested: Optional[Tuple[str, ...]]
    produced: Tuple[str, ...]


class SignalCoverageWouldNarrowError(RuntimeError):
    """Raised when a signal write would leave the artifact with fewer bars."""

    def __init__(
        self,
        *,
        worldview_id: str,
        alpha_id: str,
        existing: DatetimeSpan,
        incoming: DatetimeSpan,
        dropped: pd.DatetimeIndex,
    ) -> None:
        self.worldview_id = worldview_id
        self.alpha_id = alpha_id
        self.existing_start = existing.start
        self.existing_end = existing.end
        self.incoming_start = incoming.start
        self.incoming_end = incoming.end
        self.n_dropped = len(dropped)
        self.first_dropped = _to_utc(dropped.min())
        super().__init__(
            f"refusing to overwrite signals for {worldview_id}/{alpha_id}: the frame about "
            f"to be written covers [{incoming.start.isoformat()}, {incoming.end.isoformat()}] "
            f"but would DROP {self.n_dropped} timestamp(s) the persisted parquet already has, "
            f"first at {self.first_dropped.isoformat()} (persisted spans "
            f"[{existing.start.isoformat()}, {existing.end.isoformat()}]) — a write may "
            "only grow persisted coverage, never narrow it. Endpoints alone are not coverage: "
            "a frame keeping only the first and last bar would pass a bounds check while "
            "deleting everything between. Nothing was deleted."
        )


def refuse_narrowing_signal_overwrite(
    *,
    owner: OwnerSegment,
    worldview_id: str,
    alpha_id: str,
    incoming_timestamps: Sequence[Union[datetime, str]],
    backend: "StorageBackend",
) -> None:
    """Raise unless the incoming frame contains every persisted timestamp.

    Set containment, not endpoints: an endpoint check once deleted interior bars.
    :func:`save_signal_scores` merges and needs no check; the backfill script that writes
    a new ``.refresh-`` stem and repoints the row does.
    """
    existing = load_signal_score_frame(
        _signal_artifact_stem(owner=owner, worldview_id=worldview_id, alpha_id=alpha_id),
        backend=backend,
    )
    if existing is None or existing.empty:
        return
    existing_index = pd.DatetimeIndex(pd.to_datetime(pd.Index(existing.index), utc=True))
    incoming_index = pd.DatetimeIndex(pd.to_datetime(pd.Index(list(incoming_timestamps)), utc=True))
    dropped = existing_index.difference(incoming_index)
    if dropped.empty:
        return
    raise SignalCoverageWouldNarrowError(
        worldview_id=worldview_id,
        alpha_id=alpha_id,
        existing=DatetimeSpan(_to_utc(existing_index.min()), _to_utc(existing_index.max())),
        incoming=DatetimeSpan(_to_utc(incoming_index.min()), _to_utc(incoming_index.max())),
        dropped=dropped,
    )


def _to_utc(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _with_utc_index(df: pd.DataFrame) -> pd.DataFrame:
    """``df`` with a sorted UTC ``timestamp`` index: both sides of the union must share the
    dtype or ``combine_first`` keeps two spellings of one bar.
    """
    out = df.copy()
    out.index = pd.DatetimeIndex(pd.to_datetime(pd.Index(out.index), utc=True), name="timestamp")
    return out.sort_index()


def _signal_artifact_stem(
    *,
    owner: OwnerSegment,
    worldview_id: str,
    alpha_id: str,
) -> str:
    if not str(worldview_id or "").strip():
        raise ValueError("worldview_id is required for signal score persistence")
    if not str(alpha_id or "").strip():
        raise ValueError("alpha_id is required for signal score persistence")
    return owned_alpha_storage_id(owner=owner, worldview_id=worldview_id, alpha_id=alpha_id)


def worldview_has_persisted_signals(
    *,
    owner: OwnerSegment,
    worldview_id: str,
    backend: "StorageBackend",
) -> bool:
    """Return True when any signal artifact is stored under ``owner``/``worldview_id``."""
    if not str(worldview_id or "").strip():
        raise ValueError("worldview_id is required to check for persisted signals")
    prefix = f"{_SIGNALS_PREFIX}/{owner.encoded}/{safe_alpha_component(worldview_id)}/"
    return bool(backend.list_keys(prefix))


_SOURCE_REF_ROOT = "alpha-source-versions"


def _same_source_version(existing_ref: str, incoming_ref: str) -> bool:
    """True when both are alpha source refs for the same owner
    and version id but a different slug.
    """
    parts = [ref.split("/") for ref in (existing_ref, incoming_ref)]
    if any(len(p) != 5 or p[0] != _SOURCE_REF_ROOT or p[4] != "meta" for p in parts):
        return False
    return parts[0][1] == parts[1][1] and parts[0][3] == parts[1][3]


def _same_family_label(existing: str, incoming: str) -> bool:
    """True when both name the same family: a meta written before family ids holds the dotted
    ``module:Class`` spelling of the label an eval now stamps."""
    return (
        family_error(existing) is None
        and family_error(incoming) is None
        and family_label(existing) == family_label(incoming)
    )


@dataclass(frozen=True)
class _PriorSignalState:
    """What an already-persisted signal artifact's meta records, before this write."""

    evaluation: Optional[RecordedEvaluation]
    cross_section: Optional[EvaluatedCrossSection]
    lineage: List[Dict[str, object]]
    row_key: Optional[SignalRowKey]
    lookback: Optional[int]
    regeneration: Optional[Dict[str, object]]
    calculation_rules: int


def _validate_save_inputs(
    definition: Optional[SignalDefinition],
    signal_scores: List[Tuple[datetime, Dict[str, float]]],
    bar_frequency: str,
    declared_lookback_bars: Optional[int],
) -> None:
    if definition is None:
        raise ValueError("definition is required for signal score persistence")
    if not signal_scores:
        raise ValueError("signal_scores must be non-empty for signal score persistence")
    if not str(bar_frequency or "").strip():
        raise ValueError("bar_frequency is required for signal score persistence")
    if declared_lookback_bars is not None and declared_lookback_bars < 1:
        raise ValueError(f"declared_lookback_bars must be >= 1, got {declared_lookback_bars}")


def _load_prior_state(
    backend: "StorageBackend",
    meta_key: str,
    stem: str,
    definition: SignalDefinition,
    replace_held: Optional[str],
) -> Tuple[_PriorSignalState, SignalDefinition]:
    """Read the artifact's existing meta (if any) and reconcile ``definition`` with it."""
    if not backend.exists(meta_key):
        if replace_held is not None:
            raise SignalWriteHeldError(stem, f"no artifact (expected hold {replace_held!r})")
        return _PriorSignalState(None, None, [], None, None, None, 0), definition
    existing_meta = json.loads(backend.read_bytes(meta_key))
    held = existing_meta[WRITE_HOLD_META_FIELD] if WRITE_HOLD_META_FIELD in existing_meta else None
    if WRITE_HOLD_META_FIELD in existing_meta and held != replace_held:
        raise SignalWriteHeldError(stem, str(held))
    if replace_held is not None and held is None:
        raise SignalWriteHeldError(stem, f"not held (expected hold {replace_held!r})")
    existing_formula = existing_meta.get("formula_string", "")
    if _same_source_version(existing_formula, definition.formula_string):
        # The stem is the content hash, so the same version under another slug is the
        # same signal: the first writer's name and source ref stay its identity.
        definition = replace(
            definition, name=existing_meta["name"], formula_string=existing_formula
        )
    elif existing_formula != definition.formula_string and not _same_family_label(
        existing_formula, definition.formula_string
    ):
        raise SignalDefinitionMismatchError(
            f"Existing .meta.json for alpha {stem} has formula_string="
            f"{existing_formula!r} but definition has {definition.formula_string!r}"
        )
    prior = _PriorSignalState(
        evaluation=_recorded_evaluation_from_meta(existing_meta, meta_key),
        cross_section=_cross_section_from_meta(existing_meta),
        lineage=list(existing_meta.get(WRITE_LINEAGE_FIELD) or []),
        row_key=signal_row_key_from_meta(existing_meta),
        lookback=existing_meta.get(_DECLARED_LOOKBACK_FIELD),
        regeneration=existing_meta.get(REGENERATION_META_FIELD),
        calculation_rules=_calculation_rules_of(existing_meta.get(_CALCULATION_RULES_FIELD)),
    )
    return prior, definition


def _merge_with_persisted(
    incoming: pd.DataFrame,
    persisted: Optional[pd.DataFrame],
    worldview_id: str,
    alpha_id: str,
    *,
    replace: bool,
) -> Tuple[pd.DataFrame, bool]:
    """Union ``incoming`` with what is persisted; returns ``(merged, parquet_changed)``.

    ``replace``: ``incoming`` becomes the frame, but only if it still has every timestamp and
    instrument the persisted one has (a replay narrower than the stored extent is refused).
    """
    if persisted is None or persisted.empty:
        return incoming, True
    persisted = _with_utc_index(persisted)
    if replace:
        dropped = persisted.index.difference(incoming.index)
        if not dropped.empty:
            raise SignalCoverageWouldNarrowError(
                worldview_id=str(worldview_id),
                alpha_id=str(alpha_id),
                existing=DatetimeSpan(
                    _to_utc(persisted.index.min()), _to_utc(persisted.index.max())
                ),
                incoming=DatetimeSpan(_to_utc(incoming.index.min()), _to_utc(incoming.index.max())),
                dropped=dropped,
            )
        lost = persisted.columns.difference(incoming.columns)
        if len(lost):
            raise ValueError(
                f"refusing to replace signals for {worldview_id}/{alpha_id}: the incoming frame "
                f"has no column for {sorted(map(str, lost))}"
            )
        return incoming.sort_index(), True
    # ``incoming.combine_first(persisted)``: the incoming value wins on every
    # overlapping cell it actually scored, persisted supplies every cell only
    # it has, and the result's index/columns are the union of both.
    merged = incoming.combine_first(persisted).sort_index()
    dropped = persisted.index.difference(merged.index)
    if not dropped.empty:
        # Structurally unreachable for a union — asserted rather than trusted,
        # because the cost of being wrong here is the silent deletion of an
        # accepted alpha's coverage, which has happened before.
        raise SignalCoverageWouldNarrowError(
            worldview_id=str(worldview_id),
            alpha_id=str(alpha_id),
            existing=DatetimeSpan(_to_utc(persisted.index.min()), _to_utc(persisted.index.max())),
            incoming=DatetimeSpan(_to_utc(merged.index.min()), _to_utc(merged.index.max())),
            dropped=dropped,
        )
    if merged.equals(persisted):
        # The union added nothing: this evaluation is wholly contained in
        # what is already stored. Leave the parquet object untouched (the
        # earned version of the older skip-if-exists) — the meta below
        # is still restamped, because the recorded span may have grown even
        # when the frame did not.
        return persisted, False
    return merged, True


def _identity_meta(worldview_id: str, alpha_id: str, bar_frequency: str) -> Dict[str, object]:
    return {
        "worldview_id": str(worldview_id),
        "alpha_id": str(alpha_id),
        "bar_frequency": str(bar_frequency).strip(),
    }


def _definition_meta(
    definition: SignalDefinition, code_version: Optional[str], written_at: datetime
) -> Dict[str, object]:
    return {
        "formula_hash": definition.formula_hash,
        "name": definition.name,
        "formula_string": definition.formula_string,
        "description": definition.description,
        "family": definition.family,
        "params": list(definition.params),
        "code_version": code_version,
        "created_at": written_at.isoformat(),
    }


def _lineage_window(
    evaluated_span: Optional["EvaluatedSpan"], requested_instruments: Optional[Sequence[str]]
) -> LineageWindow:
    return LineageWindow(
        evaluated_start=(_to_utc(evaluated_span.start) if evaluated_span is not None else None),
        evaluated_end=(_to_utc(evaluated_span.end) if evaluated_span is not None else None),
        requested_instruments=requested_instruments,
    )


def _extent_meta(span: Optional["EvaluatedSpan"], merged: pd.DataFrame) -> Dict[str, object]:
    """Accumulated request span and what the merged parquet now holds, plus its instruments."""
    return _extent_meta_from_bounds(
        span,
        produced_rows=int(len(merged.index)),
        produced_first=_to_utc(merged.index.min()),
        produced_last=_to_utc(merged.index.max()),
        produced_instruments=sorted(str(column) for column in merged.columns),
    )


def _extent_meta_from_bounds(
    span: Optional["EvaluatedSpan"],
    *,
    produced_rows: int,
    produced_first: pd.Timestamp,
    produced_last: pd.Timestamp,
    produced_instruments: Sequence[str],
) -> Dict[str, object]:
    """Accumulated request span and produced bounds without requiring a dense frame."""
    meta: Dict[str, object] = {}
    if span is not None:
        meta["evaluated_start"] = span.start.isoformat()
        meta["evaluated_end"] = span.end.isoformat()
        meta["produced_rows"] = int(produced_rows)
        meta["produced_first"] = _to_utc(produced_first).isoformat()
        meta["produced_last"] = _to_utc(produced_last).isoformat()
    meta[_PRODUCED_INSTRUMENTS_FIELD] = sorted(str(column) for column in produced_instruments)
    return meta


def _calculation_rules_of(recorded: object) -> int:
    """``None``: written before the number existed."""
    return 0 if recorded is None else to_int(recorded)


def _score_count(chunks: Sequence[pd.DataFrame]) -> int:
    return sum(int(chunk.count().sum()) for chunk in chunks)


def _calculation_rules_after(prior: _PriorSignalState, *, every_score_is_new: bool) -> int:
    """One score kept from an earlier write keeps that write's number for the whole signal."""
    return (
        CALCULATION_RULES if every_score_is_new else min(prior.calculation_rules, CALCULATION_RULES)
    )


def _carried_meta(
    prior: _PriorSignalState,
    recorded_row_key: Optional[SignalRowKey],
    declared_lookback_bars: Optional[int],
    requested_instruments: Optional[Sequence[str]],
) -> Dict[str, object]:
    """Row key, declared lookback and requested cross-section, carried over when unset."""
    meta: Dict[str, object] = {}
    if recorded_row_key is not None:
        meta[SIGNAL_ROW_KEY_FIELD] = recorded_row_key.value
    recorded_lookback = (
        declared_lookback_bars if declared_lookback_bars is not None else prior.lookback
    )
    if recorded_lookback is not None:
        meta[_DECLARED_LOOKBACK_FIELD] = int(recorded_lookback)
    requested = _union_requested_instruments(prior.cross_section, requested_instruments)
    if requested is not None:
        meta[_REQUESTED_INSTRUMENTS_FIELD] = list(requested)
    return meta


@dataclass(frozen=True)
class SignalWrite:
    """Where one ``save_signal_scores`` call writes and what it records about the write.

    Every field has the meaning, and the required-and-nullable contract, documented on
    :func:`save_signal_scores`; the nullable ones carry no default so a writer must decide.
    """

    backend: "StorageBackend"
    owner: OwnerSegment
    worldview_id: str
    alpha_id: str
    bar_frequency: str
    evaluated_span: Optional[EvaluatedSpan]
    requested_instruments: Optional[Sequence[str]]
    provenance: Optional[SignalWriteProvenance]
    row_key: Optional[SignalRowKey]
    code_version: Optional[str]
    declared_lookback_bars: Optional[int] = None
    regeneration: Optional[SignalRegeneration] = None
    #: The hold reason this write replaces and lifts. ``None``: a write refuses a held artifact
    #: and unions with what is stored. Set: the artifact must be held for exactly this reason,
    #: the incoming scores REPLACE the stored ones (stale old cells are never kept) and the new
    #: meta carries no hold, in the same write.
    replace_held: Optional[str] = None


def set_signal_write_hold(
    *,
    owner: OwnerSegment,
    worldview_id: str,
    alpha_id: str,
    reason: Optional[str],
    backend: "ConditionalWriteBackend",
) -> None:
    """Hold the artifact against score writes (``reason``) or lift the hold (``None``).

    Compare-and-swap on the meta; an alpha with no artifact raises ``FileNotFoundError``.
    """
    stem = _signal_artifact_stem(owner=owner, worldview_id=worldview_id, alpha_id=alpha_id)
    meta_key = _signal_key(f"{stem}{SIGNAL_META_SUFFIX}")
    raw, version = backend.read_bytes_with_version(meta_key)
    meta = json.loads(raw)
    if reason is None:
        meta.pop(WRITE_HOLD_META_FIELD, None)
    else:
        meta[WRITE_HOLD_META_FIELD] = reason
    backend.write_bytes_if_match(meta_key, json.dumps(meta, indent=2).encode(), version)


def signal_write_hold(
    *, owner: OwnerSegment, worldview_id: str, alpha_id: str, backend: "ConditionalWriteBackend"
) -> Optional[str]:
    """The reason the artifact is held, or ``None``."""
    stem = _signal_artifact_stem(owner=owner, worldview_id=worldview_id, alpha_id=alpha_id)
    raw, _ = backend.read_bytes_with_version(_signal_key(f"{stem}{SIGNAL_META_SUFFIX}"))
    meta = json.loads(raw)
    return meta[WRITE_HOLD_META_FIELD] if WRITE_HOLD_META_FIELD in meta else None


def save_signal_scores(
    signal_scores: List[Tuple[datetime, Dict[str, float]]],
    definition: SignalDefinition,
    write: SignalWrite,
) -> str:
    """Save signal scores to durable backend storage (product callers pass the configured
    ``StorageBackend``; no local-path fallback).

    GROW-ONLY, and the single owner of that invariant: the UNION of persisted and incoming is
    written, incoming wins overlapping cells, and no flag skips it.

    Every meta argument is REQUIRED so a writer must decide; absence in an older ``.meta.json``
    means only "written before the field existed", never an error or a value.

    - ``bar_frequency``: stamped top-level (scores are frequency-determined); readers of older
      metas resolve it from the worldview.
    - ``evaluated_span`` (nullable): the requested window, the only way to tell "never evaluated
      there" from "scores start later". ``None``: nothing to record, never erases. See
      :func:`load_recorded_evaluation`.
    - ``requested_instruments`` (nullable): same contract for instruments; stamps the union of
      requests and ``produced_instruments``, separating unproducible from never requested. See
      :func:`load_evaluated_cross_section`.
    - ``provenance`` (nullable): digest of input bars and evaluator code, APPENDED to
      ``write_lineage``; ``None`` records null digests, never inherits.
    - ``row_key`` (nullable :class:`SignalRowKey`): whether a timestamp is ``BAR_START`` or
      ``AS_OF`` (as-of readers need it to avoid a one-bar look-ahead). ``None`` keeps the record;
      a contradiction raises :class:`SignalRowKeyConflictError`.
    - ``declared_lookback_bars`` (optional): evaluator lookback, explains a warm-up-late start;
      ``None`` keeps the recorded one.

    The ``produced_*`` meta fields prove the parquet is still the one the record describes.
    """
    backend, owner, worldview_id, alpha_id = (
        write.backend,
        write.owner,
        write.worldview_id,
        write.alpha_id,
    )
    bar_frequency, row_key, code_version = write.bar_frequency, write.row_key, write.code_version
    evaluated_span, requested_instruments = write.evaluated_span, write.requested_instruments
    provenance, regeneration = write.provenance, write.regeneration
    declared_lookback_bars = write.declared_lookback_bars
    _validate_save_inputs(definition, signal_scores, bar_frequency, declared_lookback_bars)

    stem = _signal_artifact_stem(owner=owner, worldview_id=worldview_id, alpha_id=alpha_id)
    parquet_key = _signal_key(f"{stem}{SIGNAL_PARQUET_SUFFIX}")
    meta_key = _signal_key(f"{stem}{SIGNAL_META_SUFFIX}")

    prior, definition = _load_prior_state(backend, meta_key, stem, definition, write.replace_held)
    if row_key is not None and prior.row_key is not None and row_key is not prior.row_key:
        raise SignalRowKeyConflictError(stem=stem, recorded=prior.row_key, incoming=row_key)
    recorded_row_key = row_key or prior.row_key

    records = {}
    for ts, scores in signal_scores:
        records[ts] = scores
    incoming = _with_utc_index(pd.DataFrame.from_dict(records, orient="index"))

    persisted = load_signal_score_frame(stem, backend=backend)
    merged, parquet_changed = _merge_with_persisted(
        incoming, persisted, worldview_id, alpha_id, replace=write.replace_held is not None
    )

    if parquet_changed:
        buf = io.BytesIO()
        merged.to_parquet(buf)
        backend.write_bytes(parquet_key, buf.getvalue())

    written_at = datetime.now(tz=timezone.utc)
    meta = {
        **_identity_meta(worldview_id, alpha_id, bar_frequency),
        **_definition_meta(definition, code_version, written_at),
        WRITE_LINEAGE_FIELD: prior.lineage
        + [
            lineage_entry(
                provenance,
                written_at=written_at,
                code_version=code_version,
                window=_lineage_window(evaluated_span, requested_instruments),
            )
        ],
    }
    meta.update(_extent_meta(_union_span(prior.evaluation, evaluated_span), merged))
    meta.update(
        _carried_meta(prior, recorded_row_key, declared_lookback_bars, requested_instruments)
    )
    # ``merged`` is a union: one value more than ``incoming`` is a value of an earlier write.
    meta[_CALCULATION_RULES_FIELD] = _calculation_rules_after(
        prior, every_score_is_new=_score_count([merged]) == _score_count([incoming])
    )
    if prior.regeneration is not None:
        # A later write must not launder a regenerated artifact into an admitted one.
        meta[REGENERATION_META_FIELD] = prior.regeneration
    elif regeneration is not None:
        # Written by the SAME call that creates the parquet, so a crash cannot leave an
        # unlabelled regenerated artifact.
        meta[REGENERATION_META_FIELD] = regeneration.to_meta()
    backend.write_bytes(meta_key, json.dumps(meta, indent=2).encode())

    SIGNAL_REGISTRY.register(definition)

    return stem


def _normalize_panel_chunks(panel: ChunkedPanel) -> Tuple[List[pd.DataFrame], List[str]]:
    """Drop all-NaN rows/columns, UTC-index, and deduplicate overlapping chunks cleanly."""
    cleaned: List[pd.DataFrame] = []
    for raw in panel.chunks:
        if not len(raw):
            continue
        non_empty = raw.dropna(how="all").dropna(axis=1, how="all")
        if non_empty.empty:
            continue
        indexed = _with_utc_index(non_empty)
        indexed = indexed.loc[~indexed.index.duplicated(keep="last")]
        cleaned.append(indexed)
    if not cleaned:
        return [], []
    deduped = ChunkedPanel.concat_panels(ChunkedPanel(tuple(cleaned)))
    out_chunks = [c for c in deduped.chunks if len(c)]
    cols: Dict[str, None] = {}
    for chunk in out_chunks:
        for col in chunk.columns:
            cols[str(col)] = None
    return out_chunks, list(cols)


def _write_chunks_to_parquet(
    chunks: Sequence[pd.DataFrame], columns: Sequence[str]
) -> Tuple[bytes, int, pd.Timestamp, pd.Timestamp]:
    """Stream ``chunks`` into a wide pandas-compatible parquet, coalesced into row groups of
    about ``SIGNAL_ROW_GROUP_CELLS`` cells."""
    template = pd.DataFrame(
        {col: pd.Series(dtype=np.float64) for col in columns},
        index=pd.DatetimeIndex([], tz="UTC", name="timestamp"),
    )
    schema = pa.Table.from_pandas(template).schema
    buf = io.BytesIO()
    produced_rows = 0
    produced_first: Optional[pd.Timestamp] = None
    produced_last: Optional[pd.Timestamp] = None
    group_rows = max(1, SIGNAL_ROW_GROUP_CELLS // max(1, len(columns)))
    pending: List[pd.DataFrame] = []
    pending_rows = 0
    with pq.ParquetWriter(buf, schema, compression="snappy") as writer:
        for chunk in chunks:
            if not len(chunk):
                continue
            wide = chunk.reindex(columns=columns).astype(np.float64)
            wide.index.name = "timestamp"
            pending.append(wide)
            pending_rows += len(wide)
            if pending_rows >= group_rows:
                writer.write_table(pa.Table.from_pandas(pd.concat(pending), schema=schema))
                pending, pending_rows = [], 0
            produced_rows += len(wide)
            lo = pd.Timestamp(wide.index[0])
            hi = pd.Timestamp(wide.index[-1])
            produced_first = lo if produced_first is None or lo < produced_first else produced_first
            produced_last = hi if produced_last is None or hi > produced_last else produced_last
        if pending:
            writer.write_table(pa.Table.from_pandas(pd.concat(pending), schema=schema))
    if produced_first is None or produced_last is None:
        raise ValueError("cannot write an empty signal panel to parquet")
    return buf.getvalue(), produced_rows, produced_first, produced_last


def _load_parquet_chunks_from_backend(backend: "StorageBackend", parquet_key: str) -> ChunkedPanel:
    """Read a signal parquet one row group / batch at a time, dropping all-NaN columns per chunk."""
    chunks: List[pd.DataFrame] = []
    with _open_backend_score_parquet(backend, parquet_key) as source:
        parquet_file = pq.ParquetFile(source, buffer_size=PARQUET_COLUMN_BUFFER_BYTES)
        for group in range(parquet_file.num_row_groups):
            for batch in parquet_file.iter_batches(
                batch_size=COVERAGE_BATCH_ROWS,
                row_groups=[group],
                use_threads=False,
            ):
                frame = _indexed_score_frame(batch.to_pandas())
                non_empty = frame.dropna(how="all").dropna(axis=1, how="all")
                if not non_empty.empty:
                    chunks.append(non_empty)
    return ChunkedPanel(tuple(chunks))


def _parquet_timestamps_from_backend(
    backend: "StorageBackend", parquet_key: str
) -> pd.DatetimeIndex:
    """Read only the UTC timestamp index of a stored signal parquet (zero float columns loaded)."""
    parts: List[pd.DatetimeIndex] = []
    with _open_backend_score_parquet(backend, parquet_key) as source:
        parquet_file = pq.ParquetFile(source, buffer_size=PARQUET_COLUMN_BUFFER_BYTES)
        names = list(parquet_file.schema_arrow.names)
        index_name = next((name for name in names if name in _PARQUET_INDEX_COLUMNS), None)
        if index_name is None:
            return pd.DatetimeIndex([], tz="UTC", name="timestamp")
        for group in range(parquet_file.num_row_groups):
            for batch in parquet_file.iter_batches(
                batch_size=COVERAGE_BATCH_ROWS,
                row_groups=[group],
                columns=[index_name],
                use_threads=False,
            ):
                parts.append(
                    pd.DatetimeIndex(
                        pd.to_datetime(batch.column(0).to_pandas(), utc=True), name="timestamp"
                    )
                )
    if not parts:
        return pd.DatetimeIndex([], tz="UTC", name="timestamp")
    return parts[0].append(parts[1:]) if len(parts) > 1 else parts[0]


def _all_timestamps(chunks: Sequence[pd.DataFrame]) -> pd.DatetimeIndex:
    if not chunks:
        return pd.DatetimeIndex([], tz="UTC", name="timestamp")
    indexes = [pd.DatetimeIndex(c.index) for c in chunks if len(c)]
    if not indexes:
        return pd.DatetimeIndex([], tz="UTC", name="timestamp")
    return indexes[0].append(indexes[1:]) if len(indexes) > 1 else indexes[0]


def _validate_chunk_replacement(
    persisted_ts: pd.DatetimeIndex,
    persisted_cols: List[str],
    incoming_ts: pd.DatetimeIndex,
    incoming_cols: List[str],
    write: SignalWrite,
) -> None:
    dropped = persisted_ts.difference(incoming_ts)
    if not dropped.empty:
        raise SignalCoverageWouldNarrowError(
            worldview_id=str(write.worldview_id),
            alpha_id=str(write.alpha_id),
            existing=DatetimeSpan(_to_utc(persisted_ts.min()), _to_utc(persisted_ts.max())),
            incoming=DatetimeSpan(_to_utc(incoming_ts.min()), _to_utc(incoming_ts.max())),
            dropped=dropped,
        )
    lost = set(persisted_cols) - set(incoming_cols)
    if lost:
        raise ValueError(
            f"refusing to replace signals for {write.worldview_id}/{write.alpha_id}: "
            f"the incoming frame has no column for {sorted(lost)}"
        )


def _flush_chunk_overlap_group(
    group_per: List[pd.DataFrame],
    group_inc: List[pd.DataFrame],
) -> Tuple[List[pd.DataFrame], bool]:
    if not group_per and not group_inc:
        return [], False
    if not group_inc:
        return list(group_per), False
    if not group_per:
        return list(group_inc), True
    per_df = pd.concat(group_per).sort_index(kind="stable")
    inc_df = pd.concat(group_inc).sort_index(kind="stable")
    combined = inc_df.combine_first(per_df).sort_index()
    all_group_cols = sorted(set(map(str, combined.columns)) | set(map(str, per_df.columns)))
    changed = not combined.reindex(columns=all_group_cols).equals(
        per_df.reindex(columns=all_group_cols)
    )
    return [combined.dropna(axis=1, how="all")], changed


def _combine_overlapping_chunk_groups(
    persisted_chunks: List[pd.DataFrame],
    incoming_chunks: List[pd.DataFrame],
) -> Tuple[List[pd.DataFrame], bool]:
    # Partition (persisted, incoming) chunks into disjoint time groups so combine_first only runs
    # on chunks whose spans actually intersect.
    tagged: List[Tuple[pd.Timestamp, pd.Timestamp, bool, pd.DataFrame]] = [
        (pd.Timestamp(c.index[0]), pd.Timestamp(c.index[-1]), False, c) for c in persisted_chunks
    ] + [(pd.Timestamp(c.index[0]), pd.Timestamp(c.index[-1]), True, c) for c in incoming_chunks]
    tagged.sort(key=lambda item: (item[0], item[2]))

    merged_chunks: List[pd.DataFrame] = []
    parquet_changed = False
    group_per: List[pd.DataFrame] = []
    group_inc: List[pd.DataFrame] = []
    group_max: Optional[pd.Timestamp] = None

    for lo, hi, is_inc, chunk in tagged:
        if (group_per or group_inc) and group_max is not None and lo > group_max:
            flushed, changed = _flush_chunk_overlap_group(group_per, group_inc)
            merged_chunks.extend(flushed)
            parquet_changed = parquet_changed or changed
            group_per, group_inc, group_max = [], [], None
        (group_inc if is_inc else group_per).append(chunk)
        group_max = hi if group_max is None or hi > group_max else group_max

    flushed, changed = _flush_chunk_overlap_group(group_per, group_inc)
    merged_chunks.extend(flushed)
    return merged_chunks, parquet_changed or changed


def _merge_chunked_with_persisted(
    incoming_chunks: List[pd.DataFrame],
    incoming_cols: List[str],
    write: SignalWrite,
    parquet_key: str,
) -> Tuple[List[pd.DataFrame], List[str], bool]:
    """Chunk-wise counterpart of :func:`_merge_with_persisted`."""
    if not write.backend.exists(parquet_key):
        return incoming_chunks, incoming_cols, True
    persisted_panel = _load_parquet_chunks_from_backend(write.backend, parquet_key)
    persisted_chunks, persisted_cols = _normalize_panel_chunks(persisted_panel)
    if not persisted_chunks:
        return incoming_chunks, incoming_cols, True

    persisted_ts = _all_timestamps(persisted_chunks)
    incoming_ts = _all_timestamps(incoming_chunks)
    if write.replace_held:
        _validate_chunk_replacement(persisted_ts, persisted_cols, incoming_ts, incoming_cols, write)
        return incoming_chunks, incoming_cols, True

    merged_chunks, parquet_changed = _combine_overlapping_chunk_groups(
        persisted_chunks, incoming_chunks
    )
    merged_ts = _all_timestamps(merged_chunks)
    dropped = persisted_ts.difference(merged_ts)
    if not dropped.empty:
        raise SignalCoverageWouldNarrowError(
            worldview_id=str(write.worldview_id),
            alpha_id=str(write.alpha_id),
            existing=DatetimeSpan(_to_utc(persisted_ts.min()), _to_utc(persisted_ts.max())),
            incoming=DatetimeSpan(_to_utc(merged_ts.min()), _to_utc(merged_ts.max())),
            dropped=dropped,
        )
    merged_cols = sorted(set(persisted_cols) | set(incoming_cols))
    if not parquet_changed and set(merged_cols) != set(persisted_cols):
        parquet_changed = True
    return merged_chunks, merged_cols, parquet_changed


def save_signal_panel(
    panel: ChunkedPanel,
    definition: SignalDefinition,
    write: SignalWrite,
) -> str:
    """Streaming counterpart of :func:`save_signal_scores` for :class:`ChunkedPanel` inputs.

    Enforces the exact same grow-only union, hold, lineage, ``row_key`` and extent-meta contracts
    while writing one row group per chunk so sparse wide panels never materialise dense in RAM.
    """
    if definition is None:
        raise ValueError("definition is required for signal score persistence")
    if not str(write.bar_frequency or "").strip():
        raise ValueError("bar_frequency is required for signal score persistence")
    if write.declared_lookback_bars is not None and write.declared_lookback_bars < 1:
        raise ValueError(f"declared_lookback_bars must be >= 1, got {write.declared_lookback_bars}")
    incoming_chunks, incoming_cols = _normalize_panel_chunks(panel)
    if not incoming_chunks:
        raise ValueError("signal_scores must be non-empty for signal score persistence")

    backend, owner, worldview_id, alpha_id = (
        write.backend,
        write.owner,
        write.worldview_id,
        write.alpha_id,
    )
    stem = _signal_artifact_stem(owner=owner, worldview_id=worldview_id, alpha_id=alpha_id)
    parquet_key = _signal_key(f"{stem}{SIGNAL_PARQUET_SUFFIX}")
    meta_key = _signal_key(f"{stem}{SIGNAL_META_SUFFIX}")

    prior, definition = _load_prior_state(backend, meta_key, stem, definition, write.replace_held)
    if (
        write.row_key is not None
        and prior.row_key is not None
        and write.row_key is not prior.row_key
    ):
        raise SignalRowKeyConflictError(stem=stem, recorded=prior.row_key, incoming=write.row_key)
    recorded_row_key = write.row_key or prior.row_key

    merged_chunks, merged_cols, parquet_changed = _merge_chunked_with_persisted(
        incoming_chunks,
        incoming_cols,
        write,
        parquet_key,
    )

    if parquet_changed:
        parquet_bytes, produced_rows, produced_first, produced_last = _write_chunks_to_parquet(
            merged_chunks, merged_cols
        )
        backend.write_bytes(parquet_key, parquet_bytes)
    else:
        merged_ts = _all_timestamps(merged_chunks)
        produced_rows = len(merged_ts)
        produced_first = _to_utc(merged_ts.min())
        produced_last = _to_utc(merged_ts.max())

    written_at = datetime.now(tz=timezone.utc)
    meta = {
        **_identity_meta(worldview_id, alpha_id, write.bar_frequency),
        **_definition_meta(definition, write.code_version, written_at),
        WRITE_LINEAGE_FIELD: prior.lineage
        + [
            lineage_entry(
                write.provenance,
                written_at=written_at,
                code_version=write.code_version,
                window=_lineage_window(write.evaluated_span, write.requested_instruments),
            )
        ],
    }
    meta.update(
        _extent_meta_from_bounds(
            _union_span(prior.evaluation, write.evaluated_span),
            produced_rows=produced_rows,
            produced_first=produced_first,
            produced_last=produced_last,
            produced_instruments=merged_cols,
        )
    )
    meta.update(
        _carried_meta(
            prior,
            recorded_row_key,
            write.declared_lookback_bars,
            write.requested_instruments,
        )
    )
    meta[_CALCULATION_RULES_FIELD] = _calculation_rules_after(
        prior,
        every_score_is_new=_score_count(merged_chunks) == _score_count(incoming_chunks),
    )
    if prior.regeneration is not None:
        meta[REGENERATION_META_FIELD] = prior.regeneration
    elif write.regeneration is not None:
        meta[REGENERATION_META_FIELD] = write.regeneration.to_meta()
    backend.write_bytes(meta_key, json.dumps(meta, indent=2).encode())

    SIGNAL_REGISTRY.register(definition)

    return stem


def _required_child_row_key(meta: Dict[str, Any], stem: str) -> SignalRowKey:
    """The ``row_key`` a sandbox child's meta must record."""
    row_key = signal_row_key_from_meta(meta)
    if row_key is None:
        raise ValueError(
            f"refusing to hand off signal artifact {stem!r}: its meta records no row_key; "
            "every evaluation writer stamps one"
        )
    return row_key


def _union_span(
    prior: Optional[RecordedEvaluation], incoming: Optional[EvaluatedSpan]
) -> Optional[EvaluatedSpan]:
    """The union of every requested span recorded. ``incoming is None`` (backtest writer)
    keeps the existing record.
    """
    if incoming is None:
        return prior.span if prior is not None else None
    start = _to_utc(incoming.start)
    end = _to_utc(incoming.end)
    if prior is None:
        return EvaluatedSpan(start=start, end=end)
    return EvaluatedSpan(start=min(prior.span.start, start), end=max(prior.span.end, end))


def _union_requested_instruments(
    prior: Optional[EvaluatedCrossSection], incoming: Optional[Sequence[str]]
) -> Optional[Tuple[str, ...]]:
    """The requested cross-section to stamp: every request recorded, unioned.

    The instrument-axis twin of :func:`_union_span`, and nullable for the same
    reason: a writer with no cross-section to declare has nothing to say about
    the one someone else declared, and must not erase it.
    """
    prior_requested = prior.requested if prior is not None else None
    if incoming is None:
        return prior_requested
    incoming_clean = {str(item) for item in incoming if str(item).strip()}
    if prior_requested is not None:
        incoming_clean |= set(prior_requested)
    return tuple(sorted(incoming_clean))


def load_evaluated_cross_section(
    key: str,
    *,
    backend: "StorageBackend",
) -> Optional[EvaluatedCrossSection]:
    """Return the instrument axis recorded in an artifact's ``.meta.json``.

    ``None`` means the artifact records none — it predates that stamp.
    That absence authorises nothing: a caller may not read it as "these
    instruments were requested" and may not read it as "they were not".
    """
    meta_key = _signal_key(f"{key}{SIGNAL_META_SUFFIX}")
    if not backend.exists(meta_key):
        return None
    return _cross_section_from_meta(json.loads(backend.read_bytes(meta_key)))


def load_declared_lookback_bars(key: str, *, backend: "StorageBackend") -> Optional[int]:
    """The lookback the evaluator declared when it scored this artifact."""
    meta_key = _signal_key(f"{key}{SIGNAL_META_SUFFIX}")
    if not backend.exists(meta_key):
        return None
    value = json.loads(backend.read_bytes(meta_key)).get(_DECLARED_LOOKBACK_FIELD)
    return None if value is None else int(value)


def load_calculation_rules(key: str, *, backend: "StorageBackend") -> Optional[int]:
    """The oldest ``CALCULATION_RULES`` the artifact's scores were made with; ``None`` = no
    artifact."""
    meta_key = _signal_key(f"{key}{SIGNAL_META_SUFFIX}")
    if not backend.exists(meta_key):
        return 0 if backend.exists(_signal_key(f"{key}{SIGNAL_PARQUET_SUFFIX}")) else None
    return _calculation_rules_of(
        json.loads(backend.read_bytes(meta_key)).get(_CALCULATION_RULES_FIELD)
    )


def load_signal_row_key(key: str, *, backend: "StorageBackend") -> Optional[SignalRowKey]:
    """The ``row_key`` an artifact records, or ``None`` (written before 5b1d)."""
    meta_key = _signal_key(f"{key}{SIGNAL_META_SUFFIX}")
    if not backend.exists(meta_key):
        return None
    return signal_row_key_from_meta(json.loads(backend.read_bytes(meta_key)))


def _cross_section_from_meta(meta: Dict[str, Any]) -> Optional[EvaluatedCrossSection]:
    """Parse the instrument axis out of an already-read ``.meta.json`` body."""
    produced = meta.get(_PRODUCED_INSTRUMENTS_FIELD)
    if produced is None:
        return None
    requested = meta.get(_REQUESTED_INSTRUMENTS_FIELD)
    return EvaluatedCrossSection(
        requested=None if requested is None else tuple(str(item) for item in requested),
        produced=tuple(str(item) for item in produced),
    )


def merge_signal_artifacts(
    source: "StorageBackend",
    destination: "StorageBackend",
    identity: SignalArtifactIdentity,
    *,
    replace_held: Optional[str] = None,
) -> List[str]:
    """Re-persist every signal artifact in ``source`` into ``destination``.

    ``replace_held``: see :attr:`SignalWrite.replace_held`; the hold is lifted by this write.

    Merging through :func:`save_signal_scores` (grow-only union) rather than copying
    bytes, which would replace history with one eval's window. ``identity`` comes from the
    trusted job record, never the child's meta; a scratch stem not matching it raises.
    """
    return _merge_signal_artifacts(
        source, destination, identity, _MergeMode(replace_held=replace_held)
    )


def merge_new_signal_bars(
    source: "StorageBackend",
    destination: "StorageBackend",
    identity: SignalArtifactIdentity,
    *,
    regeneration: Optional[SignalRegeneration] = None,
) -> List[str]:
    """:func:`merge_signal_artifacts` for a score-only EXTENSION: persisted timestamps are
    dropped from the incoming frame so stored cells stay byte-identical. Stems with
    nothing new are not written; returns those written.
    """
    return _merge_signal_artifacts(
        source,
        destination,
        identity,
        _MergeMode(new_bars_only=True, regeneration=regeneration),
    )


@dataclass(frozen=True)
class _MergeMode:
    new_bars_only: bool = False
    regeneration: Optional[SignalRegeneration] = None
    replace_held: Optional[str] = None


def _definition_from_meta(meta: Mapping[str, object]) -> SignalDefinition:
    params_raw = meta["params"] if "params" in meta else ()
    raw_items: List[Any] = (
        list(cast(Sequence[Any], params_raw)) if type(params_raw) in (list, tuple) else []
    )
    if raw_items and type(raw_items[0]) in (list, tuple):
        params: Tuple[Any, ...] = tuple(tuple(p) for p in raw_items)
    else:
        params = tuple(raw_items)
    return SignalDefinition(
        name=str(meta["name"]),
        formula_string=str(meta["formula_string"]),
        description=str(meta["description"]),
        family=str(meta["family"]),
        params=params,
    )


def _merge_signal_artifacts(
    source_backend: "StorageBackend",
    destination: "StorageBackend",
    identity: SignalArtifactIdentity,
    mode: _MergeMode,
) -> List[str]:
    expected_stem = _signal_artifact_stem(
        owner=identity.owner, worldview_id=identity.worldview_id, alpha_id=identity.alpha_id
    )
    prefix = _SIGNALS_PREFIX + "/"
    keys = set(source_backend.list_keys(prefix))
    stems = sorted(
        key[len(prefix) : -len(SIGNAL_META_SUFFIX)]
        for key in keys
        if key.startswith(prefix) and key.endswith(SIGNAL_META_SUFFIX)
    )
    expected = {
        _signal_key(f"{stem}{suffix}")
        for stem in stems
        for suffix in (SIGNAL_PARQUET_SUFFIX, SIGNAL_META_SUFFIX)
    }
    unexpected = sorted(keys - expected)
    if unexpected:
        raise ValueError(
            f"refusing to hand off signal artifacts: {unexpected} are not part of a "
            "signal .parquet/.meta.json pair — this function persists signal scores "
            "through save_signal_scores and has no meaning for other keys"
        )
    foreign = [stem for stem in stems if stem != expected_stem]
    if foreign:
        raise ValueError(
            f"refusing to hand off signal artifacts: scratch stems {foreign} do not "
            f"match trusted job identity {expected_stem!r}"
        )

    written: List[str] = []
    for stem in stems:
        parquet_key = _signal_key(f"{stem}{SIGNAL_PARQUET_SUFFIX}")
        meta_key = _signal_key(f"{stem}{SIGNAL_META_SUFFIX}")
        if not source_backend.exists(parquet_key) or not source_backend.exists(meta_key):
            raise FileNotFoundError(f"signal artifact {stem!r} vanished from the source backend")
        meta = json.loads(source_backend.read_bytes(meta_key))
        definition = _definition_from_meta(meta)
        source_panel = _load_parquet_chunks_from_backend(source_backend, parquet_key)
        if mode.new_bars_only and destination.exists(parquet_key):
            persisted_ts = _parquet_timestamps_from_backend(destination, parquet_key)
            if len(persisted_ts):
                filtered = [
                    chunk.loc[~chunk.index.isin(persisted_ts)]
                    for chunk in source_panel.chunks
                    if len(chunk)
                ]
                source_panel = ChunkedPanel(tuple(c for c in filtered if len(c)))
        if mode.new_bars_only and source_panel.empty:
            continue
        record = _recorded_evaluation_from_meta(meta, meta_key)
        cross_section = _cross_section_from_meta(meta)
        written.append(
            save_signal_panel(
                source_panel,
                definition,
                SignalWrite(
                    code_version=meta["code_version"],
                    backend=destination,
                    owner=identity.owner,
                    worldview_id=identity.worldview_id,
                    alpha_id=identity.alpha_id,
                    bar_frequency=meta["bar_frequency"],
                    row_key=_required_child_row_key(meta, stem),
                    evaluated_span=record.span if record is not None else None,
                    # The child's own recorded request, forwarded verbatim. This
                    # hand-off declares nothing of its own — re-deriving it from the
                    # child's columns is exactly the "assume the frame's own
                    # columns" substitution the nullable keyword exists to forbid.
                    requested_instruments=(
                        cross_section.requested if cross_section is not None else None
                    ),
                    # The child's one write, forwarded the same way.
                    provenance=latest_write_provenance(meta),
                    declared_lookback_bars=meta.get(_DECLARED_LOOKBACK_FIELD),
                    regeneration=mode.regeneration,
                    replace_held=mode.replace_held,
                ),
            )
        )
    return written


def score_pairs_from_frame(df: pd.DataFrame) -> List[Tuple[datetime, Dict[str, float]]]:
    """Materialise a wide signal frame into :func:`save_signal_scores`'s input shape.

    Drops NaN cells and any row left with no scores at all: a bar no instrument
    scored is not coverage, and writing it would put an all-NaN row into the
    union that a later reader cannot distinguish from a real one.
    """
    out = df.copy()
    out.index.name = out.index.name or "timestamp"
    out.sort_index(inplace=True)
    pairs: List[Tuple[datetime, Dict[str, float]]] = []
    for ts, row in out.iterrows():
        scores = {
            str(column): float(value) for column, value in row.dropna().items() if pd.notna(value)
        }
        if scores:
            pairs.append((pd.Timestamp(ts).to_pydatetime(), scores))
    return pairs


def load_recorded_evaluation(
    key: str,
    *,
    backend: "StorageBackend",
) -> Optional[RecordedEvaluation]:
    """The evaluation recorded in an artifact's ``.meta.json``, or ``None``.

    ``None`` means only "cannot answer" (older stamp or no requested window), never
    evaluated or not. A meta with some but not all five keys is malformed and raises.
    """
    meta_key = _signal_key(f"{key}{SIGNAL_META_SUFFIX}")
    # One GET, not HEAD then GET: an absent meta is the store's not-found, so a present one
    # (the common case) costs a single object-store round trip.
    try:
        body = backend.read_bytes(meta_key)
    except FileNotFoundError:
        return None
    return _recorded_evaluation_from_meta(json.loads(body), meta_key)


def _recorded_evaluation_from_meta(
    meta: Dict[str, Any], meta_key: str
) -> Optional[RecordedEvaluation]:
    """Parse the recorded evaluation out of an already-read ``.meta.json`` body."""
    fields: Dict[str, Any] = {name: meta.get(name) for name in _EVALUATION_META_FIELDS}
    present = {name: value for name, value in fields.items() if value is not None}
    if not present:
        return None
    if len(present) != len(_EVALUATION_META_FIELDS):
        missing = sorted(set(_EVALUATION_META_FIELDS) - set(present))
        raise ValueError(
            f"malformed signal meta {meta_key!r}: recorded evaluation is missing "
            f"{missing} — it is all five fields or none of them"
        )
    return RecordedEvaluation(
        span=EvaluatedSpan(
            start=_to_utc(fields["evaluated_start"]),
            end=_to_utc(fields["evaluated_end"]),
        ),
        produced_rows=int(fields["produced_rows"]),
        produced_first=_to_utc(fields["produced_first"]),
        produced_last=_to_utc(fields["produced_last"]),
    )


@dataclass(frozen=True)
class RecordedScoresEnd:
    """The last bar date an artifact's scores contain, and when its meta recorded it."""

    scores_end: date
    meta_ts: datetime


def load_recorded_scores_end(key: str, *, backend: "StorageBackend") -> Optional[RecordedScoresEnd]:
    """The artifact's scores end, or ``None`` when no evaluation or meta is recorded (never
    "no scores"). ``meta_ts`` is the meta's ``created_at``.

    A partial record, bad ``created_at`` or non-object body raises ``ValueError``: a
    writer must not stamp a row from a meta it cannot read whole.
    """
    meta_key = _signal_key(f"{key}{SIGNAL_META_SUFFIX}")
    try:
        meta = json.loads(backend.read_bytes(meta_key))
    except FileNotFoundError:
        return None
    if not isinstance(meta, dict):
        raise SignalMetaMalformedError(
            f"malformed signal meta {meta_key!r}: expected a JSON object"
        )
    recorded = _recorded_evaluation_from_meta(meta, meta_key)
    if recorded is None:
        return None
    created_at = meta.get("created_at")
    if not isinstance(created_at, str) or not created_at.strip():
        raise ValueError(
            f"malformed signal meta {meta_key!r}: a recorded evaluation needs a string created_at, "
            f"got {created_at!r}"
        )
    meta_ts = _to_utc(created_at)
    if pd.isna(meta_ts):
        raise ValueError(
            f"malformed signal meta {meta_key!r}: unparseable created_at {created_at!r}"
        )
    return RecordedScoresEnd(
        scores_end=recorded.produced_last.date(), meta_ts=meta_ts.to_pydatetime()
    )


_PARQUET_INDEX_COLUMNS = frozenset({"timestamp", "__index_level_0__"})


def _indexed_score_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Restore the timestamp index a ``DataFrame.to_parquet`` write stored as a column."""
    index_column = next(
        (name for name in ("timestamp", "__index_level_0__") if name in frame.columns), None
    )
    indexed = frame.set_index(index_column) if index_column is not None else frame
    indexed.index = pd.DatetimeIndex(pd.to_datetime(indexed.index, utc=True), name="timestamp")
    return indexed


def _empty_score_frame(column_names: Sequence[str]) -> pd.DataFrame:
    columns = [name for name in column_names if name not in _PARQUET_INDEX_COLUMNS]
    frame = pd.DataFrame(columns=columns)
    frame.index = pd.DatetimeIndex([], tz="UTC", name="timestamp")
    return frame


def _read_score_parquet(
    source: Union[io.BufferedIOBase, Path],
    window: Optional[Tuple[pd.Timestamp, pd.Timestamp]],
) -> pd.DataFrame:
    """Read a score parquet. A window keeps in-range rows per batch; it does not full-read then
    slice."""
    if window is None:
        return pd.read_parquet(source)
    import pyarrow.parquet as pq

    parquet_file = pq.ParquetFile(source)
    start, end = window
    kept: List[pd.DataFrame] = []
    for batch in parquet_file.iter_batches():
        frame = _indexed_score_frame(batch.to_pandas())
        chosen = frame[(frame.index >= start) & (frame.index <= end)]
        if not chosen.empty:
            kept.append(chosen)
    if not kept:
        return _empty_score_frame(list(parquet_file.schema_arrow.names))
    return pd.concat(kept)


@contextmanager
def _open_backend_score_parquet(
    backend: "StorageBackend", parquet_key: str
) -> Iterator[io.BufferedIOBase]:
    """A seekable source over a backend's score parquet, ranged when the backend can range-read."""
    # Two explicit capability paths, not a fallback: a backend either declares RangeReadBackend
    # or it does not; neither path catches the other's failure and retries.
    if isinstance(backend, RangeReadBackend):
        # Footer + one row group per ranged GET: peak memory is independent of the blob size.
        with io.BufferedReader(
            RangeReadFile(backend, parquet_key), buffer_size=RANGE_READ_BUFFER_BYTES
        ) as source:
            yield source
    else:
        yield io.BytesIO(backend.read_bytes(parquet_key))


def _read_backend_score_parquet(
    backend: "StorageBackend",
    parquet_key: str,
    window: Optional[Tuple[pd.Timestamp, pd.Timestamp]],
) -> pd.DataFrame:
    with _open_backend_score_parquet(backend, parquet_key) as source:
        return _read_score_parquet(source, window)


_COVERAGE_COLUMN_CHUNK = 64
_SIGNAL_RANGE_GAP_BYTES = 65_536


def _arrow_column_has_score(array: pa.Array, mask: np.ndarray) -> bool:
    """True when ``array`` holds at least one non-null, non-NaN value where ``mask`` is True."""
    if array.null_count == len(array):
        return False
    if pa.types.is_floating(array.type):
        values = array.to_numpy(zero_copy_only=False)
        return bool((~np.isnan(values[mask])).any())
    if pa.types.is_null(array.type):
        return False
    if pa.types.is_integer(array.type) or pa.types.is_boolean(array.type):
        if array.null_count == 0:
            return True
    return bool(array.to_pandas().notna().to_numpy()[mask].any())


def _scan_row_group_columns(
    parquet_file: pq.ParquetFile,
    group: int,
    pending: Sequence[Tuple[str, str]],
    in_window: np.ndarray,
    scored: set[str],
) -> None:
    """Scan ``pending`` columns of ``group`` in bounded column+row batches, updating ``scored``."""
    for start_idx in range(0, len(pending), _COVERAGE_COLUMN_CHUNK):
        chunk = pending[start_idx : start_idx + _COVERAGE_COLUMN_CHUNK]
        cols = [column for _, column in chunk]
        batch_rows = max(1, COVERAGE_BATCH_ROWS // len(cols))
        still_open = list(range(len(chunk)))
        offset = 0
        for batch in parquet_file.iter_batches(
            batch_size=batch_rows,
            row_groups=[group],
            columns=cols,
            use_threads=False,
        ):
            rows = batch.num_rows
            mask = in_window[offset : offset + rows]
            offset += rows
            if not mask.any():
                continue
            next_open: list[int] = []
            for idx in still_open:
                if _arrow_column_has_score(batch.column(idx), mask):
                    scored.add(chunk[idx][0])
                else:
                    next_open.append(idx)
            still_open = next_open
            if not still_open:
                break


def _row_group_column_ranges(rg_meta: pq.RowGroupMetaData) -> dict[str, tuple[int, int]]:
    """Byte ``(start, end)`` of each column chunk in ``rg_meta`` keyed by schema column name."""
    ranges: dict[str, tuple[int, int]] = {}
    for col_idx in range(rg_meta.num_columns):
        col_meta = rg_meta.column(col_idx)
        offsets = [
            off
            for off in (col_meta.dictionary_page_offset, col_meta.data_page_offset)
            if off is not None and off > 0
        ]
        if not offsets:
            continue
        start = min(offsets)
        ranges[col_meta.path_in_schema] = (start, start + col_meta.total_compressed_size)
    return ranges


def _fetch_range_checked(source: SparseParquetSource, start: int, end: int) -> bytes:
    length = end - start
    data = source.backend.read_range(source.key, start, length, source.stat.version)
    if len(data) != length:
        raise OSError(
            f"short ranged read of {source.key}: wanted {length} bytes at {start}, got {len(data)}"
        )
    return data


def _read_sparse_group_index(
    source: SparseParquetSource,
    group: int,
    index_name: str,
    idx_range: tuple[int, int] | None,
    window: Tuple[pd.Timestamp, pd.Timestamp],
) -> tuple[np.ndarray, Literal["s", "ms", "us", "ns"], np.ndarray]:
    """Read one row group's timestamp column and return ``(epoch_values, unit, in_window)``."""
    start, end = window
    epochs: list[np.ndarray] = []
    in_window_parts: list[np.ndarray] = []
    unit: Literal["s", "ms", "us", "ns"] = "ns"

    def _consume(pf: pq.ParquetFile) -> None:
        nonlocal unit
        for batch in pf.iter_batches(
            batch_size=COVERAGE_BATCH_ROWS,
            row_groups=[group],
            columns=[index_name],
            use_threads=False,
        ):
            stamps = pd.DatetimeIndex(
                pd.to_datetime(batch.column(0).to_pandas(), utc=True), name="timestamp"
            )
            epochs.append(np.asarray(stamps.asi8, dtype=np.int64))
            unit = stamps.unit
            in_window_parts.append(np.asarray((stamps >= start) & (stamps <= end)))

    if idx_range is not None and (idx_range[1] - idx_range[0]) <= PARQUET_COLUMN_BUFFER_BYTES:
        idx_bytes = _fetch_range_checked(source, idx_range[0], idx_range[1])
        idx_pf = pq.ParquetFile(
            SparseRangeFile(
                source.backend,
                source.key,
                source.stat.size,
                source.stat.version,
                [source.tail_span, (idx_range[0], idx_bytes)],
            ),
            metadata=source.metadata,
        )
        _consume(idx_pf)
    else:
        with io.BufferedReader(
            RangeReadFile(source.backend, source.key), buffer_size=RANGE_READ_BUFFER_BYTES
        ) as stream_source:
            _consume(
                pq.ParquetFile(
                    stream_source,
                    metadata=source.metadata,
                    buffer_size=PARQUET_COLUMN_BUFFER_BYTES,
                )
            )

    if not epochs:
        return np.empty(0, dtype=np.int64), unit, np.empty(0, dtype=bool)
    return np.concatenate(epochs), unit, np.concatenate(in_window_parts)


def _coalesce_column_spans(
    pending: Sequence[tuple[str, str]],
    col_ranges: Mapping[str, tuple[int, int]],
) -> tuple[list[tuple[int, int, list[tuple[str, str]]]], list[tuple[str, str]]]:
    """Group nearby column chunks into ``<= PARQUET_COLUMN_BUFFER_BYTES`` ranged GETs."""
    positioned: list[tuple[int, int, str, str]] = []
    oversized: list[tuple[str, str]] = []
    for req, col in pending:
        span = col_ranges.get(col)
        if span is None or (span[1] - span[0]) > PARQUET_COLUMN_BUFFER_BYTES:
            oversized.append((req, col))
        else:
            positioned.append((span[0], span[1], req, col))
    positioned.sort(key=lambda item: item[0])

    span_groups: list[tuple[int, int, list[tuple[str, str]]]] = []
    for col_start, col_end, req, col in positioned:
        if span_groups:
            g_start, g_end, g_cols = span_groups[-1]
            new_end = max(g_end, col_end)
            if (
                col_start - g_end <= _SIGNAL_RANGE_GAP_BYTES
                and (new_end - g_start) <= PARQUET_COLUMN_BUFFER_BYTES
            ):
                g_cols.append((req, col))
                span_groups[-1] = (g_start, new_end, g_cols)
                continue
        span_groups.append((col_start, col_end, [(req, col)]))
    return span_groups, oversized


def _scan_sparse_group_columns(
    source: SparseParquetSource,
    group: int,
    pending: Sequence[tuple[str, str]],
    in_window: np.ndarray,
    scored: set[str],
) -> None:
    """Fetch coalesced column spans for one row group and mark scored instruments."""
    col_ranges = _row_group_column_ranges(source.metadata.row_group(group))
    span_groups, oversized = _coalesce_column_spans(pending, col_ranges)
    for g_start, g_end, g_cols in span_groups:
        data = _fetch_range_checked(source, g_start, g_end)
        group_pf = pq.ParquetFile(
            SparseRangeFile(
                source.backend,
                source.key,
                source.stat.size,
                source.stat.version,
                [source.tail_span, (g_start, data)],
            ),
            metadata=source.metadata,
        )
        _scan_row_group_columns(group_pf, group, g_cols, in_window, scored)
        del data, group_pf

    if oversized:
        with io.BufferedReader(
            RangeReadFile(source.backend, source.key), buffer_size=RANGE_READ_BUFFER_BYTES
        ) as stream_source:
            stream_pf = pq.ParquetFile(
                stream_source,
                metadata=source.metadata,
                buffer_size=PARQUET_COLUMN_BUFFER_BYTES,
            )
            _scan_row_group_columns(stream_pf, group, oversized, in_window, scored)


def _read_sparse_score_coverage_view(
    source: SparseParquetSource,
    instruments: Sequence[str],
    window: Tuple[pd.Timestamp, pd.Timestamp],
) -> SignalScoreCoverageView:
    """Coalesced range-read coverage view: bounded to ``PARQUET_COLUMN_BUFFER_BYTES`` per read."""
    footer_pf = pq.ParquetFile(
        SparseRangeFile(
            source.backend, source.key, source.stat.size, source.stat.version, [source.tail_span]
        ),
        metadata=source.metadata,
    )
    names = list(footer_pf.schema_arrow.names)
    index_name = next((name for name in names if name in _PARQUET_INDEX_COLUMNS), None)
    if index_name is None:
        raise ValueError(f"score parquet has no timestamp index column: {names}")
    columns = [name for name in names if name not in _PARQUET_INDEX_COLUMNS]
    held = [
        (claim.instrument_id, claim.column)
        for claim in resolve_instrument_columns(tuple(instruments), columns)
        if claim.column is not None
    ]
    epoch_values = np.empty(source.metadata.num_rows, dtype=np.int64)
    filled = 0
    unit: Literal["s", "ms", "us", "ns"] = "ns"
    scored: set[str] = set()

    for group in range(source.metadata.num_row_groups):
        col_ranges = _row_group_column_ranges(source.metadata.row_group(group))
        group_epochs, unit, in_window = _read_sparse_group_index(
            source, group, index_name, col_ranges.get(index_name), window
        )
        if len(group_epochs) == 0:
            continue
        epoch_values[filled : filled + len(group_epochs)] = group_epochs
        filled += len(group_epochs)
        if not in_window.any():
            continue
        pending = [(req, col) for req, col in held if req not in scored]
        if pending:
            _scan_sparse_group_columns(source, group, pending, in_window, scored)

    if filled != len(epoch_values):
        raise ValueError(
            f"score parquet footer declares {len(epoch_values)} rows but its row groups "
            f"hold {filled}"
        )
    index = pd.DatetimeIndex(
        epoch_values.view(f"datetime64[{unit}]"),
        dtype=pd.DatetimeTZDtype(unit=unit, tz="UTC"),
        name="timestamp",
    )
    return SignalScoreCoverageView(
        index=index, columns=pd.Index(columns), scored_in_window=frozenset(scored)
    )


def _read_score_coverage_view(
    source: io.BufferedIOBase,
    instruments: Sequence[str],
    window: Tuple[pd.Timestamp, pd.Timestamp],
) -> SignalScoreCoverageView:
    """Reduce a score parquet to its coverage view in bounded column+row batches, in bounded
    memory whatever the row-group size.

    Instrument columns are read only for row groups inside ``window`` (inclusive UTC) and
    until a score is found. Raises ``ValueError`` without a timestamp column;
    ``RangeReadVersionChangedError`` on a mid-read rewrite, so versions never mix.
    """
    parquet_file = pq.ParquetFile(source, buffer_size=PARQUET_COLUMN_BUFFER_BYTES)
    names = list(parquet_file.schema_arrow.names)
    index_name = next((name for name in names if name in _PARQUET_INDEX_COLUMNS), None)
    if index_name is None:
        raise ValueError(f"score parquet has no timestamp index column: {names}")
    columns = [name for name in names if name not in _PARQUET_INDEX_COLUMNS]
    # Exact column wins. A bare column joins us_equity: only when no second
    # market prefix also claims it. Scored ids are the caller's requested ids.
    held = [
        (claim.instrument_id, claim.column)
        for claim in resolve_instrument_columns(tuple(instruments), columns)
        if claim.column is not None
    ]
    start, end = window
    # The index is filled in place into one preallocated array, so it is held once, never once
    # per batch and again concatenated.
    epoch_values = np.empty(parquet_file.metadata.num_rows, dtype=np.int64)
    filled = 0
    unit: Literal["s", "ms", "us", "ns"] = "ns"
    scored: set[str] = set()
    for group in range(parquet_file.num_row_groups):
        in_window_parts: List[np.ndarray] = []
        for batch in parquet_file.iter_batches(
            batch_size=COVERAGE_BATCH_ROWS,
            row_groups=[group],
            columns=[index_name],
            use_threads=False,
        ):
            stamps = pd.DatetimeIndex(
                pd.to_datetime(batch.column(0).to_pandas(), utc=True), name="timestamp"
            )
            epoch_values[filled : filled + len(stamps)] = stamps.asi8
            filled += len(stamps)
            unit = stamps.unit
            in_window_parts.append(np.asarray((stamps >= start) & (stamps <= end)))
        if not in_window_parts:
            continue
        in_window = np.concatenate(in_window_parts)
        if not in_window.any():
            continue
        pending = [(requested, column) for requested, column in held if requested not in scored]
        if pending:
            _scan_row_group_columns(parquet_file, group, pending, in_window, scored)
    if filled != len(epoch_values):
        raise ValueError(
            f"score parquet footer declares {len(epoch_values)} rows but its row groups "
            f"hold {filled}"
        )
    index = pd.DatetimeIndex(
        epoch_values.view(f"datetime64[{unit}]"),
        dtype=pd.DatetimeTZDtype(unit=unit, tz="UTC"),
        name="timestamp",
    )
    return SignalScoreCoverageView(
        index=index, columns=pd.Index(columns), scored_in_window=frozenset(scored)
    )


def _existing_score_parquet_key(backend: "StorageBackend", key: str) -> Optional[str]:
    """The backend key of ``key``'s score parquet, or ``None`` when it is absent."""
    parquet_key = _signal_key(f"{key}{SIGNAL_PARQUET_SUFFIX}")
    if backend.exists(parquet_key):
        return parquet_key
    if isinstance(backend, StagedCache):
        # The sandbox child path: the parent stages only what the family
        # declared at construction, so say that instead of returning None
        # for the loader to turn into a bare FileNotFoundError.
        raise backend.staged_miss(parquet_key)
    return None


def load_signal_score_coverage_view(
    key: str,
    *,
    backend: "StorageBackend",
    instruments: Sequence[str],
    window: Tuple[pd.Timestamp, pd.Timestamp],
) -> Optional[SignalScoreCoverageView]:
    """:func:`load_signal_score_frame` reduced to what a coverage check reads (index,
    columns, which ``instruments`` score inside the inclusive ``window``); ``None`` if
    absent.
    """
    range_backend = backend.range_reader()
    if range_backend is not None:
        direct_key = _signal_key(f"{key}{SIGNAL_PARQUET_SUFFIX}")
        try:
            source = open_sparse_parquet_footer(range_backend, direct_key)
        except FileNotFoundError:
            logger.debug("signal_score_parquet_absent", extra={"key": direct_key})
            return None
        return _read_sparse_score_coverage_view(source, instruments, window)
    parquet_key = _existing_score_parquet_key(backend, key)
    if parquet_key is None:
        return None
    with _open_backend_score_parquet(backend, parquet_key) as stream:
        return _read_score_coverage_view(stream, instruments, window)


def load_signal_score_row_count(key: str, *, backend: "StorageBackend") -> int:
    """Rows in ``key``'s score parquet, from its footer alone
    (``0`` when the artifact is absent).
    """
    range_backend = backend.range_reader()
    if range_backend is not None:
        direct_key = _signal_key(f"{key}{SIGNAL_PARQUET_SUFFIX}")
        try:
            source = open_sparse_parquet_footer(range_backend, direct_key)
        except FileNotFoundError:
            logger.debug("signal_score_parquet_absent", extra={"key": direct_key})
            return 0
        return int(source.metadata.num_rows)
    parquet_key = _existing_score_parquet_key(backend, key)
    if parquet_key is None:
        return 0
    with _open_backend_score_parquet(backend, parquet_key) as stream:
        return int(pq.ParquetFile(stream).metadata.num_rows)


def load_signal_score_footer_bytes(key: str, *, backend: "StorageBackend") -> int:
    """Size of ``key``'s parquet footer from the file's last 8 bytes, without decoding it
    (``0`` when the artifact is absent).
    """
    range_backend = backend.range_reader()
    if range_backend is not None:
        direct_key = _signal_key(f"{key}{SIGNAL_PARQUET_SUFFIX}")
        try:
            stat = range_backend.stat(direct_key)
        except FileNotFoundError:
            logger.debug("signal_score_parquet_absent", extra={"key": direct_key})
            return 0
        if stat.size < 8:
            return 0
        raw = range_backend.read_range(direct_key, stat.size - 8, 4, stat.version)
        return int.from_bytes(raw, "little")
    parquet_key = _existing_score_parquet_key(backend, key)
    if parquet_key is None:
        return 0
    with _open_backend_score_parquet(backend, parquet_key) as stream:
        stream.seek(-8, io.SEEK_END)
        return int.from_bytes(stream.read(4), "little")


def estimate_signal_frame_decoded_bytes(key: str, *, backend: "StorageBackend") -> Optional[int]:
    """Decoded size of ``key``'s score frame from the parquet footer alone.

    Fixed-width columns cost rows x max(width, 8); variable-width ones their
    uncompressed leaf size, a lower bound well below pandas memory, so the limit is a
    guarantee for numeric frames only.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet_key = _existing_score_parquet_key(backend, key)
    if parquet_key is None:
        return None
    with _open_backend_score_parquet(backend, parquet_key) as source:
        parquet_file = pq.ParquetFile(source)
        metadata = parquet_file.metadata
        fixed_row_bytes = 0
        variable_bytes = 0
        for field in parquet_file.schema_arrow:
            if (
                pa.types.is_primitive(field.type)
                or pa.types.is_decimal(field.type)
                or pa.types.is_fixed_size_binary(field.type)
            ):
                fixed_row_bytes += max(field.type.bit_width // 8, 8)
                continue
            variable_bytes += sum(
                metadata.row_group(group).column(column).total_uncompressed_size
                for group in range(metadata.num_row_groups)
                for column in range(metadata.num_columns)
                if metadata.row_group(group).column(column).path_in_schema.split(".")[0]
                == field.name
            )
        return int(metadata.num_rows) * fixed_row_bytes + variable_bytes


class ScoreFrameCorruptError(Exception):
    """A score parquet whose bytes arrive from storage but do not decode."""


def require_decodable_score_frame(key: str, *, backend: "StorageBackend") -> None:
    """Tell a broken file from broken storage: fetch ``key``'s whole object, decode it in memory.

    A storage failure propagates as itself; :class:`ScoreFrameCorruptError` blames the file.
    """
    import pyarrow as pa

    parquet_key = _existing_score_parquet_key(backend, key)
    if parquet_key is None:
        return
    data = backend.read_bytes(parquet_key)
    try:
        _read_score_parquet(io.BytesIO(data), None)
    except (OSError, ValueError, pa.ArrowException) as exc:
        raise ScoreFrameCorruptError(f"score parquet of {key!r} does not decode") from exc


def load_signal_score_frame(
    key: str,
    base_dir: Optional[Path] = None,
    *,
    backend: Optional["StorageBackend"] = None,
    window: Optional[Tuple[pd.Timestamp, pd.Timestamp]] = None,
) -> Optional[pd.DataFrame]:
    """Load only the wide score frame, without requiring the metadata sidecar. ``window``
    is inclusive.
    """
    if backend is not None:
        parquet_key = _existing_score_parquet_key(backend, key)
        if parquet_key is None:
            return None
        return _read_backend_score_parquet(backend, parquet_key, window)

    base = Path(base_dir) if base_dir is not None else _DEFAULT_BASE_DIR
    parquet_path = base / f"{key}{SIGNAL_PARQUET_SUFFIX}"
    if not parquet_path.exists():
        return None
    return _read_score_parquet(parquet_path, window)


def load_signal_scores(
    key: str,
    base_dir: Optional[Path] = None,
    *,
    backend: Optional["StorageBackend"] = None,
) -> Optional[Tuple[pd.DataFrame, SignalDefinition]]:
    """Load signal scores and definition from parquet + .meta.json sidecar.

    Raises:
        FileNotFoundError: If only one of (parquet, meta.json) exists for a key,
            indicating a corrupt or partially-written signal pair.
    """
    if backend is not None:
        parquet_key = _signal_key(f"{key}{SIGNAL_PARQUET_SUFFIX}")
        meta_key = _signal_key(f"{key}{SIGNAL_META_SUFFIX}")

        parquet_exists = backend.exists(parquet_key)
        meta_exists = backend.exists(meta_key)

        if parquet_exists and not meta_exists:
            raise FileNotFoundError(
                f"Corrupt signal pair for {key}: parquet exists but metadata is missing"
            )
        if meta_exists and not parquet_exists:
            raise FileNotFoundError(
                f"Corrupt signal pair for {key}: .meta.json exists but parquet is missing"
            )

        if not parquet_exists and not meta_exists:
            return None

        df = _read_backend_score_parquet(backend, parquet_key, None)
        meta = json.loads(backend.read_bytes(meta_key))
        params_raw = meta.get("params", [])
        if params_raw and isinstance(params_raw[0], (list, tuple)):
            params = tuple(tuple(p) for p in params_raw)
        else:
            params = tuple(params_raw)
        defn = SignalDefinition(
            name=meta["name"],
            formula_string=meta["formula_string"],
            description=meta["description"],
            family=meta["family"],
            params=params,
        )
        return df, defn

    base = Path(base_dir) if base_dir is not None else _DEFAULT_BASE_DIR

    parquet_path = base / f"{key}{SIGNAL_PARQUET_SUFFIX}"
    meta_path = base / f"{key}{SIGNAL_META_SUFFIX}"

    parquet_exists = parquet_path.exists()
    meta_exists = meta_path.exists()

    if parquet_exists != meta_exists:
        if parquet_exists and not meta_exists:
            raise FileNotFoundError(
                f"Corrupt signal pair for {key}: parquet exists but metadata is missing"
            )
        if meta_exists and not parquet_exists:
            raise FileNotFoundError(
                f"Corrupt signal pair for {key}: .meta.json exists but parquet is missing"
            )

    if not parquet_exists and not meta_exists:
        return None

    df = pd.read_parquet(parquet_path)

    file_port = require_local_file_io()
    meta = json.loads(file_port.read_bytes(meta_path))
    params_raw = meta.get("params", [])
    if params_raw and isinstance(params_raw[0], (list, tuple)):
        params = tuple(tuple(p) for p in params_raw)
    else:
        params = tuple(params_raw)

    defn = SignalDefinition(
        name=meta["name"],
        formula_string=meta["formula_string"],
        description=meta["description"],
        family=meta["family"],
        params=params,
    )

    return df, defn


class PairCorrelationUndetermined(StrEnum):
    """Why two signals' correlation could not be measured. Never a pass."""

    NO_SHARED_INSTRUMENTS = "no_shared_instruments"
    # Typically two artifacts keyed at different instants (per-row keys) or
    # disjoint evaluation windows.
    NO_SHARED_TIMESTAMPS = "no_shared_timestamps"
    TOO_FEW_OBSERVATIONS = "too_few_overlapping_observations"
    CONSTANT_SIGNAL = "constant_signal"
    # The per-bar definition needs MIN_CROSS_SECTIONAL_BARS bars of >= 5 names.
    TOO_FEW_CROSS_SECTIONAL_BARS = "too_few_cross_sectional_bars"


#: The pair-correlation definitions the pair cache stores.
POOLED_DEFINITION: str = "pooled"
PER_BAR_DEFINITION: str = "per_bar"
MAX_DEFINITION: str = "max"


def select_pair_correlation(
    pooled: Optional[float],
    pooled_undetermined: Optional[str],
    cross_sectional: Optional[float],
    definition: str,
) -> tuple[Optional[float], Optional[str]]:
    """The value an owner's cap compares under ``definition``, or why it has none."""
    per_bar_missing = (
        pooled_undetermined or PairCorrelationUndetermined.TOO_FEW_CROSS_SECTIONAL_BARS.value
    )
    if definition == POOLED_DEFINITION:
        return pooled, None if pooled is not None else pooled_undetermined
    if definition == PER_BAR_DEFINITION:
        return (cross_sectional, None) if cross_sectional is not None else (None, per_bar_missing)
    if definition == MAX_DEFINITION:
        measured = [v for v in (pooled, cross_sectional) if v is not None]
        return (max(measured, key=abs), None) if measured else (None, per_bar_missing)
    raise ValueError(f"unknown pool correlation definition {definition!r}")


class PairCorrelation(NamedTuple):
    # The pooled Spearman (what ``get_or_compute`` / ``load_cached_values`` return).
    corr: Optional[float]
    # Why ``corr`` is None (a ``PairCorrelationUndetermined`` value); None when measured.
    undetermined_reason: Optional[str]
    # The per-bar cross-sectional mean Spearman; None when not measurable.
    cross_sectional_corr: Optional[float] = None

    def select(self, definition: str) -> tuple[Optional[float], Optional[str]]:
        """The value the owner's cap compares under ``definition``, or why none."""
        return select_pair_correlation(
            self.corr, self.undetermined_reason, self.cross_sectional_corr, definition
        )


#: Cells (timestamp x instrument) where both signals are finite, below which the
#: pooled correlation is not measured.
MIN_PAIR_OBSERVATIONS: int = 30
#: Bars with at least ``MIN_INSTRUMENTS_PER_TIMESTAMP`` names finite in both signals,
#: below which the per-bar cross-sectional correlation is not measured.
MIN_CROSS_SECTIONAL_BARS: int = 20


@dataclass(frozen=True)
class PairCorrelationMeasure:
    """Both definitions of two signals' correlation."""

    pooled: Optional[float]
    # Why ``pooled`` is None; None when it was measured.
    pooled_undetermined: Optional[PairCorrelationUndetermined]
    cross_sectional: Optional[float]
    n_cross_sectional_bars: int

    def select(self, definition: str) -> tuple[Optional[float], Optional[str]]:
        reason = None if self.pooled_undetermined is None else self.pooled_undetermined.value
        return select_pair_correlation(self.pooled, reason, self.cross_sectional, definition)


def _gather_shared_finite_cells(
    df1: pd.DataFrame, df2: pd.DataFrame, instruments: pd.Index, timestamps: pd.Index
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """The cells finite in both frames as two aligned vectors, ``None`` below the minimum."""
    values1 = df1.to_numpy(dtype=float)
    values2 = df2.to_numpy(dtype=float)
    columns1 = df1.columns.get_indexer(instruments)
    columns2 = df2.columns.get_indexer(instruments)
    rows1 = df1.index.get_indexer(timestamps)
    rows2 = df2.index.get_indexer(timestamps)
    chunks = range(0, len(rows1), PAIR_CORRELATION_CHUNK_ROWS)

    def _finite_cells(start: int) -> tuple[np.ndarray, np.ndarray]:
        stop = start + PAIR_CORRELATION_CHUNK_ROWS
        a = values1[rows1[start:stop]][:, columns1]
        b = values2[rows2[start:stop]][:, columns2]
        both = np.isfinite(a) & np.isfinite(b)
        return a[both], b[both]

    total = sum(len(_finite_cells(start)[0]) for start in chunks)
    if total < MIN_PAIR_OBSERVATIONS:
        return None
    v1 = np.empty(total)
    v2 = np.empty(total)
    filled = 0
    for start in chunks:
        a, b = _finite_cells(start)
        v1[filled : filled + len(a)] = a
        v2[filled : filled + len(a)] = b
        filled += len(a)
    return v1, v2


def _pooled_correlation(
    df1: pd.DataFrame, df2: pd.DataFrame
) -> tuple[Optional[float], Optional[PairCorrelationUndetermined]]:
    """Spearman over every shared finite (timestamp, instrument) cell.

    Spearman is invariant to the order cells are paired in, so the shared cells are
    gathered in the frames' own order, a row chunk at a time, straight into two
    preallocated float64 vectors: no label lists, no ``.loc`` copies, no full-frame masks.
    """
    shared_instruments = df1.columns.intersection(df2.columns)
    if len(shared_instruments) == 0:
        return None, PairCorrelationUndetermined.NO_SHARED_INSTRUMENTS
    shared_timestamps = df1.index.intersection(df2.index)
    if len(shared_timestamps) == 0:
        return None, PairCorrelationUndetermined.NO_SHARED_TIMESTAMPS
    gathered = _gather_shared_finite_cells(df1, df2, shared_instruments, shared_timestamps)
    if gathered is None:
        return None, PairCorrelationUndetermined.TOO_FEW_OBSERVATIONS
    v1, v2 = gathered
    if np.ptp(v1) == 0 or np.ptp(v2) == 0:
        return None, PairCorrelationUndetermined.CONSTANT_SIGNAL
    ranks1 = average_ranks(v1)
    del v1
    ranks2 = average_ranks(v2)
    del v2
    ranks1 -= ranks1.mean()
    ranks2 -= ranks2.mean()
    denominator = np.sqrt(float(ranks1 @ ranks1) * float(ranks2 @ ranks2))
    if denominator == 0.0:
        return None, PairCorrelationUndetermined.CONSTANT_SIGNAL
    rho = float(ranks1 @ ranks2) / denominator
    if np.isnan(rho):
        return None, PairCorrelationUndetermined.CONSTANT_SIGNAL
    return float(np.clip(rho, -1.0, 1.0)), None


def measure_signal_correlation(df1: pd.DataFrame, df2: pd.DataFrame) -> PairCorrelationMeasure:
    """Pooled and per-bar cross-sectional Spearman of two wide signal frames.

    both use only cells where BOTH signals are finite (the original pooled
    version propagated NaN and came out undetermined for nearly every real pair).
    """

    pooled, reason = _pooled_correlation(df1, df2)
    cross_sectional, n_bars = cross_sectional_spearman(df1, df2)
    if n_bars < MIN_CROSS_SECTIONAL_BARS:
        cross_sectional = None
    return PairCorrelationMeasure(pooled, reason, cross_sectional, n_bars)


def signal_correlation_with_reason(
    df1: pd.DataFrame, df2: pd.DataFrame
) -> tuple[Optional[float], Optional[PairCorrelationUndetermined]]:
    """The pooled Spearman of two wide signal frames, or why it is undefined."""
    return _pooled_correlation(df1, df2)

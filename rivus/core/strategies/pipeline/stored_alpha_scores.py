"""StoredScores — alpha scores read from persisted signal parquets.

The point-in-time cut, staleness guard and legacy ``row_key`` handling that
:class:`~rivus.core.strategies.pipeline.combined_alpha_family.CombinedAlphaFamily`
documents live here; see that module's docstring for the rules.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from rivus.core.contracts.types import DatetimeSpan
from rivus.core.infra.storage.alpha_identity import OwnerSegment, alpha_feature_name
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.research.analysis.instrument_key import (
    InstrumentColumnClaim,
    InstrumentSkip,
    InstrumentSkipReason,
    resolve_instrument_columns,
)
from rivus.core.research.analysis.signal_row_key import SignalRowKey, signal_row_key_from_meta
from rivus.core.research.analysis.signal_store import (
    SIGNAL_META_SUFFIX,
    get_signal_storage_backend,
    signal_artifact_key,
)
from rivus.core.research.features.alpha.pool_feature_loader import (
    AlphaPoolFeatureLoader,
    AlphaPoolSource,
)
from rivus.core.strategies.pipeline.constant import ALPHA_SIGNAL_MAX_STALENESS_PERIODS
from rivus.core.strategies.pipeline.error.errors import (
    InvalidSignalMetaError,
    StaleAlphaSignalError,
)
from rivus.core.strategies.pipeline.inline.types import InlineAlphaTiming
from rivus.core.strategies.pipeline.types import BarAlphaScores

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend

logger = logging.getLogger(__name__)

_FRAMES_CACHE_KEY = "frames"
_FREQUENCY_VALUES: frozenset[str] = frozenset(f.value for f in Frequency)


@dataclass(frozen=True)
class StoredScores:
    """Reads each alpha's persisted per-instrument score panel, cut as of ``ctx.timestamp``."""

    alpha_ids: tuple[str, ...]
    owner: OwnerSegment
    worldview_id: str
    backend: "StorageBackend | None" = None
    _cache: dict[str, dict[str, pd.DataFrame]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    # alpha_id -> timestamp of its newest non-NaN score in any instrument; filled
    # with the frames. An alpha with no score at all contributes nothing to freeze.
    _newest_score_at: dict[str, datetime] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    # alpha_id -> (bar_frequency, row_key) its meta records, each None when it
    # records none; read once.
    _recorded_meta: dict[str, tuple[Frequency | None, SignalRowKey | None]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    # Legacy (no row_key) alphas already warned about: one WARNING per alpha per source.
    _legacy_warned: set[str] = field(default_factory=set, init=False, repr=False, compare=False)
    # alpha_id -> instrument -> its first non-NaN score row key; filled with the frames.
    # An (alpha, instrument) absent from here never scores in the artifact (dead).
    _first_scored_at: dict[str, dict[str, pd.Timestamp]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    # Parquet column names before the us_equity alias is added. Collision checks
    # use these, so a synthesized alias key is not an exact column.
    _source_columns: set[str] = field(default_factory=set, init=False, repr=False, compare=False)

    def scores_at(self, ctx: DataContext) -> BarAlphaScores:
        """Per-alpha values for the active universe; raises
        :class:`StaleAlphaSignalError` when an alpha's newest stored score is more than
        ``ALPHA_SIGNAL_MAX_STALENESS_PERIODS`` signal periods behind the newest row key
        visible at ``ctx.timestamp``."""
        frames = self._per_instrument_frames()
        visible_until = {
            alpha_id: self._visible_until(alpha_id, ctx) for alpha_id in self.alpha_ids
        }
        self._raise_if_stale(ctx, visible_until)
        columns = [
            (alpha_feature_name(self.worldview_id, alpha_id), cut)
            for alpha_id, cut in visible_until.items()
        ]
        claims = {
            claim.instrument_id: claim
            for claim in resolve_instrument_columns(
                tuple(ctx.universe.active()), self._source_columns
            )
        }
        values: dict[str, np.ndarray] = {}
        skipped: dict[str, InstrumentSkip] = {}
        for instrument_id in ctx.universe.active():
            claim: InstrumentColumnClaim = claims[instrument_id]
            frame = frames.get(claim.column) if claim.column is not None else None
            if frame is None:
                # SO-13: one missing or ambiguous frame is skipped and counted.
                # The run fails only when nothing usable remains (see require_scored).
                reason = claim.reason or InstrumentSkipReason.NO_FRAME
                skipped[instrument_id] = InstrumentSkip(instrument_id, reason)
                continue
            # searchsorted on the index sorted at load: O(log rows) per alpha per bar.
            # An alpha with no visible row reads as NaN, the same as a NaN score.
            values[instrument_id] = np.array(
                [
                    (
                        frame[column].iat[pos - 1]
                        if (pos := frame.index.searchsorted(cut, side="right"))
                        else np.nan
                    )
                    for column, cut in columns
                ],
                dtype=float,
            )
        return BarAlphaScores(values=values, skipped=skipped)

    def first_score_ahead(
        self, alpha_id: str, instrument_id: str, ctx: DataContext
    ) -> pd.Timestamp | None:
        active = tuple(ctx.universe.active())
        requested = active if instrument_id in active else (*active, instrument_id)
        claims = {
            claim.instrument_id: claim
            for claim in resolve_instrument_columns(requested, self._source_columns)
        }
        claim = claims[instrument_id]
        if claim.column is None:
            return None
        first = self._first_scored_at[alpha_id].get(claim.column)
        if first is not None and first > self._visible_until(alpha_id, ctx):
            return first
        return None

    def frame_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._source_columns))

    def recorded_timings(self) -> tuple[InlineAlphaTiming, ...]:
        return ()

    def required_lookback_bars(self) -> int:
        return 0

    def _visible_until(self, alpha_id: str, ctx: DataContext) -> datetime:
        """The newest row key of ``alpha_id`` that is knowable at ``ctx.timestamp``."""
        frequency, row_key = self._signal_meta(alpha_id)
        if row_key is SignalRowKey.BAR_START:
            return ctx.timestamp - FREQUENCY_DELTAS[frequency or ctx.bar_grid.bar_frequency]
        if row_key is None and alpha_id not in self._legacy_warned:
            self._legacy_warned.add(alpha_id)
            logger.warning(
                "combined_alpha.legacy_row_key worldview=%s alpha=%s: the signal artifact "
                "records no row_key, so its rows are cut at the context clock as before. "
                "If it was written by the AlphaIcRunner route (ALPHA_CONTEXT family) every "
                "evaluation carries a ONE-BAR LOOK-AHEAD; re-evaluate the alpha to record "
                "its row_key.",
                self.worldview_id,
                alpha_id,
            )
        return ctx.timestamp

    def _per_instrument_frames(self) -> dict[str, pd.DataFrame]:
        """Load (once) the per-instrument alpha score panels.

        ``compute`` runs once per bar; the parquet reads behind it are the
        expensive part and are identical on every call, so the frames are read on
        first use and held for the source's lifetime.
        """
        cached = self._cache.get(_FRAMES_CACHE_KEY)
        if cached is not None:
            return cached
        # Boundary adapter: AlphaPoolFeatureLoader's pool entries are raw dicts by
        # its own contract (they normally arrive as JSON from the pool export).
        entries = [
            {
                "alpha_id": alpha_id,
                "worldview_id": self.worldview_id,
                "signal_store_path": signal_artifact_key(
                    owner=self.owner, worldview_id=self.worldview_id, alpha_id=alpha_id
                ),
            }
            for alpha_id in self.alpha_ids
        ]
        loader = AlphaPoolFeatureLoader(
            AlphaPoolSource(entries=entries),
            backend=self.backend or get_signal_storage_backend(),
            owner=self.owner,
        )
        frames = loader.load_per_instrument()
        self._source_columns.clear()
        self._source_columns.update(loader.source_columns)
        frames = {instrument_id: frame.sort_index() for instrument_id, frame in frames.items()}
        for alpha_id in self.alpha_ids:
            column = alpha_feature_name(self.worldview_id, alpha_id)
            self._first_scored_at[alpha_id] = {
                instrument_id: first
                for instrument_id, frame in frames.items()
                if (first := frame[column].first_valid_index()) is not None
            }
            newest = [frame[column].last_valid_index() for frame in frames.values()]
            present = [ts for ts in newest if ts is not None]
            if present:
                self._newest_score_at[alpha_id] = max(present).to_pydatetime()
        self._cache[_FRAMES_CACHE_KEY] = frames
        return frames

    def _raise_if_stale(self, ctx: DataContext, visible_until: dict[str, datetime]) -> None:
        for alpha_id, newest in self._newest_score_at.items():
            as_of = visible_until[alpha_id]
            if as_of <= newest:
                continue
            # An artifact that records no frequency (written before
            # the frequency was recorded, or promoted without its meta) is read at the worldview's
            # frequency, which is the grid this context runs on.
            frequency = self._signal_meta(alpha_id)[0] or ctx.bar_grid.bar_frequency
            max_age = FREQUENCY_DELTAS[frequency] * ALPHA_SIGNAL_MAX_STALENESS_PERIODS
            if as_of - newest > max_age:
                raise StaleAlphaSignalError(
                    worldview_id=self.worldview_id,
                    alpha_id=alpha_id,
                    signal_frequency=frequency.value,
                    newest_to_as_of=DatetimeSpan(newest, as_of),
                    max_age=max_age,
                )

    def _signal_meta(self, alpha_id: str) -> tuple[Frequency | None, SignalRowKey | None]:
        """The ``bar_frequency`` and ``row_key`` the alpha's ``.meta.json`` records.

        Either is ``None`` when the meta records none; both are ``None`` for a
        missing sidecar (a parquet-only promoted alpha). A sidecar that exists but
        is not a JSON object, or names an unknown frequency or row key, raises
        :class:`InvalidSignalMetaError`.
        """
        if alpha_id in self._recorded_meta:
            return self._recorded_meta[alpha_id]
        key = signal_artifact_key(
            owner=self.owner,
            worldview_id=self.worldview_id,
            alpha_id=alpha_id,
            suffix=SIGNAL_META_SUFFIX,
        )
        backend = self.backend or get_signal_storage_backend()
        recorded: tuple[Frequency | None, SignalRowKey | None] = (None, None)
        if backend.exists(key):
            # Boundary adapter: the sidecar is JSON written by save_signal_scores.
            try:
                meta = json.loads(backend.read_bytes(key))
            except json.JSONDecodeError as exc:
                raise InvalidSignalMetaError(key, "not valid JSON") from exc
            if not isinstance(meta, dict):
                raise InvalidSignalMetaError(
                    key, f"expected a JSON object, got {type(meta).__name__}"
                )
            frequency: Frequency | None = None
            if "bar_frequency" in meta:
                value = meta["bar_frequency"]
                if not isinstance(value, str) or value not in _FREQUENCY_VALUES:
                    raise InvalidSignalMetaError(key, f"unknown bar_frequency {value!r}")
                frequency = Frequency(value)
            try:
                row_key = signal_row_key_from_meta(meta)
            except ValueError as exc:
                raise InvalidSignalMetaError(key, f"unknown row_key {meta['row_key']!r}") from exc
            recorded = (frequency, row_key)
        self._recorded_meta[alpha_id] = recorded
        return recorded

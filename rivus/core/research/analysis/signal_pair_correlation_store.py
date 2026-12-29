"""Content-addressed cache of pairwise signal correlation scalars.

``corr(a, b)`` is a pure function of its two score parquets. A parquet is rewritten when its
signal is rewritten or extended, so every entry records both write times and counts only while
they still hold. Last write wins (no CAS) and there is no TTL. A repeat read is zero-I/O only
after :meth:`load_cached_values`.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Callable, ClassVar, Optional

import pandas as pd

from rivus.core.infra.storage.alpha_identity import OwnerSegment, safe_alpha_component
from rivus.core.infra.storage.store_base import BaseStore
from rivus.core.market_data import paths as market_paths
from rivus.core.research.analysis.signal_pair_correlation_summary_adapter import (
    decode_summary_payload,
    encode_summary_payload,
    summary_object_key,
)
from rivus.core.research.analysis.signal_store import (
    SIGNAL_KEY_PREFIX,
    SIGNAL_PARQUET_SUFFIX,
    PairCorrelation,
    measure_signal_correlation,
)

#: Owned pair keys: ``PREFIX/<owner>/<wv>/<a>/<owner>/<wv>/<b>.json``.
_OWNED_STEM_SEGMENTS = 3
_OWNED_PAIR_PATH_SEGMENTS = _OWNED_STEM_SEGMENTS * 2

# Bulk pair-value reads are pure network latency on 18-byte objects, so
# concurrency buys a linear speedup; 8 matches the existing precedent in
# ``alpha_timeseries_store`` and stays inside boto3's default connection pool.
_BULK_READ_MAX_WORKERS = 8

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend


class MissingSignalError(RuntimeError):
    """A pair's signal frame cannot be loaded.

    Product listings must handle it, since an accepted alpha may have no signal file.
    """


# Payload schema. v1 stored ``{"corr": null}`` for nearly every real pair
# (NaN propagation); v2 the pooled correlation only. v4 adds the per-bar
# cross-sectional correlation, so an owner's cap can compare either (or the larger)
# without a recompute when the owner changes the setting. (v3, never released,
# stored the larger as ``corr``.) Any entry that is not v4 recomputes.
_PAYLOAD_SCHEMA = 4

#: Payload field: ``{stem: score parquet write time, or null when it had none}``. An entry
#: without it was written before the field existed and counts only while neither has one.
_SIGNALS_FIELD = "signals"

#: ``undetermined_reason`` of a marker recording that one signal of the pair had no frame when the
#: /correlations job looked. A marker is not a measured pair: only a reader that asks for it
#: (``include_missing_signal``) sees it, and that reader must drop it once the frame exists.
MISSING_SIGNAL_REASON = "missing_signal"


def _cached_pair(payload: object, signals: dict[str, Optional[float]]) -> Optional[PairCorrelation]:
    """The cached pair a payload holds, or None when it must be recomputed. ``signals`` is the
    current write time of each of the pair's two score parquets."""
    if not isinstance(payload, dict) or payload.get("schema") != _PAYLOAD_SCHEMA:
        return None
    recorded = payload[_SIGNALS_FIELD] if _SIGNALS_FIELD in payload else {}
    if any(recorded.get(stem) != written for stem, written in signals.items()):
        return None
    return PairCorrelation(
        payload.get("corr"),
        payload.get("undetermined_reason"),
        payload.get("cross_sectional_corr"),
    )


def _pair_key(alpha_a: str, alpha_b: str) -> tuple[str, str]:
    """Return ``(alpha_a, alpha_b)`` sorted so ``(a, b)`` and ``(b, a)`` collide."""
    first, second = sorted((alpha_a, alpha_b))
    return first, second


class SignalPairCorrelationStore(BaseStore):
    """Content-addressed cache of pairwise Spearman signal correlations.

    Key: the two owner-scoped alpha storage stems, sorted (each is exactly
    ``owner/worldview/alpha``). Payload ``{"corr": float | null}``: present means
    computed (``null`` = undetermined), absent means never looked at.
    """

    PREFIX: ClassVar[str] = "signal_correlation_pairs"

    def __init__(self, backend: Optional["StorageBackend"] = None) -> None:
        if backend is not None:
            super().__init__(backend)
        else:
            super().__init__(market_paths.get_storage_backend())
        self._signal_listings: dict[str, dict[str, float]] = {}

    def _signal_times(self, *stems: str) -> dict[str, Optional[float]]:
        """The write time of each stem's score parquet, ``None`` when it has none.

        One listing per worldview per store instance, taken before any frame is loaded: a
        signal rewritten later is recorded under its older time, so the pair recomputes.
        """
        times: dict[str, Optional[float]] = {}
        for stem in stems:
            folder = SIGNAL_KEY_PREFIX + stem.rsplit("/", 1)[0] + "/"
            if folder not in self._signal_listings:
                self._signal_listings[folder] = self._backend.list_entries(folder)
            times[stem] = self._signal_listings[folder].get(
                f"{SIGNAL_KEY_PREFIX}{stem}{SIGNAL_PARQUET_SUFFIX}"
            )
        return times

    def _key_parts(self, key: str) -> list[str]:
        prefix = self._resolved_prefix
        rel = key[len(prefix) + 1 :] if prefix else key
        return rel.removesuffix(".json").split("/")

    def _is_owned_pair_key(self, key: str) -> bool:
        """Whether ``key`` is an owned six-segment pair (a legacy 4-segment key is not)."""
        parts = self._key_parts(key)
        return len(parts) == _OWNED_PAIR_PATH_SEGMENTS and all(parts)

    def _stems_of(self, key: str) -> tuple[str, str]:
        """Split a pair storage key back into its two owned stems."""
        parts = self._key_parts(key)
        if not self._is_owned_pair_key(key):
            raise ValueError(
                f"pair cache key {key!r} is not an owned six-segment stem pair "
                f"(got {len(parts)} segments)"
            )
        return (
            "/".join(parts[:_OWNED_STEM_SEGMENTS]),
            "/".join(parts[_OWNED_STEM_SEGMENTS:]),
        )

    def _pair_storage_key(self, stem_a: str, stem_b: str) -> str:
        sorted_a, sorted_b = _pair_key(stem_a, stem_b)
        return self._key(sorted_a, f"{sorted_b}.json")

    def pair_key(self, stem_a: str, stem_b: str) -> str:
        """The key under which :meth:`load_cached_values` reports this pair when it is cached."""
        return self._pair_storage_key(stem_a, stem_b)

    def read_target_summary(self, target_stem: str) -> Optional[dict[str, PairCorrelation]]:
        """Every pair of ``target_stem`` as one object, keyed like :meth:`load_cached_pairs`."""

        try:
            payload = self._read_json(summary_object_key(target_stem))
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        return decode_summary_payload(
            payload,
            schema=_PAYLOAD_SCHEMA,
            target_stem=target_stem,
            pair_key=self.pair_key,
            signal_times=self._signal_times,
        )

    def write_target_summary(self, target_stem: str, pairs: dict[str, PairCorrelation]) -> None:
        """Save ``pairs`` (other stem -> pair) as ``target_stem``'s summary. Last write wins."""

        self._write_json(
            summary_object_key(target_stem),
            encode_summary_payload(_PAYLOAD_SCHEMA, pairs, self._signal_times(target_stem, *pairs)),
            indent=None,
        )

    def record_missing_signal(self, stem_a: str, stem_b: str) -> None:
        """Persist that one signal of the pair has no frame (see ``MISSING_SIGNAL_REASON``)."""
        self._require_same_owner_stems(stem_a, stem_b)
        self._write_json(
            self._pair_storage_key(stem_a, stem_b),
            {
                "corr": None,
                "undetermined_reason": MISSING_SIGNAL_REASON,
                "cross_sectional_corr": None,
                "schema": _PAYLOAD_SCHEMA,
                _SIGNALS_FIELD: self._signal_times(stem_a, stem_b),
            },
        )

    @staticmethod
    def _require_same_owner_stems(stem_a: str, stem_b: str) -> None:
        """Refuse a pair whose stems are not under one owner."""

        def _owner_of(stem: str) -> str:
            parts = stem.split("/")
            if len(parts) != _OWNED_STEM_SEGMENTS or not all(parts):
                raise ValueError(
                    f"pair stem {stem!r} is not an owned three-segment key (owner/worldview/alpha)"
                )
            return parts[0]

        owner_a = _owner_of(stem_a)
        owner_b = _owner_of(stem_b)
        if owner_a != owner_b:
            raise ValueError(
                f"pair stems must share the same owner segment; got {stem_a!r} and {stem_b!r}"
            )

    def load_cached_values(
        self,
        *,
        owner: OwnerSegment,
        worldview_id: str,
        only_involving: Optional[str] = None,
    ) -> dict[str, Optional[float]]:
        """Values-only view of :meth:`load_cached_pairs` (kept for existing callers)."""
        return {
            key: pair.corr
            for key, pair in self.load_cached_pairs(
                owner=owner, worldview_id=worldview_id, only_involving=only_involving
            ).items()
        }

    def load_cached_pairs(
        self,
        *,
        owner: OwnerSegment,
        worldview_id: str,
        only_involving: Optional[str] = None,
        include_missing_signal: bool = False,
    ) -> dict[str, PairCorrelation]:
        """Bulk-load cached pair values for one owner + worldview: one LIST plus a bounded bulk
        read.
        """
        # Listed here too: with no stored pair, a caller loads a frame before any other listing.
        self._signal_times(f"{owner.encoded}/{safe_alpha_component(worldview_id)}/")
        keys = self.list_pair_keys(owner=owner, worldview_id=worldview_id)
        if only_involving is not None:
            keys = [k for k in keys if only_involving in self._stems_of(k)]
        return self.load_pairs(keys, include_missing_signal=include_missing_signal)

    def list_pair_keys(self, *, owner: OwnerSegment, worldview_id: str) -> list[str]:
        """The cached pair keys of one owner + worldview; other keys under it are skipped."""
        prefix = self._key(owner.encoded, safe_alpha_component(worldview_id)) + "/"
        return [key for key in self._backend.list_keys(prefix) if self._is_owned_pair_key(key)]

    def load_pairs(
        self, keys: list[str], *, include_missing_signal: bool = False
    ) -> dict[str, PairCorrelation]:
        """The pairs under ``keys``; a corrupt entry is deleted and omitted so it recomputes."""
        if not keys:
            return {}

        signals = {key: self._signal_times(*self._stems_of(key)) for key in keys}

        def _read_one(key: str) -> tuple[str, Optional[PairCorrelation], bool]:
            try:
                # Not ``_read_json``: it HEADs before every GET, doubling the round trips of
                # a read whose key the LIST just returned. A missing key still raises
                # FileNotFoundError from ``read_bytes``.
                payload = json.loads(self._backend.read_bytes(key).decode("utf-8"))
            except json.JSONDecodeError:
                return key, None, False
            return key, _cached_pair(payload, signals[key]), True

        values: dict[str, PairCorrelation] = {}
        corrupt: list[str] = []
        with ThreadPoolExecutor(max_workers=_BULK_READ_MAX_WORKERS) as executor:
            for key, pair, ok in executor.map(_read_one, keys):
                if not ok:
                    corrupt.append(key)
                elif pair is not None and (
                    include_missing_signal or pair.undetermined_reason != MISSING_SIGNAL_REASON
                ):  # a stale entry is omitted, so it recomputes
                    values[key] = pair
        for key in corrupt:
            self._backend.delete(key)
        return values

    def get_or_compute(
        self,
        stem_a: str,
        stem_b: str,
        load_frame: Callable[[str], Optional[pd.DataFrame]],
        *,
        known_values: Optional[dict[str, Optional[float]]] = None,
    ) -> Optional[float]:
        """Value-only view of :meth:`get_or_compute_pair` (kept for existing callers)."""
        known = (
            None
            if known_values is None
            else {key: PairCorrelation(corr, None) for key, corr in known_values.items()}
        )
        return self.get_or_compute_pair(stem_a, stem_b, load_frame, known_pairs=known).corr

    def get_or_compute_pair(
        self,
        stem_a: str,
        stem_b: str,
        load_frame: Callable[[str], Optional[pd.DataFrame]],
        *,
        known_pairs: Optional[dict[str, PairCorrelation]] = None,
    ) -> PairCorrelation:
        """Pairwise correlation for ``(stem_a, stem_b)``, full owner-scoped stems (a bare alpha
        id is not unique across tenants).

        ``known_values`` answers hits from memory; without it each pair costs an exists and a
        read. A corrupt entry is deleted and recomputed, else listings would keep matching it.
        """
        self._require_same_owner_stems(stem_a, stem_b)
        key = self._pair_storage_key(stem_a, stem_b)
        signals = self._signal_times(stem_a, stem_b)
        if known_pairs is not None:
            if key in known_pairs:
                return known_pairs[key]
        elif self._exists(key):
            try:
                payload = self._read_json(key)
            except json.JSONDecodeError:
                self._backend.delete(key)
            else:
                cached = _cached_pair(payload, signals)
                if cached is not None and cached.undetermined_reason != MISSING_SIGNAL_REASON:
                    return cached

        df_a = load_frame(stem_a)
        if df_a is None:
            raise MissingSignalError(f"No signal frame for {stem_a!r}")
        df_b = load_frame(stem_b)
        if df_b is None:
            raise MissingSignalError(f"No signal frame for {stem_b!r}")

        measure = measure_signal_correlation(df_a, df_b)
        pair = PairCorrelation(
            measure.pooled,
            None if measure.pooled_undetermined is None else measure.pooled_undetermined.value,
            measure.cross_sectional,
        )
        self._write_json(
            key,
            {
                "corr": pair.corr,
                "undetermined_reason": pair.undetermined_reason,
                "cross_sectional_corr": pair.cross_sectional_corr,
                "n_cross_sectional_bars": measure.n_cross_sectional_bars,
                "schema": _PAYLOAD_SCHEMA,
                _SIGNALS_FIELD: signals,
            },
        )
        return pair

"""AlphaPoolFeatureLoader: alpha pool signal values as ML features.

signal[T] predicts returns from T+1: signals use only bars <= T. ``entries`` win over
``pools_path``; ranked by IC; columns ``alpha_<worldview_id>__<alpha_id>``.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import pandas as pd

from rivus.core.infra.storage.alpha_identity import OwnerSegment, alpha_feature_name
from rivus.core.market_data import paths as market_paths
from rivus.core.market_data.bar_stream.shared.bar_producer_constant import MAX_LOG_DETAIL_CHARS
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.research.analysis.signal_store import (
    load_signal_score_frame,
    owned_signal_key_for_marker,
    signal_stem_from_key,
)
from rivus.core.research.features.alpha.metric_names import metric_value_any_spelling

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend

logger = logging.getLogger(__name__)

# Standing order 13: a missing/unreadable alpha signal is skipped loudly. The load fails when no
# alpha loads, when more than this share of the requested alphas is skipped, or when fewer than
# MIN_ALPHAS_AFTER_SKIP remain. A model trained on a partial feature set is flagged, never
# NaN-filled.
MAX_SKIPPED_ALPHA_FRACTION = 0.20
MIN_ALPHAS_AFTER_SKIP = 5


def skip_limit_crossed(requested: int, skipped: int) -> bool:
    """SO-13: True when ``skipped`` of ``requested`` alphas is too many for a partial set to
    stand."""
    remaining = requested - skipped
    return bool(skipped) and (
        remaining == 0
        or skipped / requested > MAX_SKIPPED_ALPHA_FRACTION
        or remaining < MIN_ALPHAS_AFTER_SKIP
    )


class AlphaSkipLimitError(ValueError):
    """Too many alpha signals were unreadable for a partial feature set to stand."""


@dataclass(frozen=True)
class AlphaPoolSource:
    """Where the pool entries come from: explicit ``entries``, or the ``alpha_pools.json`` at
    ``pools_path`` (relative paths resolve against ``repo_root``, default the working
    directory)."""

    pools_path: Optional[str] = None
    entries: Optional[Sequence[dict]] = None
    repo_root: Optional[Path] = None

    def __post_init__(self) -> None:
        if self.entries is None and self.pools_path is None:
            raise ValueError("AlphaPoolFeatureLoader requires entries or an explicit pools_path")


class AlphaPoolFeatureLoader:
    """Load alpha pool signal values and reshape them into ML feature DataFrames."""

    _SIGNAL_PREFIX = "alpha_"

    def __init__(
        self,
        source: AlphaPoolSource,
        top_n: Optional[int] = None,
        backend: Optional["StorageBackend"] = None,
        allowed_signal_ids: Optional[Sequence[str]] = None,
        *,
        owner: OwnerSegment,
    ) -> None:
        """A relative ``source.pools_path`` resolves against ``source.repo_root`` or the CWD.

        ``source.entries`` take precedence; ``top_n`` keeps the top by IC.
        ``allowed_signal_ids`` keeps only those and raises on a missing one (empty means no
        filter). A row's ``signal_store_path`` is tenant-influenced: it must equal the key
        derived from ``owner``, never read as a location.
        """
        self._pools_path_raw = source.pools_path
        self._provided_entries = list(source.entries) if source.entries is not None else None
        self._top_n = top_n
        self._allowed_signal_ids = (
            list(allowed_signal_ids) if allowed_signal_ids is not None else None
        )
        self._repo_root = (
            Path(source.repo_root).resolve() if source.repo_root is not None else Path.cwd()
        )
        if backend is None:
            backend = market_paths.get_storage_backend()
        self._backend = backend
        self._owner = owner
        self._entries: Optional[List[dict]] = None
        self._feature_names: Optional[List[str]] = None
        self._skipped_units: List[dict] = []
        self._source_columns: set[str] = set()

    def _resolve_pools_path(self) -> Path:
        if self._pools_path_raw is None:
            raise ValueError("AlphaPoolFeatureLoader has entries but no pools_path")
        p = Path(self._pools_path_raw)
        if not p.is_absolute():
            p = self._repo_root / p
        return p

    def _load_pool_entries(self) -> List[dict]:
        """Read the pool JSON and return (optionally truncated) sorted entries."""
        if self._entries is not None:
            return self._entries
        if self._provided_entries is not None:
            entries = list(self._provided_entries)
        else:
            path = self._resolve_pools_path()
            if not path.exists():
                raise FileNotFoundError(f"Alpha pool JSON not found: {path}")
            file_port = require_local_file_io()
            data = json.loads(file_port.read_bytes(path))
            if not isinstance(data, dict) or "alpha_pool" not in data:
                raise ValueError(f"Alpha pool JSON {path} missing top-level 'alpha_pool' key.")
            entries = list(data["alpha_pool"])
        # Restrict to explicitly named signal ids before any ranking or
        # truncation, so top_n cannot silently drop a signal the caller pinned.
        # An empty allowlist means "every accepted signal" and applies no filter.
        if self._allowed_signal_ids:
            wanted = set(self._allowed_signal_ids)
            available = {e.get("alpha_id") for e in entries}
            missing = sorted(wanted - available)
            if missing:
                raise ValueError(
                    f"alpha_signal_ids not found in the alpha pool: {missing}. "
                    f"Available alpha_ids: {sorted(a for a in available if a)}. "
                    "A requested signal is never silently dropped."
                )
            entries = [e for e in entries if e.get("alpha_id") in wanted]
        # Sort descending by IC under either spelling (None/missing -> -inf so
        # they sort last).
        entries.sort(
            key=lambda e: metric_value_any_spelling(e, "ic") or float("-inf"), reverse=True
        )
        if self._top_n is not None and self._top_n > 0:
            entries = entries[: self._top_n]
        self._entries = entries
        return entries

    def feature_names(self) -> List[str]:
        """Feature column names in IC-descending order, one per canonical alpha identity."""
        if self._feature_names is not None:
            return list(self._feature_names)
        entries = self._load_pool_entries()
        names: List[str] = []
        seen: set = set()
        for e in entries:
            col = self._entry_feature_name(e)
            if col in seen:
                continue
            seen.add(col)
            names.append(col)
        self._feature_names = names
        return list(names)

    def _entry_feature_name(self, entry: dict) -> str:
        alpha_id = entry.get("alpha_id")
        worldview_id = entry.get("worldview_id")
        if not alpha_id or not worldview_id:
            raise ValueError(
                "alpha pool entries must include worldview_id and alpha_id; "
                f"got worldview_id={worldview_id!r}, alpha_id={alpha_id!r}"
            )
        return alpha_feature_name(worldview_id, alpha_id, prefix=self._SIGNAL_PREFIX)

    def _signal_key(self, entry: dict) -> str:
        """The owner-derived store key for one entry (the stored marker is never read as a
        location; an empty marker raises)."""
        return owned_signal_key_for_marker(
            owner=self._owner,
            worldview_id=str(entry["worldview_id"]),
            alpha_id=str(entry["alpha_id"]),
            signal_store_path=entry.get("signal_store_path"),
        )

    def _load_signal_frame(self, entry: dict) -> pd.DataFrame:
        """Read one entry's persisted signal panel through the signal store.

        No local-filesystem fallback and no ``None`` return: the store owns the key convention
        and an absent artifact raises ``FileNotFoundError``. :meth:`load_per_instrument` turns
        that (and an unreadable parquet) into a loudly skipped alpha, never an all-NaN column.
        """
        expected = self._signal_key(entry)
        frame = load_signal_score_frame(signal_stem_from_key(expected), backend=self._backend)
        if frame is None:
            raise FileNotFoundError(f"no signal parquet stored at {expected!r}")
        return frame

    def _enforce_skip_limits(self, requested: int) -> None:
        skipped = len(self._skipped_units)
        remaining = requested - skipped
        if skip_limit_crossed(requested, skipped):
            first = self._skipped_units[0]
            raise AlphaSkipLimitError(
                f"{skipped}/{requested} alpha signals unreadable ({remaining} remain; cap "
                f"{MAX_SKIPPED_ALPHA_FRACTION:.0%}, min {MIN_ALPHAS_AFTER_SKIP}); first: "
                f"{safe_log_text(first['alpha_id'])}: "
                f"{safe_log_text(first['reason'], MAX_LOG_DETAIL_CHARS)}"
            )

    @property
    def skipped_units(self) -> List[dict]:
        """``{alpha_id, reason}`` for each alpha skipped by the last load (SO-13); empty if none."""
        return list(self._skipped_units)

    @property
    def partial_features(self) -> bool:
        """True when the last load skipped at least one alpha: not promotable as edge evidence."""
        return bool(self._skipped_units)

    def _read_alpha_frame(
        self, entry: dict, idx: int, total: int, strict: bool
    ) -> Optional[pd.DataFrame]:
        """One entry's UTC-indexed signal frame; ``None`` when skipped (non-strict, SO-13)."""
        sig_path_raw = entry.get("signal_store_path")
        if idx == 1 or idx == total or idx % 25 == 0:
            logger.debug(
                "Alpha pool loader: reading %d/%d alpha=%s path=%s",
                idx,
                total,
                safe_log_text(str(entry.get("alpha_id") or entry.get("id"))),
                safe_log_text(str(sig_path_raw or "<missing>")),
            )
        started_at = time.perf_counter()
        key = self._signal_key(entry)  # a tenant-path mismatch is a security error, not a skip
        try:
            df = self._load_signal_frame(entry)
        # absent/corrupt artifact: one unit (SO-13)
        except (FileNotFoundError, ValueError) as exc:
            if strict:
                raise
            reason = f"{stored_class_name(exc)}: {exc}"[:300]
            self._skipped_units.append({"alpha_id": str(entry["alpha_id"]), "reason": reason})
            logger.warning(
                "alpha_signal_skipped",
                extra={"alpha_id": str(entry["alpha_id"]), "key": key, "reason": reason},
            )
            return None
        elapsed_s = time.perf_counter() - started_at
        if elapsed_s >= 10:
            logger.warning(
                "Alpha pool loader: slow signal read %.1fs alpha=%s path=%s",
                elapsed_s,
                safe_log_text(str(entry.get("alpha_id") or entry.get("id"))),
                safe_log_text(str(sig_path_raw or "<missing>")),
            )
        df.index = self._utc_index(df.index)
        return df

    @staticmethod
    def _utc_index(index: pd.Index) -> pd.DatetimeIndex:
        if not isinstance(index, pd.DatetimeIndex):
            return pd.to_datetime(index, utc=True)
        if index.tz is None:
            return index.tz_localize("UTC")
        if str(index.tz) != "UTC":
            return index.tz_convert("UTC")
        return index

    def _aligned_frame(
        self, feature_names: List[str], alpha_map: Dict[str, pd.Series]
    ) -> pd.DataFrame:
        """One instrument's IC-ordered frame; alphas without this instrument are NaN."""
        present_cols = [name for name in feature_names if name in alpha_map]
        frame = pd.concat([alpha_map[name].rename(name) for name in present_cols], axis=1)
        for col in feature_names:
            if col not in alpha_map:
                frame[col] = float("nan")
        frame = frame[feature_names]
        frame.index = self._utc_index(frame.index)
        frame.index.name = "timestamp"
        return frame

    def load_per_instrument(self, *, strict: bool = True) -> Dict[str, pd.DataFrame]:
        """Load all signal parquets and pivot into per-instrument DataFrames.

        Returns:
            Dict mapping ``instrument_id`` -> DataFrame with UTC DatetimeIndex
            and one column per alpha (``alpha_<worldview_id>__<alpha_id>``).  Columns are
            ordered by ``feature_names()`` (IC-descending).  Missing
            (signal, instrument) pairs are filled with NaN.

        ``strict=True`` (default; every inference/live caller) raises on the first absent or
        unreadable signal, so a live alpha never silently runs on a narrower feature set.
        ML training passes ``strict=False``: an alpha whose signal artifact is absent or
        unreadable is skipped loudly (logged
        ``alpha_signal_skipped``, listed in :attr:`skipped_units`), its column is removed from
        :meth:`feature_names`, and :attr:`partial_features` is set. It is never NaN-filled.
        """
        entries = self._load_pool_entries()
        feature_names = self.feature_names()
        if not feature_names:
            return {}
        self._skipped_units = []
        self._source_columns = set()

        # Maps instrument -> alpha column -> Series.
        per_alpha_by_inst: Dict[str, Dict[str, pd.Series]] = {}
        name_to_entry = {self._entry_feature_name(e): e for e in entries}
        total_features = len(feature_names)
        logger.info("Alpha pool loader: reading %d signal parquet(s).", total_features)

        for idx, alpha_col in enumerate(feature_names, start=1):
            entry = name_to_entry.get(alpha_col)
            if entry is None:
                continue
            df = self._read_alpha_frame(entry, idx, total_features, strict)
            if df is None:
                continue
            self._source_columns.update(str(name) for name in df.columns)
            for inst in df.columns:
                # Keys are the artifact columns. The us_equity: alias is resolved
                # when a caller asks for an id, not by duplicating the series here.
                per_alpha_by_inst.setdefault(str(inst), {})[alpha_col] = df[inst]

        self._enforce_skip_limits(len(feature_names))
        if self._skipped_units:
            skipped_ids = {u["alpha_id"] for u in self._skipped_units}
            feature_names = [
                n for n in feature_names if str(name_to_entry[n]["alpha_id"]) not in skipped_ids
            ]
            self._feature_names = feature_names
            total_features = len(feature_names)

        result = {
            inst: self._aligned_frame(feature_names, alpha_map)
            for inst, alpha_map in per_alpha_by_inst.items()
        }

        logger.info(
            "Alpha pool loader: completed %d signal parquet(s); instruments covered=%d.",
            total_features,
            len(result),
        )
        return result

    @property
    def source_columns(self) -> frozenset[str]:
        """Parquet column names from the last load, before any ``us_equity:`` alias."""
        return frozenset(self._source_columns)

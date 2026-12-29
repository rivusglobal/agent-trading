"""LabelStore — Parquet-backed persistence for pre-computed target labels."""

from __future__ import annotations

import hashlib
import io
import json
import logging
from typing import TYPE_CHECKING, ClassVar, Dict, List, Optional

import numpy as np
import pandas as pd

from rivus.core.infra.storage.store_base import KeyedStore
from rivus.core.market_data import paths as market_paths
from rivus.core.market_data.paths import instrument_file_name
from rivus.core.research.analysis.rank import average_ranks

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend

logger = logging.getLogger(__name__)


class LabelCacheMissError(FileNotFoundError):
    """Raised when a requested label file does not exist in the store."""


class LabelStore(KeyedStore):
    """Reads and writes label DataFrames to Parquet files."""

    PREFIX: ClassVar[str] = "labels"

    def __init__(self, backend: Optional["StorageBackend"] = None) -> None:
        if backend is not None:
            super().__init__(backend)
            self._prefix_override = ""
        else:
            super().__init__(market_paths.get_storage_backend())
            # Default: rely on class PREFIX ("labels"); no override set.

    @property
    def _prefix(self) -> str:
        return self._resolved_prefix

    def _key(self, label_horizon: int, instrument_id: str) -> str:
        safe_id = instrument_file_name(instrument_id)
        return self._join_key(str(label_horizon), f"{safe_id}.parquet")

    def _meta_key(self, label_horizon: int, instrument_id: str) -> str:
        safe_id = instrument_file_name(instrument_id)
        return self._join_key(str(label_horizon), f"{safe_id}.meta.json")

    @staticmethod
    def compute_label_config_hash(label_config: Dict[str, object]) -> str:
        """Return a stable md5 hex digest of ``label_config``.

        The config is serialised with ``sort_keys=True`` so the hash is
        insensitive to dict ordering. Callers are expected to pass only
        fields that genuinely affect label computation (e.g. horizon,
        feature window, instruments, target_spec).
        """
        encoded = json.dumps(label_config, sort_keys=True, default=str).encode("utf-8")
        return hashlib.md5(encoded).hexdigest()

    def _read_stored_hash(self, label_horizon: int, instrument_id: str) -> Optional[str]:
        meta_key = self._meta_key(label_horizon, instrument_id)
        if not self._backend.exists(meta_key):
            return None
        raw = self._backend.read_bytes(meta_key)
        meta = json.loads(raw.decode("utf-8"))
        val = meta.get("config_hash")
        return str(val) if val is not None else None

    def _invalidate(
        self,
        label_horizon: int,
        instrument_id: str,
        old_hash: Optional[str],
        new_hash: str,
    ) -> None:
        """Delete cached parquet + sidecar and log the invalidation at INFO."""
        parquet_key = self._key(label_horizon, instrument_id)
        meta_key = self._meta_key(label_horizon, instrument_id)
        self._backend.delete(parquet_key)
        self._backend.delete(meta_key)
        old_prefix = old_hash[:8] if old_hash else "none"
        logger.info(
            "Label cache invalidated: config changed (old=%s, new=%s) for instrument=%s horizon=%d",
            old_prefix,
            new_hash[:8],
            instrument_id,
            label_horizon,
        )

    def exists(self, label_horizon: int, instrument_id: str) -> bool:
        return self._backend.exists(self._key(label_horizon, instrument_id))

    def load(
        self,
        label_horizon: int,
        instrument_id: str,
        expected_config_hash: Optional[str] = None,
    ) -> pd.DataFrame:
        """Load a cached label DataFrame.

        When ``expected_config_hash`` is provided, the stored sidecar hash
        must match — otherwise the cache entry is invalidated (parquet +
        sidecar deleted) and ``LabelCacheMissError`` is raised so the
        caller can recompute.
        """
        key = self._key(label_horizon, instrument_id)
        if not self._backend.exists(key):
            raise LabelCacheMissError(
                f"No cached labels for instrument '{instrument_id}' "
                f"with horizon {label_horizon}. Key: {key}"
            )
        if expected_config_hash is not None:
            stored = self._read_stored_hash(label_horizon, instrument_id)
            if stored != expected_config_hash:
                self._invalidate(label_horizon, instrument_id, stored, expected_config_hash)
                raise LabelCacheMissError(
                    f"Label cache invalidated for instrument '{instrument_id}' "
                    f"with horizon {label_horizon}: config hash mismatch."
                )
        return pd.read_parquet(io.BytesIO(self._backend.read_bytes(key)))

    def save(
        self,
        label_horizon: int,
        instrument_id: str,
        df: pd.DataFrame,
        config_hash: Optional[str] = None,
    ) -> None:
        """Save a label DataFrame. When ``config_hash`` is supplied, a
        ``<safe_id>.meta.json`` sidecar is written alongside the parquet
        so that future loads can detect config changes.
        """
        key = self._key(label_horizon, instrument_id)
        buf = io.BytesIO()
        df.to_parquet(buf)
        self._backend.write_bytes(key, buf.getvalue())
        if config_hash is not None:
            meta_key = self._meta_key(label_horizon, instrument_id)
            meta_bytes = json.dumps({"config_hash": config_hash}, sort_keys=True).encode("utf-8")
            self._backend.write_bytes(meta_key, meta_bytes)

    @staticmethod
    def build_labels(
        close_prices: Dict[str, pd.Series],
        instruments: List[str],
        label_horizon: int,
    ) -> Dict[str, pd.DataFrame]:
        """Pre-compute all 6 label types for each instrument."""
        h = label_horizon

        # Step 1: Compute per-instrument raw_return + price_flips
        per_inst: Dict[str, pd.DataFrame] = {}

        for inst in instruments:
            if inst not in close_prices:
                continue
            cp = close_prices[inst]
            n = len(cp)
            if n <= h:
                continue

            usable = n - h
            timestamps = cp.index[:usable]
            close_vals = cp.values

            # Raw forward return over the horizon.
            raw_ret = (close_vals[h:] - close_vals[:usable]) / close_vals[:usable]

            # Log of one plus the raw return.
            log_ret = np.log1p(raw_ret)

            # Indicator that the raw return is positive.
            binary = (raw_ret > 0).astype(np.float64)

            # Absolute value of the raw return.
            abs_ret = np.abs(raw_ret)

            # price_flips: count direction changes in close[t:t+h]
            flips = np.zeros(usable, dtype=np.float64)
            for i in range(usable):
                future = close_vals[i : i + h]
                diffs = np.diff(future)
                signs = np.sign(diffs)
                if len(signs) >= 2:
                    flips[i] = float(np.sum(signs[1:] != signs[:-1]))

            per_inst[inst] = pd.DataFrame(
                {
                    "raw_return": raw_ret,
                    "log_return": log_ret,
                    "binary": binary,
                    "abs_return": abs_ret,
                    "price_flips": flips,
                },
                index=timestamps,
            )

        # Step 2: Compute cs_rank cross-sectionally per timestamp
        # Gather all instruments that share each timestamp
        all_timestamps = set()
        for inst in per_inst:
            all_timestamps.update(per_inst[inst].index.tolist())

        for t in all_timestamps:
            # Collect raw_return across instruments at this timestamp
            inst_returns: Dict[str, float] = {}
            for inst in per_inst:
                df = per_inst[inst]
                if t in df.index:
                    inst_returns[inst] = df.loc[t, "raw_return"]

            n_inst = len(inst_returns)
            if n_inst == 0:
                continue

            # Percentile rank; equal returns share their average rank
            insts_sorted = list(inst_returns.keys())
            vals = np.array([inst_returns[k] for k in insts_sorted])
            pct_ranks = average_ranks(vals) / float(n_inst)

            for j, inst in enumerate(insts_sorted):
                per_inst[inst].loc[t, "cs_rank"] = pct_ranks[j]

        return per_inst

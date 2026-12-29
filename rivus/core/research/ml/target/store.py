"""TargetStore — Parquet-backed persistence for computed targets."""

from __future__ import annotations

import hashlib
import io
import json
from typing import TYPE_CHECKING, ClassVar, Dict, Optional

import pandas as pd

from rivus.core.infra.storage.store_base import KeyedStore
from rivus.core.market_data import paths as market_paths
from rivus.core.market_data.paths import instrument_file_name

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend


class TargetCacheMissError(FileNotFoundError):
    """Raised when a requested target file does not exist in the store."""


def compute_model_config_hash(model_config: Dict[str, object]) -> str:
    """Deterministic 16-char hex ``sha256`` of ``model_config`` (``sort_keys=True``), used by
    TargetStore so targets saved under one config are never loaded under another.
    """
    payload = json.dumps(model_config, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


class TargetStore(KeyedStore):
    """Reads and writes target DataFrames to Parquet files."""

    PREFIX: ClassVar[str] = "targets"

    def __init__(self, backend: Optional["StorageBackend"] = None) -> None:
        if backend is not None:
            super().__init__(backend)
            self._prefix_override = ""
        else:
            super().__init__(market_paths.get_storage_backend())
            # Default: rely on class PREFIX ("targets"); no override set.

    @property
    def _prefix(self) -> str:
        return self._resolved_prefix

    def _key(self, spec_hash: str, instrument_id: str) -> str:
        safe_id = instrument_file_name(instrument_id)
        return self._join_key(spec_hash, f"{safe_id}.parquet")

    def exists(self, spec_hash: str, instrument_id: str) -> bool:
        return self._backend.exists(self._key(spec_hash, instrument_id))

    def load(self, spec_hash: str, instrument_id: str) -> pd.DataFrame:
        key = self._key(spec_hash, instrument_id)
        if not self._backend.exists(key):
            raise TargetCacheMissError(
                f"No cached targets for instrument '{instrument_id}' "
                f"with spec hash '{spec_hash}'. Key: {key}"
            )
        return pd.read_parquet(io.BytesIO(self._backend.read_bytes(key)))

    def save(self, spec_hash: str, instrument_id: str, df: pd.DataFrame) -> None:
        key = self._key(spec_hash, instrument_id)
        buf = io.BytesIO()
        df.to_parquet(buf)
        self._backend.write_bytes(key, buf.getvalue())

    def save_for_config(
        self,
        model_config: Dict[str, object],
        instrument_id: str,
        df: pd.DataFrame,
    ) -> None:
        """Save targets keyed by a hash of the model config dict."""
        self.save(compute_model_config_hash(model_config), instrument_id, df)

    def load_for_config(
        self,
        model_config: Dict[str, object],
        instrument_id: str,
    ) -> Optional[pd.DataFrame]:
        """
        Load targets previously saved under the same model config.

        Returns None when no targets exist for the current config hash +
        instrument (either because the file is absent or because it was
        written under a different config). The caller is expected to
        recompute in that case.
        """
        spec_hash = compute_model_config_hash(model_config)
        key = self._key(spec_hash, instrument_id)
        if not self._backend.exists(key):
            return None
        return pd.read_parquet(io.BytesIO(self._backend.read_bytes(key)))

    def exists_for_config(
        self,
        model_config: Dict[str, object],
        instrument_id: str,
    ) -> bool:
        """Check if targets exist for the given model config + instrument."""
        return self.exists(compute_model_config_hash(model_config), instrument_id)

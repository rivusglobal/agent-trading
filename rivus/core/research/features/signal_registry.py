"""Signal Registry"""

import json
import threading
from pathlib import Path
from typing import Dict, Optional

from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.research.features.signal_definition import SignalDefinition


class SignalRegistry:
    """In-memory registry of SignalDefinition objects."""

    def __init__(self, persist_path: Optional[Path] = None) -> None:
        self._by_hash: Dict[str, SignalDefinition] = {}
        self._by_name: Dict[str, SignalDefinition] = {}
        self._by_stem: Dict[str, SignalDefinition] = {}
        self._persist_path: Optional[Path] = (
            Path(persist_path) if persist_path is not None else None
        )
        self._lock = threading.Lock()

        if self._persist_path is not None and self._persist_path.exists():
            self._load()

    def register(self, defn: SignalDefinition) -> None:
        """Register a SignalDefinition. Idempotent for the same definition."""
        with self._lock:
            self._by_hash[defn.formula_hash] = defn
            self._by_name[defn.name] = defn
            self._by_stem[defn.feature_filename_stem] = defn
            if self._persist_path is not None:
                self._save()

    def lookup(self, formula_hash: str) -> SignalDefinition:
        """
        Retrieve a SignalDefinition by formula_hash.

        Raises:
            KeyError: If formula_hash is not registered.
        """
        return self._by_hash[formula_hash]

    def lookup_by_name(self, name: str) -> SignalDefinition:
        """
        Retrieve a SignalDefinition by signal name.

        Raises:
            KeyError: If name is not registered.
        """
        return self._by_name[name]

    def lookup_by_feature_stem(self, stem: str) -> SignalDefinition:
        """
        Retrieve a SignalDefinition by its descriptive feature_filename_stem
        (v2).

        Raises:
            KeyError: If stem is not registered.
        """
        return self._by_stem[stem]

    def load_from_dir(self, signals_dir: Path) -> None:
        """Scan signals_dir for *.meta.json files and register each definition."""
        signals_dir = Path(signals_dir)
        if not signals_dir.exists():
            return
        file_port = require_local_file_io()
        for meta_path in file_port.glob(signals_dir, "*.meta.json"):
            meta = json.loads(file_port.read_bytes(meta_path))
            params_raw = meta.get("params", [])
            # Stored as list of [k, v] pairs — reconstruct as tuple of tuples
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
            self.register(defn)

    def _save(self) -> None:
        """Atomically write the registry to self._persist_path as JSON.

        Caller must hold ``self._lock``.
        """
        assert self._persist_path is not None

        # Serialize by hash to preserve a deterministic, unique signal list.
        signals = []
        for formula_hash in sorted(self._by_hash):
            defn = self._by_hash[formula_hash]
            signals.append(
                {
                    "formula_hash": defn.formula_hash,
                    "name": defn.name,
                    "formula_string": defn.formula_string,
                    "description": defn.description,
                    "family": defn.family,
                    "params": [list(p) for p in defn.params],
                }
            )
        payload = {"version": 1, "signals": signals}

        require_local_file_io().atomic_write_bytes(
            self._persist_path, json.dumps(payload, indent=2).encode()
        )

    def _load(self) -> None:
        """Load the registry from self._persist_path into memory.

        Caller must NOT hold self._lock (called only from __init__ before
        the registry is published).
        """
        assert self._persist_path is not None
        file_port = require_local_file_io()
        payload = json.loads(file_port.read_bytes(self._persist_path))
        signals = payload.get("signals", [])
        for entry in signals:
            params_raw = entry.get("params", [])
            if params_raw and isinstance(params_raw[0], (list, tuple)):
                params = tuple(tuple(p) for p in params_raw)
            else:
                params = tuple(params_raw)
            defn = SignalDefinition(
                name=entry["name"],
                formula_string=entry["formula_string"],
                description=entry["description"],
                family=entry["family"],
                params=params,
            )
            self._by_hash[defn.formula_hash] = defn
            self._by_name[defn.name] = defn
            self._by_stem[defn.feature_filename_stem] = defn


# Module-level singleton
SIGNAL_REGISTRY = SignalRegistry()

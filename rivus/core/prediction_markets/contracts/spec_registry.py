"""PredictionContractSpecRegistry — process-wide lazy singleton of contract specs."""

from __future__ import annotations

import threading
from datetime import datetime
from types import MappingProxyType
from typing import Dict, List, Mapping, Optional

from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.discovery.spec_loader import SpecLoader


class PredictionContractSpecRegistry:
    """Lazy singleton registry of ``PredictionContractSpec`` keyed by instrument_id."""

    _instance: Optional["PredictionContractSpecRegistry"] = None
    _instance_lock = threading.Lock()

    def __init__(self, loader: SpecLoader) -> None:
        self._lock = threading.RLock()
        self._specs: Mapping[str, PredictionContractSpec] = self._build_mapping(loader)

    @classmethod
    def bootstrap(cls, loader: SpecLoader) -> "PredictionContractSpecRegistry":
        """Initialise the process-wide singleton from a loader."""
        with cls._instance_lock:
            cls._instance = cls(loader)
            return cls._instance

    @classmethod
    def instance(cls) -> "PredictionContractSpecRegistry":
        """Return the bootstrapped singleton or raise."""
        with cls._instance_lock:
            if cls._instance is None:
                raise RuntimeError("registry not bootstrapped")
            return cls._instance

    def get(self, instrument_id: str) -> PredictionContractSpec:
        """Return the spec for ``instrument_id`` or raise ``KeyError``."""
        return self._specs[instrument_id]

    def get_optional(self, instrument_id: str) -> Optional[PredictionContractSpec]:
        """Return the spec for ``instrument_id`` or ``None``."""
        return self._specs.get(instrument_id)

    def snapshot(self) -> Dict[str, PredictionContractSpec]:
        """Return a defensive copy for atomic rolling-universe extension."""
        with self._lock:
            return dict(self._specs)

    def by_underlying(self, underlying: str) -> List[PredictionContractSpec]:
        """Return all specs for a given underlying symbol."""
        return [s for s in self._specs.values() if s.underlying == underlying]

    def active_at(self, when: datetime) -> List[PredictionContractSpec]:
        """Return specs whose expiry is strictly after ``when``."""
        return [s for s in self._specs.values() if s.expiry > when]

    def reload(self, loader: SpecLoader) -> None:
        """Re-run the loader and replace the snapshot atomically."""
        with self._lock:
            self._specs = self._build_mapping(loader)

    @staticmethod
    def _build_mapping(loader: SpecLoader) -> Mapping[str, PredictionContractSpec]:
        specs = loader.load()
        d: Dict[str, PredictionContractSpec] = {}
        for spec in specs:
            d[spec.instrument_id] = spec
        return MappingProxyType(d)

"""Backend-agnostic model persistence.

Artifacts are either a raw ``lgb.Booster`` (``WalkForwardBacktestTrainer``) or a
``PredictionModel`` (``LGBModel``/``XGBModel``/...); ``save()`` dispatches with one
``isinstance`` check. ``load()`` always returns a ``PredictionModel``, LightGBM wrapped
via ``LGBModel.from_booster``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Tuple

from rivus.core.infra.storage.backend_hook import require_storage_backend_factory
from rivus.core.infra.storage.base import (
    ABSENT_VERSION,
    ConditionalWriteBackend,
    StorageWriteConflictError,
)
from rivus.core.market_data import paths as market_paths
from rivus.core.market_data.paths import model_cache_local_root
from rivus.core.research.ml.constant import (
    MODEL_METADATA_FIELD_LABEL_TYPE,
    MODEL_METADATA_FIELD_TRAINED_AT,
    MODEL_METADATA_FIELD_TRAINING_JOB_ID,
    TRAINING_WINDOW_END_DATE_ONLY_RE,
)
from rivus.core.research.ml.models.backend_registry import create_backend
from rivus.core.research.ml.models.lgb_model import LGBModel
from rivus.core.research.ml.models.protocol import PredictionModel
from rivus.core.research.ml.models.types import ModelBackend

if TYPE_CHECKING:
    import lightgbm as lgb

    from rivus.core.infra.storage.base import StorageBackend

# Extension used for the binary-weights blob per backend. Lightgbm keeps its
# historical ".lgb" extension so old tooling that globs "*.lgb" still finds
# it; other backends get their own registry-value-derived extension.
MODEL_FILE_EXTENSIONS: dict[ModelBackend, str] = {
    ModelBackend.LIGHTGBM: "lgb",
    ModelBackend.XGBOOST: "ubj",
    ModelBackend.MLP: "mlp",
    ModelBackend.TRANSFORMER: "transformer",
    ModelBackend.TRA: "tra",
    ModelBackend.DOUBLE_ENSEMBLE: "double_ensemble",
}

MODEL_METADATA_FIELD_TRAINING_SAMPLES = "training_samples"
MODEL_METADATA_FIELD_STATUS = "status"
MODEL_STATUS_COMPLETED = "completed"


@dataclass(frozen=True)
class ModelSlot:
    """Which stored variant of a model version: global, per-instrument, per-head or per-seed."""

    instrument_id: Optional[str] = None
    head_name: Optional[str] = None
    seed_idx: Optional[int] = None


class ModelNotFoundError(FileNotFoundError):
    """Raised when a requested model version does not exist in the store."""


def training_end_instant(training_window_end: str) -> datetime:
    """The last naive-UTC instant whose data a model's training window covered.

    A date-only value (``YYYY-MM-DD``) covers that whole UTC day, so it maps to
    the day's last microsecond, not its midnight: a model trained through day D
    must not be selectable for a bar inside day D. A full-precision ISO value is
    taken as-is (tz-aware values converted to UTC). Raises ``ValueError`` on an
    unparseable value.
    """
    if TRAINING_WINDOW_END_DATE_ONLY_RE.fullmatch(training_window_end):
        day_start = datetime.strptime(training_window_end, "%Y-%m-%d")
        return day_start + timedelta(days=1) - timedelta(microseconds=1)
    instant = datetime.fromisoformat(training_window_end)
    if instant.tzinfo is not None:
        instant = instant.astimezone(timezone.utc).replace(tzinfo=None)
    return instant


def compute_model_version_hash(
    feature_spec_version: str,
    hyperparams: dict,
    training_start: str,
    training_end: str,
    label_type: str = "",
) -> str:
    """
    Compute a deterministic 8-char hex hash for a model version.

    Hash is derived from (feature_spec_version, label_type,
    sorted_hyperparams_tuple, training_start, training_end).
    Dict insertion order does not affect the result.
    """
    payload = (
        feature_spec_version,
        label_type,
        tuple(sorted(hyperparams.items())),
        training_start,
        training_end,
    )
    return hashlib.sha256(str(payload).encode()).hexdigest()[:8]


def _safe_instrument_id(instrument_id: str) -> str:
    """Return a filesystem-safe version of an instrument_id."""
    return instrument_id.replace(":", "_").replace("/", "_")


def model_store_prefix(user_id: str, worldview_id: str) -> str:
    """Return the storage key prefix for a user/worldview's model artifacts."""
    return f"models/{user_id}/{worldview_id}"


def _resolve_default_backend() -> "StorageBackend":
    """Resolve the backend for a ``ModelStore`` with no explicit ``backend=``.

    1. ``RIVUS_MODEL_CACHE_ROOT`` (sandbox scratch cache): when set, the trusted
       parent has already materialized the required model artifact subtree into
       that local directory before launching the network-isolated child.
       The child — which has no ``S3_BUCKET`` in its scrubbed env —
       reads models from a filesystem-local backend rooted there. Checked BEFORE
       ``S3_BUCKET`` because it is the sandbox-child signal, mirroring how
       ``get_storage_backend`` prefers ``RIVUS_STORAGE_LOCAL_ROOT``. It must NOT
       fall through to ``get_storage_backend()``: that would resolve the child's
       ``RIVUS_STORAGE_LOCAL_ROOT`` artifacts subtree, which holds result
       artifacts, not model files.
    2. ``S3_BUCKET`` or ``RIVUS_S3_BUCKET`` (production / normal parent): the
       durable S3 model store, via ``get_storage_backend()``'s own precedence.
    3. Otherwise raise — an absent locator is a wiring bug, never a default.
    """

    cache_root = model_cache_local_root()
    if cache_root is not None:
        return require_storage_backend_factory().local_backend(Path(cache_root))

    if market_paths.s3_bucket_configured():
        return market_paths.get_storage_backend()

    raise RuntimeError(
        "ModelStore: no storage location resolvable. Set S3_BUCKET or "
        "RIVUS_S3_BUCKET env var for production, RIVUS_MODEL_CACHE_ROOT for a "
        "sandbox scratch model cache, or pass backend=... (tests/custom)."
    )


class ModelStore:
    """Reads and writes LightGBM models via StorageBackend. An explicit ``backend`` is used
    as-is; otherwise :func:`_resolve_default_backend` decides.
    """

    def __init__(
        self,
        *,
        user_id: str,
        worldview_id: str,
        backend: Optional["StorageBackend"] = None,
    ) -> None:
        if not user_id:
            raise ValueError("ModelStore requires a non-empty user_id")
        if not worldview_id:
            raise ValueError("ModelStore requires a non-empty worldview_id")
        self._user_id = user_id
        self._worldview_id = worldview_id
        if backend is not None:
            # Custom backend (production-grade, e.g. S3) — no prefix munging.
            self._backend = backend
        else:
            self._backend = _resolve_default_backend()
        self._prefix = model_store_prefix(user_id, worldview_id)
        self._version_map_cache: Optional[List[Tuple[datetime, str, dict]]] = None
        self._cache_timestamp: Optional[datetime] = None
        self._cache_ttl_seconds = 300  # 5 minutes
        self._logger = logging.getLogger(__name__)

    @property
    def user_id(self) -> str:
        return self._user_id

    @property
    def backend_locator(self) -> str:
        """Human-readable location (bucket/prefix or local root) of the resolved backend."""
        return repr(self._backend)

    def _model_key(
        self,
        model_version: str,
        instrument_id: Optional[str] = None,
        head_name: Optional[str] = None,
        seed_idx: Optional[int] = None,
        model_backend: ModelBackend = ModelBackend.LIGHTGBM,
    ) -> str:
        if ".." in model_version:
            raise ValueError(f"model_version must not contain '..': {model_version}")
        parts = [p for p in [self._prefix, model_version] if p]
        if instrument_id is not None:
            parts.append(_safe_instrument_id(instrument_id))
        if head_name is not None:
            parts.append(f"head_{head_name}")
        parts.append(self._model_filename(seed_idx, model_backend))
        return "/".join(parts)

    def _model_config_key(
        self,
        model_version: str,
        instrument_id: Optional[str] = None,
        head_name: Optional[str] = None,
        seed_idx: Optional[int] = None,
    ) -> str:
        """Key for the ``PredictionModel`` wrapper's ``config.json`` blob, separate from
        ``metadata.json``; the raw-``lgb.Booster`` path never touches it.
        """
        if ".." in model_version:
            raise ValueError(f"model_version must not contain '..': {model_version}")
        parts = [p for p in [self._prefix, model_version] if p]
        if instrument_id is not None:
            parts.append(_safe_instrument_id(instrument_id))
        if head_name is not None:
            parts.append(f"head_{head_name}")
        parts.append(self._model_config_filename(seed_idx))
        return "/".join(parts)

    def _metadata_key(
        self,
        model_version: str,
        instrument_id: Optional[str] = None,
        head_name: Optional[str] = None,
        seed_idx: Optional[int] = None,
    ) -> str:
        if ".." in model_version:
            raise ValueError(f"model_version must not contain '..': {model_version}")
        parts = [p for p in [self._prefix, model_version] if p]
        if instrument_id is not None:
            parts.append(_safe_instrument_id(instrument_id))
        if head_name is not None:
            parts.append(f"head_{head_name}")
        parts.append(self._metadata_filename(seed_idx))
        return "/".join(parts)

    def _hash_key(
        self,
        model_version: str,
        instrument_id: Optional[str] = None,
        head_name: Optional[str] = None,
        seed_idx: Optional[int] = None,
        model_backend: ModelBackend = ModelBackend.LIGHTGBM,
    ) -> str:
        """Sidecar key for the SHA-256 hash of the model file."""
        return (
            self._model_key(model_version, instrument_id, head_name, seed_idx, model_backend)
            + ".sha256"
        )

    @staticmethod
    def _model_filename(
        seed_idx: Optional[int] = None,
        model_backend: ModelBackend = ModelBackend.LIGHTGBM,
    ) -> str:
        ext = MODEL_FILE_EXTENSIONS[model_backend]
        if seed_idx is not None:
            return f"model_seed_{seed_idx}.{ext}"
        return f"model.{ext}"

    @staticmethod
    def _model_config_filename(seed_idx: Optional[int] = None) -> str:
        if seed_idx is not None:
            return f"model_config_seed_{seed_idx}.json"
        return "model_config.json"

    @staticmethod
    def _metadata_filename(seed_idx: Optional[int] = None) -> str:
        if seed_idx is not None:
            return f"metadata_seed_{seed_idx}.json"
        return "metadata.json"

    def exists(
        self,
        model_version: str,
        instrument_id: Optional[str] = None,
        head_name: Optional[str] = None,
        seed_idx: Optional[int] = None,
    ) -> bool:
        """Whether a model+metadata pair exists for this version/instrument/head/seed."""
        meta_key = self._metadata_key(model_version, instrument_id, head_name, seed_idx)
        if not self._backend.exists(meta_key):
            return False

        meta_raw = self._backend.read_bytes(meta_key)
        metadata = json.loads(meta_raw.decode("utf-8"))
        raw_backend = metadata.get("model_backend")
        model_backend = ModelBackend.resolve(raw_backend) if raw_backend else ModelBackend.LIGHTGBM

        m_key = self._model_key(model_version, instrument_id, head_name, seed_idx, model_backend)
        return self._backend.exists(m_key)

    def load_metadata(self, model_version: str) -> dict:
        """A version's global ``metadata.json``, without reading the model weights."""
        meta_key = self._metadata_key(model_version)
        if not self._backend.exists(meta_key):
            raise ModelNotFoundError(
                f"No model found for version '{model_version}'. Key: {meta_key}"
            )
        return json.loads(self._backend.read_bytes(meta_key).decode("utf-8"))

    def load(
        self,
        model_version: str,
        instrument_id: Optional[str] = None,
        head_name: Optional[str] = None,
        seed_idx: Optional[int] = None,
    ) -> Tuple[PredictionModel, dict]:
        """Load the model and metadata for a version.

        Raises:
            ModelNotFoundError: if the model version is not found.
        """
        meta_key = self._metadata_key(model_version, instrument_id, head_name, seed_idx)
        if not self._backend.exists(meta_key):
            desc = f"No model found for version '{model_version}'"
            if instrument_id:
                desc += f", instrument '{instrument_id}'"
            if head_name:
                desc += f", head '{head_name}'"
            if seed_idx is not None:
                desc += f", seed_idx={seed_idx}"
            desc += f". Key: {meta_key}"
            raise ModelNotFoundError(desc)

        meta_raw = self._backend.read_bytes(meta_key)
        metadata = json.loads(meta_raw.decode("utf-8"))

        # Pre-change artifacts have no "model_backend" key at all — every
        # artifact written before this migration was LightGBM-only, so this is
        # a documented historical fact about old artifacts, not an ambiguous
        # fallback. Artifacts written after this migration always carry the key.
        raw_backend = metadata.get("model_backend")
        model_backend = ModelBackend.resolve(raw_backend) if raw_backend else ModelBackend.LIGHTGBM

        m_key = self._model_key(model_version, instrument_id, head_name, seed_idx, model_backend)
        hash_key = self._hash_key(model_version, instrument_id, head_name, seed_idx, model_backend)

        if not self._backend.exists(m_key):
            raise ModelNotFoundError(
                f"No model weights found for version '{model_version}' "
                f"(backend={model_backend.value!r}). Key: {m_key}"
            )

        model_bytes = self._backend.read_bytes(m_key)

        if not self._backend.exists(hash_key):
            raise RuntimeError(
                f"Model integrity check failed: no .sha256 sidecar found for key '{m_key}'"
            )
        stored_hash = self._backend.read_bytes(hash_key).decode("utf-8").strip()
        actual_hash = hashlib.sha256(model_bytes).hexdigest()
        if stored_hash != actual_hash:
            raise RuntimeError("Model integrity check failed: hash mismatch")

        if model_backend is ModelBackend.LIGHTGBM:
            # Literal, unmodified reconstruction — proves byte-identical
            # predictions for old artifacts (AC #1), then wrapped so the
            # return type is uniformly a PredictionModel.
            import lightgbm as lgb

            model_str = model_bytes.decode("utf-8")
            booster = lgb.Booster(model_str=model_str)
            model: PredictionModel = LGBModel.from_booster(booster)
        else:
            config_key = self._model_config_key(model_version, instrument_id, head_name, seed_idx)
            config_raw = self._backend.read_bytes(config_key)
            model_cls = type(create_backend(model_backend))
            model = model_cls.from_artifacts(model_bytes, config_raw)

        return model, metadata

    def _write_weights_with_hash(self, m_key: str, hash_key: str, model_bytes: bytes) -> None:
        """Write weights + ``.sha256`` sidecar for a content-addressed model version.

        The sidecar is claimed create-if-absent first. If it already exists,
        its digest must equal ours (same bytes: the weights write is an
        idempotent overwrite with identical content); a different digest means
        a concurrent or earlier save produced different bytes for the same
        version and raises ``ValueError`` rather than pairing stale weights
        with new metadata.
        """
        backend = self._backend
        if not isinstance(backend, ConditionalWriteBackend):
            raise TypeError(f"ModelStore backend {type(backend).__name__} lacks conditional writes")
        digest = hashlib.sha256(model_bytes).hexdigest().encode("utf-8")
        try:
            backend.write_bytes_if_match(hash_key, digest, ABSENT_VERSION)
        except StorageWriteConflictError:
            existing = backend.read_bytes(hash_key)
            if existing != digest:
                raise ValueError(
                    f"model version already saved with different weights: {m_key} "
                    f"(stored sha256 {existing.decode('utf-8')}, new {digest.decode('utf-8')})"
                ) from None
        backend.write_bytes(m_key, model_bytes)

    def save(
        self,
        model_version: str,
        model: "PredictionModel | lgb.Booster",
        metadata: dict,
        slot: ModelSlot,
    ) -> None:
        """Persist a model and its metadata."""
        instrument_id, head_name, seed_idx = slot.instrument_id, slot.head_name, slot.seed_idx
        meta_key = self._metadata_key(model_version, instrument_id, head_name, seed_idx)

        if isinstance(model, PredictionModel):
            model_backend = ModelBackend.resolve(model.model_type)
            m_key = self._model_key(
                model_version, instrument_id, head_name, seed_idx, model_backend
            )
            hash_key = self._hash_key(
                model_version, instrument_id, head_name, seed_idx, model_backend
            )
            config_key = self._model_config_key(model_version, instrument_id, head_name, seed_idx)

            artifacts = model.to_artifacts()
            model_bytes = artifacts.weights
            wrapper_config_bytes = artifacts.config

            self._write_weights_with_hash(m_key, hash_key, model_bytes)
            self._backend.write_bytes(config_key, wrapper_config_bytes)
        else:
            # Legacy path — literal, unmodified: raw lgb.Booster in, model.lgb out.
            m_key = self._model_key(model_version, instrument_id, head_name, seed_idx)
            hash_key = self._hash_key(model_version, instrument_id, head_name, seed_idx)

            model_bytes = model.model_to_string().encode("utf-8")
            self._write_weights_with_hash(m_key, hash_key, model_bytes)

        self._backend.write_bytes(meta_key, json.dumps(metadata, indent=2).encode("utf-8"))

    def _build_version_map(
        self, prefetched_keys: Optional[List[str]] = None
    ) -> List[Tuple[datetime, str, dict]]:
        """Scan all model versions in the store and build a sorted list of
        (training_window_end_dt, version_hash, metadata).
        """
        entries = self._scan_prefix(self._prefix, prefetched_keys)
        entries.sort(key=lambda x: (x[0], x[1]))
        return entries

    def _scan_prefix(
        self, prefix: str, prefetched_keys: Optional[List[str]] = None
    ) -> List[Tuple[datetime, str, dict]]:
        """Scan a single prefix and return (training_window_end_dt, version_hash, metadata)."""
        results: List[Tuple[datetime, str, dict]] = []
        search_prefix = prefix + "/" if prefix else ""
        if prefetched_keys is not None:
            all_keys = prefetched_keys
        else:
            all_keys = self._backend.list_keys(search_prefix)
        if not all_keys:
            return results

        seen_versions: set[str] = set()
        for key in all_keys:
            # Strip prefix to get relative path
            if prefix:
                rel = key[len(prefix) + 1 :]
            else:
                rel = key
            parts = rel.split("/")
            # We want: {version}/metadata.json (exactly 2 parts)
            if len(parts) == 2 and parts[1] == "metadata.json":
                version_hash = parts[0]
                if version_hash in seen_versions:
                    continue
                seen_versions.add(version_hash)
                try:
                    raw = self._backend.read_bytes(key)
                    metadata = json.loads(raw.decode("utf-8"))
                except (json.JSONDecodeError, OSError):
                    self._logger.warning("Skipping model version '%s': bad metadata", version_hash)
                    continue

                training_end_str = metadata.get("training_window_end")
                if not training_end_str:
                    continue

                try:
                    training_end_dt = training_end_instant(training_end_str)
                except ValueError:
                    self._logger.warning(
                        "Skipping model version '%s': invalid training_window_end '%s'",
                        version_hash,
                        training_end_str,
                    )
                    continue

                results.append((training_end_dt, version_hash, metadata))

        return results

    def load_for_timestamp(
        self,
        timestamp: datetime,
        *,
        label_type: str,
        training_job_id: str,
    ) -> Optional[Tuple[str, PredictionModel, dict]]:
        """Load the fold :meth:`version_for_timestamp` selects; ``None`` when none qualifies."""
        selected = self.version_for_timestamp(
            timestamp, label_type=label_type, training_job_id=training_job_id
        )
        if selected is None:
            return None
        booster, metadata = self.load(selected)
        return (selected, booster, metadata)

    def version_for_timestamp(
        self, timestamp: datetime, *, label_type: str, training_job_id: str
    ) -> Optional[str]:
        """The fold whose training ended latest but STRICTLY BEFORE ``timestamp``.

        Candidates are :meth:`walk_forward_folds`. A date-only
        ``training_window_end`` covers that whole UTC day, so its fold is
        selectable only from the next day on; a full-precision one from the next
        instant on. ``None`` when no fold qualifies.
        """
        if timestamp.tzinfo is not None:
            timestamp = timestamp.astimezone(timezone.utc)
        ts_naive = timestamp.replace(tzinfo=None)
        best: Optional[str] = None
        for training_end_dt, version_hash, _ in self.walk_forward_folds(
            label_type=label_type, training_job_id=training_job_id
        ):
            if training_end_dt >= ts_naive:
                break
            best = version_hash
        return best

    def walk_forward_folds(
        self, *, label_type: str, training_job_id: str
    ) -> List[Tuple[datetime, str, dict]]:
        """The folds of ONE training job and label type, oldest end first.

        Restricting to one ``training_job_id`` keeps a walk-forward run from
        interleaving folds of different trainings (different features,
        universes, hyperparameters). A model recording no ``training_job_id``
        (a local/CLI training) is never a candidate. A candidate recording no
        ``label_type`` is refused rather than assumed. Folds with identical ends
        are ordered by ``trained_at`` then version hash, so a candidate
        recording no ``trained_at`` is refused too.
        """
        now = datetime.now(timezone.utc)
        if (
            self._version_map_cache is None
            or self._cache_timestamp is None
            or (now - self._cache_timestamp).total_seconds() > self._cache_ttl_seconds
        ):
            self._version_map_cache = self._build_version_map()
            self._cache_timestamp = now
        folds: List[Tuple[datetime, str, dict]] = []
        for entry in self._version_map_cache:
            metadata = entry[2]
            if metadata.get(MODEL_METADATA_FIELD_TRAINING_JOB_ID) != training_job_id:
                continue
            if MODEL_METADATA_FIELD_LABEL_TYPE not in metadata:
                raise ValueError(
                    f"model {entry[1]!r} of training job {training_job_id!r} records no "
                    f"{MODEL_METADATA_FIELD_LABEL_TYPE!r}; it cannot be matched to a "
                    "walk-forward label type"
                )
            if metadata[MODEL_METADATA_FIELD_LABEL_TYPE] != label_type:
                continue
            if not metadata.get(MODEL_METADATA_FIELD_TRAINED_AT):
                raise ValueError(
                    f"model {entry[1]!r} of training job {training_job_id!r} records no "
                    f"{MODEL_METADATA_FIELD_TRAINED_AT!r}; walk-forward cannot order it "
                    "against a fold with the same training_window_end"
                )
            folds.append(entry)
        folds.sort(key=lambda f: (f[0], str(f[2][MODEL_METADATA_FIELD_TRAINED_AT]), f[1]))
        return folds

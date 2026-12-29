"""Versioned, JSON-safe contracts for exact stateful backtest continuation.

Only the bounded strategy child reads or writes the checkpoint payload. The trusted
parent checks the manifest's identity pins and hashes the bytes opaquely; it never
decodes engine or strategy state.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any, Mapping, Optional

from rivus.core.backtesting.run.errors import BacktestCheckpointInvalidError

CHECKPOINT_SCHEMA_VERSION = 3
MAX_BACKTEST_CHECKPOINT_BYTES = 64 * 1024 * 1024
MAX_BACKTEST_CHECKPOINT_MANIFEST_BYTES = 64 * 1024
_HEX_DIGITS = frozenset("0123456789abcdef")


def _canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _require_exact_fields(value: Mapping[str, Any], expected: frozenset[str], context: str) -> None:
    unknown = sorted(set(value) - expected)
    if unknown:
        raise ValueError(f"unknown {context} fields: {unknown}")
    missing = sorted(expected - set(value))
    if missing:
        raise ValueError(f"missing {context} fields: {missing}")


def _require_sha256(value: Optional[str], field_name: str, *, allow_none: bool = False) -> None:
    if value is None and allow_none:
        return
    if not isinstance(value, str) or len(value) != 64 or any(c not in _HEX_DIGITS for c in value):
        raise ValueError(f"{field_name} must be a lowercase SHA-256 hex digest")


def _require_json_safe(value: object, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError(f"{path} must be JSON-safe; non-finite floats are forbidden")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _require_json_safe(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} must be JSON-safe; object keys must be strings")
            _require_json_safe(item, f"{path}.{key}")
        return
    raise TypeError(f"{path} must be JSON-safe; got {type(value).__name__}")


def _parse_json_object(payload: bytes, context: str) -> dict[str, Any]:
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid {context} JSON") from exc
    if not isinstance(value, dict):
        raise BacktestCheckpointInvalidError(f"{context} must be a JSON object")
    return value


@dataclass(frozen=True)
class BacktestCheckpointIdentity:
    """All immutable pins needed to bind one checkpoint to one child edge."""

    owner_user_id: str
    parent_batch_id: str
    child_index: int
    window_start: datetime
    window_end: datetime
    strategy_source_ref: str
    strategy_code_hash: str
    strategy_closure_hash: str
    engine_build_hash: str
    normalized_config_hash: str
    prior_checkpoint_hash: Optional[str]

    def __post_init__(self) -> None:
        if not self.owner_user_id:
            raise ValueError("owner_user_id is required")
        if not self.parent_batch_id:
            raise ValueError("parent_batch_id is required")
        if (
            isinstance(self.child_index, bool)
            or not isinstance(self.child_index, int)
            or self.child_index < 0
        ):
            raise ValueError("child_index must be a non-negative integer")
        if self.window_start.tzinfo is None or self.window_end.tzinfo is None:
            raise ValueError("checkpoint boundaries must be timezone-aware")
        if self.window_start >= self.window_end:
            raise ValueError("checkpoint window_start must precede window_end")
        if not self.strategy_source_ref:
            raise ValueError("strategy_source_ref is required")
        _require_sha256(self.strategy_code_hash, "strategy_code_hash")
        _require_sha256(self.strategy_closure_hash, "strategy_closure_hash")
        _require_sha256(self.engine_build_hash, "engine_build_hash")
        _require_sha256(self.normalized_config_hash, "normalized_config_hash")
        _require_sha256(
            self.prior_checkpoint_hash,
            "prior_checkpoint_hash",
            allow_none=self.child_index == 0,
        )
        if self.child_index == 0 and self.prior_checkpoint_hash is not None:
            raise ValueError("child zero must not declare prior_checkpoint_hash")

    def to_dict(self) -> dict[str, object]:
        return {
            "owner_user_id": self.owner_user_id,
            "parent_batch_id": self.parent_batch_id,
            "child_index": self.child_index,
            "window_start": self.window_start.isoformat(),
            "window_end": self.window_end.isoformat(),
            "strategy_source_ref": self.strategy_source_ref,
            "strategy_code_hash": self.strategy_code_hash,
            "strategy_closure_hash": self.strategy_closure_hash,
            "engine_build_hash": self.engine_build_hash,
            "normalized_config_hash": self.normalized_config_hash,
            "prior_checkpoint_hash": self.prior_checkpoint_hash,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "BacktestCheckpointIdentity":
        expected = frozenset(
            {
                "owner_user_id",
                "parent_batch_id",
                "child_index",
                "window_start",
                "window_end",
                "strategy_source_ref",
                "strategy_code_hash",
                "strategy_closure_hash",
                "engine_build_hash",
                "normalized_config_hash",
                "prior_checkpoint_hash",
            }
        )
        _require_exact_fields(value, expected, "checkpoint identity")
        try:
            window_start = datetime.fromisoformat(str(value["window_start"]))
            window_end = datetime.fromisoformat(str(value["window_end"]))
        except ValueError as exc:
            raise ValueError("checkpoint boundaries must be ISO datetimes") from exc
        child_index = value["child_index"]
        if isinstance(child_index, bool) or not isinstance(child_index, int):
            raise BacktestCheckpointInvalidError("child_index must be a non-negative integer")
        prior = value["prior_checkpoint_hash"]
        if prior is not None and not isinstance(prior, str):
            raise ValueError("prior_checkpoint_hash must be a SHA-256 string or null")
        return cls(
            owner_user_id=str(value["owner_user_id"]),
            parent_batch_id=str(value["parent_batch_id"]),
            child_index=child_index,
            window_start=window_start,
            window_end=window_end,
            strategy_source_ref=str(value["strategy_source_ref"]),
            strategy_code_hash=str(value["strategy_code_hash"]),
            strategy_closure_hash=str(value["strategy_closure_hash"]),
            engine_build_hash=str(value["engine_build_hash"]),
            normalized_config_hash=str(value["normalized_config_hash"]),
            prior_checkpoint_hash=prior,
        )


@dataclass(frozen=True)
class BacktestCheckpoint:
    """Child-only continuation payload with explicitly JSON-safe state."""

    identity: BacktestCheckpointIdentity
    engine_state: Mapping[str, Any]
    strategy_state: Mapping[str, Any]
    schema_version: int = field(default=CHECKPOINT_SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.engine_state, Mapping):
            raise TypeError("engine_state must be a JSON object")
        if not isinstance(self.strategy_state, Mapping):
            raise TypeError("strategy_state must be a JSON object")

    def to_json_bytes(self) -> bytes:
        _require_json_safe(dict(self.engine_state), "engine_state")
        _require_json_safe(dict(self.strategy_state), "strategy_state")
        payload = _canonical_json_bytes(
            {
                "schema_version": self.schema_version,
                "identity": self.identity.to_dict(),
                "engine_state": dict(self.engine_state),
                "strategy_state": dict(self.strategy_state),
            }
        )
        require_checkpoint_size(payload)
        return payload

    @classmethod
    def from_json_bytes(cls, payload: bytes) -> "BacktestCheckpoint":
        require_checkpoint_size(payload)
        value = _parse_json_object(payload, "checkpoint")
        expected = frozenset({"schema_version", "identity", "engine_state", "strategy_state"})
        _require_exact_fields(value, expected, "checkpoint")
        if value["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported checkpoint schema_version {value['schema_version']!r}; "
                f"expected {CHECKPOINT_SCHEMA_VERSION}"
            )
        identity = value["identity"]
        engine_state = value["engine_state"]
        strategy_state = value["strategy_state"]
        if not isinstance(identity, dict):
            raise BacktestCheckpointInvalidError("checkpoint identity must be a JSON object")
        if not isinstance(engine_state, dict) or not isinstance(strategy_state, dict):
            raise BacktestCheckpointInvalidError(
                "checkpoint engine_state and strategy_state must be JSON objects"
            )
        _require_json_safe(engine_state, "engine_state")
        _require_json_safe(strategy_state, "strategy_state")
        return cls(
            identity=BacktestCheckpointIdentity.from_dict(identity),
            engine_state=engine_state,
            strategy_state=strategy_state,
        )


def require_checkpoint_size(payload: bytes) -> None:
    """Reject checkpoint bytes above the named production memory/I/O ceiling."""

    if not isinstance(payload, bytes):
        raise TypeError("checkpoint payload must be bytes")
    if len(payload) > MAX_BACKTEST_CHECKPOINT_BYTES:
        raise ValueError(
            "backtest checkpoint exceeds "
            f"MAX_BACKTEST_CHECKPOINT_BYTES={MAX_BACKTEST_CHECKPOINT_BYTES}"
        )


@dataclass(frozen=True)
class BacktestCheckpointManifest:
    """Trusted-parent-readable identity and digest for an opaque checkpoint."""

    identity: BacktestCheckpointIdentity
    checkpoint_sha256: str
    # Marked equity of the book at this window's end: the parent's
    # equity curve is assembled from these, since an intermediate child returns no result.
    window_end_equity: Decimal
    schema_version: int = field(default=CHECKPOINT_SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        _require_sha256(self.checkpoint_sha256, "checkpoint_sha256")
        if (
            not isinstance(self.window_end_equity, Decimal)
            or not self.window_end_equity.is_finite()
        ):
            raise ValueError("window_end_equity must be a finite Decimal")

    def to_json_bytes(self) -> bytes:
        payload = _canonical_json_bytes(
            {
                "schema_version": self.schema_version,
                "identity": self.identity.to_dict(),
                "checkpoint_sha256": self.checkpoint_sha256,
                "window_end_equity": str(self.window_end_equity),
            }
        )
        require_checkpoint_manifest_size(payload)
        return payload

    @classmethod
    def from_json_bytes(cls, payload: bytes) -> "BacktestCheckpointManifest":
        require_checkpoint_manifest_size(payload)
        value = _parse_json_object(payload, "checkpoint manifest")
        expected = frozenset(
            {"schema_version", "identity", "checkpoint_sha256", "window_end_equity"}
        )
        _require_exact_fields(value, expected, "checkpoint manifest")
        if value["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported checkpoint schema_version {value['schema_version']!r}; "
                f"expected {CHECKPOINT_SCHEMA_VERSION}"
            )
        identity = value["identity"]
        if not isinstance(identity, dict):
            raise BacktestCheckpointInvalidError(
                "checkpoint manifest identity must be a JSON object"
            )
        return cls(
            identity=BacktestCheckpointIdentity.from_dict(identity),
            checkpoint_sha256=str(value["checkpoint_sha256"]),
            window_end_equity=Decimal(str(value["window_end_equity"])),
        )


def checkpoint_manifest(
    identity: BacktestCheckpointIdentity, checkpoint_bytes: bytes, window_end_equity: Decimal
) -> BacktestCheckpointManifest:
    return BacktestCheckpointManifest(
        identity=identity,
        checkpoint_sha256=hashlib.sha256(checkpoint_bytes).hexdigest(),
        window_end_equity=window_end_equity,
    )


def require_checkpoint_manifest_size(payload: bytes) -> None:
    if not isinstance(payload, bytes):
        raise TypeError("checkpoint manifest payload must be bytes")
    if len(payload) > MAX_BACKTEST_CHECKPOINT_MANIFEST_BYTES:
        raise ValueError(
            "backtest checkpoint manifest exceeds "
            "MAX_BACKTEST_CHECKPOINT_MANIFEST_BYTES="
            f"{MAX_BACKTEST_CHECKPOINT_MANIFEST_BYTES}"
        )


def normalized_config_sha256(config: Mapping[str, object]) -> str:
    """Return the canonical identity hash for an already-normalized config."""

    _require_json_safe(dict(config), "normalized_config")
    return hashlib.sha256(_canonical_json_bytes(dict(config))).hexdigest()


def verify_checkpoint_artifact(
    *,
    checkpoint_bytes: bytes,
    manifest_bytes: bytes,
    expected_identity: BacktestCheckpointIdentity,
) -> BacktestCheckpointManifest:
    """Verify fixed metadata and bytes without decoding checkpoint state."""

    require_checkpoint_size(checkpoint_bytes)
    require_checkpoint_manifest_size(manifest_bytes)
    manifest = BacktestCheckpointManifest.from_json_bytes(manifest_bytes)
    if manifest.identity != expected_identity:
        raise ValueError("checkpoint identity mismatch")
    actual_hash = hashlib.sha256(checkpoint_bytes).hexdigest()
    if actual_hash != manifest.checkpoint_sha256:
        raise ValueError("checkpoint SHA-256 mismatch")
    return manifest

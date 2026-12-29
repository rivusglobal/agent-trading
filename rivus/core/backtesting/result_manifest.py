"""Per-result ``manifest.json`` sidecar — batch/window provenance in S3 itself.

Owns both directions of serialization, so reader and writer cannot drift.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Final, Optional

from rivus.core.contracts.backtest_result_metadata import BacktestResultMetadata

# Sidecar written into the SAME result prefix as trades.json / round_trips.json /
# timeline/, through the same storage backend — so the sandbox parent's
# key-for-key artifact sweep (``persist_strategy_manifest``) uploads it with no
# extra plumbing.
RESULT_MANIFEST_FILENAME = "manifest.json"

_MANIFEST_VERSION: Final[int] = 1


class BacktestResultManifestError(Exception):
    """Raised when a result manifest is present but cannot be parsed.

    A MISSING manifest is a legitimate state (a result written before this
    sidecar existed). A PRESENT-but-corrupt one is a real bug and fails loud
    rather than yielding partial provenance.
    """


@dataclass(frozen=True)
class ManifestRunIdentity:
    """Who and what a result belongs to, as the run itself knows it (see ``from_run``)."""

    result_key: str
    strategy_id: str
    config_worldview_id: Optional[str]
    owner_user_id: str
    job_id: Optional[str]


@dataclass(frozen=True)
class BacktestResultManifest:
    """Immutable batch/window provenance for one persisted backtest result.

    ``window_start``/``window_end`` are ISO-8601 bounds of THIS result; batch fields are None for a
    standalone run.
    """

    schema_version: int
    result_key: str
    job_id: Optional[str]
    strategy_id: str
    worldview_id: Optional[str]
    user_id: str
    window_start: str
    window_end: str
    batch_id: Optional[str]
    window_index: Optional[int]
    batch_semantics: Optional[str]
    batch_parent_start: Optional[str]
    batch_parent_end: Optional[str]

    @classmethod
    def from_run(
        cls,
        metadata: Optional[BacktestResultMetadata],
        identity: ManifestRunIdentity,
        *,
        window_start: datetime,
        window_end: datetime,
    ) -> "BacktestResultManifest":
        """Build the manifest for one result: the single place precedence lives.

        Window, ``strategy_id``, ``job_id`` and ``owner_user_id`` come from the run; batch
        fields and ``worldview_id`` (lost across ``to_dict()``) from the worker
        ``metadata``.
        """
        result_key = identity.result_key
        strategy_id = identity.strategy_id
        owner_user_id = identity.owner_user_id
        job_id = identity.job_id
        if metadata is None:
            # Local-CLI / non-worker run: no batch, and worldview identity is
            # only available from the config.
            return cls(
                schema_version=_MANIFEST_VERSION,
                result_key=result_key,
                job_id=job_id,
                strategy_id=strategy_id,
                worldview_id=identity.config_worldview_id,
                user_id=owner_user_id,
                window_start=window_start.isoformat(),
                window_end=window_end.isoformat(),
                batch_id=None,
                window_index=None,
                batch_semantics=None,
                batch_parent_start=None,
                batch_parent_end=None,
            )
        return cls(
            schema_version=_MANIFEST_VERSION,
            result_key=result_key,
            job_id=job_id,
            strategy_id=strategy_id,
            worldview_id=metadata.worldview_id,
            user_id=owner_user_id,
            window_start=window_start.isoformat(),
            window_end=window_end.isoformat(),
            batch_id=metadata.parent_batch_id,
            window_index=metadata.batch_child_index,
            batch_semantics=metadata.batch_semantics,
            batch_parent_start=metadata.backtest_batch_parent_start,
            batch_parent_end=metadata.backtest_batch_parent_end,
        )


def serialize(manifest: BacktestResultManifest) -> bytes:
    """Serialize the manifest to deterministic JSON bytes (boundary adapter)."""
    return json.dumps(asdict(manifest), indent=2, sort_keys=True).encode("utf-8")


def parse(raw: bytes) -> BacktestResultManifest:
    """Parse manifest bytes into the typed shape; raise on any corruption."""
    try:
        payload = json.loads(raw.decode("utf-8"))
        return BacktestResultManifest(
            schema_version=int(payload["schema_version"]),
            result_key=payload["result_key"],
            job_id=payload["job_id"],
            strategy_id=payload["strategy_id"],
            worldview_id=payload["worldview_id"],
            user_id=payload["user_id"],
            window_start=payload["window_start"],
            window_end=payload["window_end"],
            batch_id=payload["batch_id"],
            window_index=payload["window_index"],
            batch_semantics=payload["batch_semantics"],
            batch_parent_start=payload["batch_parent_start"],
            batch_parent_end=payload["batch_parent_end"],
        )
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise BacktestResultManifestError(f"corrupt backtest result manifest: {exc}") from exc

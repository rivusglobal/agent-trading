"""Fingerprint of the data the trusted parent staged for one job."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Mapping

from rivus.core.infra.storage.block_field import require_mapping, stored_list, stored_text
from rivus.core.market_data.closure.types import (
    DataManifestStatus,
    SourceManifest,
    StagedDataReason,
    StagedDataSource,
)


def _overall_sha256(sources: tuple[SourceManifest, ...]) -> str:
    """Hash of the per-source summaries (never a per-file list)."""
    lines = "".join(
        f"{s.source.value}\t{s.status.value}\t{s.reason.value if s.reason else ''}"
        f"\t{s.sha256 or ''}\t{s.file_count}\t{s.total_bytes}\n"
        for s in sources
    )
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StagedDataManifest:
    """Per-source fingerprints plus one overall hash.

    The overall ``status`` is derived: PARTIAL if any source is PARTIAL, else
    AVAILABLE if any source was hashed, else NOT_STAGED. A source that is merely
    NOT_STAGED (e.g. no funding was needed) does not make the job PARTIAL.

    ``AVAILABLE`` means the bytes the parent staged for the hashed sources were
    fingerprinted: bars with their sidecars/markers, funding, alpha signals, ML models
    and venue resolutions. It does NOT mean every input is verified: baskets are read from
    shared storage while simulating and are reported PARTIAL, and external fields are staged
    in the run-private field_cache (a followed wallet's flow is ingested there by the run) but
    not hashed, so they are reported PARTIAL ``STAGED_BUT_NOT_FINGERPRINTED``. Two runs over
    different field data with equal file count and bytes therefore share an overall hash; the
    PARTIAL status is what says the field data was not verified.

    This is a PRE-RUN snapshot of parent-staged files, taken before the child starts.
    The child is network-isolated and runs with ``RIVUS_BAR_NO_BACKFILL=1``, so it cannot
    ADD data, but it could replace or delete staged files in its writable scratch after
    the hash; the manifest records what was staged, not what the child finally read.

    Caveat: the hash covers staged FILE BYTES. A different Parquet/Feather writer
    version can serialise identical rows to different bytes, so two runs over the
    same data may compare as different (false "differs"); different bytes can never
    compare as equal (no false "equal"). Paths are relative to the source root and
    embed instrument, frequency and window; mtime is ignored.
    """

    sources: tuple[SourceManifest, ...]  # sorted by source value
    sha256: str

    @classmethod
    def of(cls, sources: tuple[SourceManifest, ...]) -> StagedDataManifest:
        ordered = tuple(sorted(sources, key=lambda s: s.source.value))
        return cls(sources=ordered, sha256=_overall_sha256(ordered))

    @classmethod
    def pre_fingerprint_path(cls, reason: StagedDataReason) -> StagedDataManifest:
        """Explicit NOT_STAGED manifest for a caller that cannot produce a fingerprint.

        ``reason`` is required: the caller names why it has no staging step.
        """
        return cls.of(
            (
                SourceManifest(
                    source=StagedDataSource.BARS,
                    status=DataManifestStatus.NOT_STAGED,
                    file_count=0,
                    total_bytes=0,
                    sha256=None,
                    reason=reason,
                ),
            )
        )

    @property
    def status(self) -> DataManifestStatus:
        if any(s.status is DataManifestStatus.PARTIAL for s in self.sources):
            return DataManifestStatus.PARTIAL
        if any(s.status is DataManifestStatus.AVAILABLE for s in self.sources):
            return DataManifestStatus.AVAILABLE
        return DataManifestStatus.NOT_STAGED

    def to_dict(self) -> dict[str, object]:
        return {"sha256": self.sha256, "sources": [s.to_dict() for s in self.sources]}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> StagedDataManifest:  # summary-row boundary
        return cls(
            sources=tuple(
                SourceManifest.from_dict(require_mapping(source, "source_manifest"))
                for source in stored_list(data["sources"])
            ),
            sha256=stored_text(data["sha256"]),
        )

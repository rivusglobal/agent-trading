"""The owned identity a signal artifact is persisted under."""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.infra.storage.alpha_identity import OwnerSegment


@dataclass(frozen=True)
class SignalArtifactIdentity:
    """The trusted job identity: owner, worldview id and alpha id."""

    owner: OwnerSegment
    worldview_id: str
    alpha_id: str

"""DeclaredAlphaSource: one pool alpha an inline blend will run, declared at construction."""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.infra.storage.alpha_identity import OwnerSegment


@dataclass(frozen=True)
class DeclaredAlphaSource:
    """The identity the trusted parent resolves to a frozen, hash-pinned source file."""

    owner: OwnerSegment
    worldview_id: str
    alpha_id: str

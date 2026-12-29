"""``SignalStoreRecomputeRequest`` -- which stored alpha signal to recompute, at what horizon."""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.infra.storage.alpha_identity import OwnerSegment


@dataclass(frozen=True)
class SignalStoreRecomputeRequest:
    """The alpha identity, signal marker, gate horizon and bar frequency of one recompute."""

    owner: OwnerSegment
    worldview_id: str
    alpha_id: str
    signal_store_path: str
    gate_horizon: str
    bar_frequency: str

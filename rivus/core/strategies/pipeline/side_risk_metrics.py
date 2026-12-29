"""Per-name risk metrics a side-budget split can balance on."""

from __future__ import annotations

from typing import Mapping, NamedTuple


class SideRiskMetrics(NamedTuple):
    """``vols`` balance a ``vol`` book, ``betas`` a ``beta``/``vol_beta`` book."""

    vols: Mapping[str, float]
    betas: Mapping[str, float]

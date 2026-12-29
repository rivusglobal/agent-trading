"""The one classification of a wallet's fills by what the spec resolver knows of their market."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass

from rivus.core.prediction_markets.data.wallet_trade import WalletTrade


@dataclass(frozen=True)
class WalletFlowFillClassification:
    """Fill counts per condition, split by how the resolver answered for the market.

    ``n_mapped`` fills are in a market with a contract spec. ``ineligible`` fills
    are in a market Gamma returned without an ``endDate`` (no engine instrument can
    exist for it; never stored). ``unmapped`` fills are in a market the resolver
    neither mapped nor reported undated -- Gamma did not return it or it did not
    parse -- the only class that makes a flow possibly understated.
    """

    n_mapped: int
    ineligible: tuple[tuple[str, int], ...]
    unmapped: tuple[tuple[str, int], ...]

    @property
    def n_ineligible(self) -> int:
        return sum(n for _, n in self.ineligible)

    @property
    def n_unmapped(self) -> int:
        return sum(n for _, n in self.unmapped)


def classify_wallet_fills(
    fills: list[WalletTrade],
    mapped_conditions: Collection[str],
    undated_conditions: Collection[str],
) -> WalletFlowFillClassification:
    """Classify ``fills`` by lowercased condition id; both collections hold lowercased ids."""
    mapped = 0
    ineligible: Counter[str] = Counter()
    unmapped: Counter[str] = Counter()
    for fill in fills:
        condition = fill.condition_id.lower()
        if condition in mapped_conditions:
            mapped += 1
        elif condition in undated_conditions:
            ineligible[condition] += 1
        else:
            unmapped[condition] += 1
    return WalletFlowFillClassification(
        n_mapped=mapped,
        ineligible=tuple(sorted(ineligible.items())),
        unmapped=tuple(sorted(unmapped.items())),
    )

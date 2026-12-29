"""Per-instrument-prefix conventions a venue declares and the framework queries via
``rivus.core.prediction_markets.instrument_convention``, so the framework never
spells a venue prefix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NewType

from rivus.core.prediction_markets.types import MarketOrderTtlRule, TradabilitySource

# The key order lifetime and the untradable-order sweep are resolved by; the value is the stored
# spelling and is declared by the venue, never by the framework.
VenueFamily = NewType("VenueFamily", str)

OTHER_VENUE_FAMILY = VenueFamily("other")


@dataclass(frozen=True)
class InstrumentConvention:
    """What one instrument-id head means for bars, order lifetime and routing.

    ``sparse_tape``: bars exist only where a trade printed. ``precise_window``: bars are cached
    by exact arbitrary window. ``densifies``: an empty bucket may be forward-filled.
    ``trade_bar``: the trade-aggregated/baseline prewarm path owns the instrument.
    ``per_game_bars``: per-game bars on the generic cold-store-copy path. ``game_state``: a game
    market carrying scoreboard state. ``refused_everywhere`` / ``refused_live``: message template
    (``{instrument_ids}``) of the refusal raised on every path / on paper and live only; ``None``
    when the head is supported. ``event_slug_prefix``: slug marker of an event-keyed instrument
    (``<head>:<marker><key>``), ``None`` when the head has none.
    """

    head: str
    family: VenueFamily
    market_ttl_rule: MarketOrderTtlRule
    tradability_source: TradabilitySource
    sparse_tape: bool
    precise_window: bool
    densifies: bool
    trade_bar: bool
    per_game_bars: bool
    game_state: bool
    refused_everywhere: str | None
    refused_live: str | None
    event_slug_prefix: str | None

    @property
    def is_plain(self) -> bool:
        """True when the head carries no prediction-bar fact (only a family and a lifetime)."""
        return not (
            self.sparse_tape
            or self.precise_window
            or self.densifies
            or self.trade_bar
            or self.per_game_bars
            or self.game_state
            or self.refused_everywhere
            or self.refused_live
            or self.event_slug_prefix
        )

    @classmethod
    def plain(cls, head: str, family: VenueFamily) -> InstrumentConvention:
        """A head with no prediction-bar convention: GTC market orders, no tradability source."""
        return cls(
            head=head,
            family=family,
            market_ttl_rule=MarketOrderTtlRule.GTC,
            tradability_source=TradabilitySource.NONE,
            sparse_tape=False,
            precise_window=False,
            densifies=False,
            trade_bar=False,
            per_game_bars=False,
            game_state=False,
            refused_everywhere=None,
            refused_live=None,
            event_slug_prefix=None,
        )


@dataclass(frozen=True)
class InstrumentHeadFamily:
    """Heads ``head`` or ``head_<x>`` form one instrument family, less ``excluded_heads``.

    A member head with no convention of its own takes ``other_members`` (its ``head`` field is
    a label only). ``head`` also fences the generic-exchange check: any id whose head starts with
    it belongs to the family's stack, never to the generic exchange client.
    """

    head: str
    excluded_heads: frozenset[str]
    other_members: InstrumentConvention

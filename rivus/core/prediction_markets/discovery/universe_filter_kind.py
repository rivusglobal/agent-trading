"""Which resolver a ``prediction_universes`` filter dict belongs to, read from its shape alone."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum

from rivus.core.prediction_markets.contracts.types import PredictionContractSubtype
from rivus.core.prediction_markets.discovery.constant import (
    AI_EVENTS_ASSET_CLASS,
    DESCRIBED_EVENTS_ASSET_CLASS,
    NBA_ASSET_CLASS,
    VENUE_CRYPTO_ASSET_CLASS,
)
from rivus.core.prediction_markets.discovery.prediction_universe_filter import (
    PredictionUniverseFilter,
)
from rivus.core.prediction_markets.game_market.constant import GAME_MARKET_ASSET_CLASS


class PredictionUniverseKind(StrEnum):
    """The resolver a ``prediction_universes`` filter belongs to; the value is its canonical
    ``asset_class``."""

    VENUE_CRYPTO = VENUE_CRYPTO_ASSET_CLASS
    NBA = NBA_ASSET_CLASS
    GAME_MARKET = GAME_MARKET_ASSET_CLASS
    DESCRIBED_EVENTS = DESCRIBED_EVENTS_ASSET_CLASS

    @property
    def discovered_by_feed(self) -> bool:
        """A paper/live run finds this universe's games from a feed each cycle; every other kind
        is expanded by the runner up front."""
        return self in _FEED_DISCOVERED_KINDS


_FEED_DISCOVERED_KINDS = frozenset({PredictionUniverseKind.NBA, PredictionUniverseKind.GAME_MARKET})

# A filter without an asset_class is the original crypto filter shape; ``ai_events`` is the legacy
# spelling of ``described_events``.
_KIND_BY_ASSET_CLASS: Mapping[str, PredictionUniverseKind] = {
    "": PredictionUniverseKind.VENUE_CRYPTO,
    AI_EVENTS_ASSET_CLASS: PredictionUniverseKind.DESCRIBED_EVENTS,
    **{kind.value: kind for kind in PredictionUniverseKind},
}


def declared_kind(filt: object) -> PredictionUniverseKind | None:
    """The kind a raw stored filter declares; ``None`` for a non-object or an unrecognised
    ``asset_class``.
    """
    if not isinstance(filt, Mapping):
        return None
    return _KIND_BY_ASSET_CLASS.get(str(filt.get("asset_class") or "").strip().lower())


def is_fixed_cadence_rolling_direction_filter(filt_dict: Mapping[str, object]) -> bool:
    """True when the filter is a single-duration rolling up/down strip.

    Gamma can legitimately return nothing for a coin, cadence and window.
    """
    filt = PredictionUniverseFilter.from_dict(filt_dict)
    return (
        filt.contract_subtype == PredictionContractSubtype.DIRECTION
        and filt.min_duration_minutes is not None
        and filt.max_duration_minutes is not None
        and filt.min_duration_minutes == filt.max_duration_minutes
    )


def asset_class_for_filter(filt_dict: Mapping[str, object]) -> PredictionUniverseKind:
    """Return the resolver kind of a ``prediction_universes`` filter dict.

    A missing or null ``asset_class`` is the original crypto filter shape. A value we do not
    recognise must not fall into the crypto contract resolver (a typo or a future class would
    silently resolve crypto contracts), so it raises ``ValueError``.
    """
    kind = declared_kind(filt_dict)
    if kind is None:
        raw = str(filt_dict.get("asset_class") or "").strip().lower()
        raise ValueError(
            f"unknown prediction_universes asset_class {raw!r}; expected one of "
            f"{VENUE_CRYPTO_ASSET_CLASS!r}, {NBA_ASSET_CLASS!r}, "
            f"{DESCRIBED_EVENTS_ASSET_CLASS!r} (legacy alias 'ai_events'), "
            f"{GAME_MARKET_ASSET_CLASS!r} or no asset_class"
        )
    return kind


def is_game_market_filter(filt_dict: Mapping[str, object]) -> bool:
    return asset_class_for_filter(filt_dict) is PredictionUniverseKind.GAME_MARKET


def is_nba_universe_filter(filt_dict: Mapping[str, object]) -> bool:
    return asset_class_for_filter(filt_dict) is PredictionUniverseKind.NBA


def is_ai_events_filter(filt_dict: Mapping[str, object]) -> bool:
    return asset_class_for_filter(filt_dict) is PredictionUniverseKind.DESCRIBED_EVENTS

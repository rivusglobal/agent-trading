"""Venue-neutral instrument-id predicates, answered from the installed venue descriptors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

from rivus.core.contracts.instrument_convention import InstrumentConvention, InstrumentHeadFamily
from rivus.core.contracts.venue.descriptor import require_venue_descriptors

if TYPE_CHECKING:
    from rivus.core.contracts.venue.descriptor import VenueDescriptorRegistry
    from rivus.core.infra.config.rivus_config import RivusConfig


def _registry() -> VenueDescriptorRegistry:
    return require_venue_descriptors()


class UnsupportedInstrumentVenueError(NotImplementedError):
    """Instruments of a venue that has no adapter on this path reached it."""

    def __init__(self, instrument_ids: tuple[str, ...], template: str) -> None:
        self.instrument_ids = instrument_ids
        super().__init__(template.format(instrument_ids=list(instrument_ids)))


def convention_for_instrument(instrument_id: str) -> InstrumentConvention | None:
    """The convention of ``instrument_id``'s head; ``None`` for a bare or unconventional id."""
    head, separator, _slug = instrument_id.partition(":")
    if not separator:
        return None
    return _registry().convention_for_head(head)


def instrument_slug(instrument_id: str) -> str:
    """The id text after the head (``<head>:<slug>``)."""
    return instrument_id.partition(":")[2]


def is_sparse_tape_bar_instrument(instrument_id: str) -> bool:
    """True for prediction-market contracts whose bars exist only where a trade printed."""
    convention = convention_for_instrument(instrument_id)
    return convention is not None and convention.sparse_tape


def has_precise_trade_bar_window(instrument_id: str) -> bool:
    """True where bars are cached by exact arbitrary window
    and read with close-instant semantics.
    A bar is inside the window when its whole bucket is; both bounds are inclusive.
    """
    convention = convention_for_instrument(instrument_id)
    return convention is not None and convention.precise_window


def densifies_missing_buckets(instrument_id: str) -> bool:
    """True where an empty bucket may be forward-filled; a game market never densifies."""
    convention = convention_for_instrument(instrument_id)
    return convention is not None and convention.densifies


def is_trade_bar_instrument(instrument_id: str) -> bool:
    """True for instruments the trade-aggregated/CLOB-baseline prewarm path owns.

    The one predicate shared by the manifest writer, reader and realtime routing, which
    must agree. ``not`` it still includes per-game instruments: to exclude both, combine
    with :func:`is_per_game_bar_instrument`.
    """
    convention = convention_for_instrument(instrument_id)
    return convention is not None and convention.trade_bar


def is_per_game_bar_instrument(instrument_id: str) -> bool:
    """True for per-game bar instruments (generic cold-store-copy path)."""
    convention = convention_for_instrument(instrument_id)
    return convention is not None and convention.per_game_bars


def is_game_state_instrument(instrument_id: str) -> bool:
    """True for game-market instruments that carry scoreboard state (non-per-game games)."""
    convention = convention_for_instrument(instrument_id)
    return convention is not None and convention.game_state


def _member_family(instrument_id: str) -> InstrumentHeadFamily | None:
    head, separator, _slug = instrument_id.partition(":")
    if not separator:
        return None
    for family in _registry().instrument_families():
        if head == family.head or (
            head.startswith(f"{family.head}_") and head not in family.excluded_heads
        ):
            return family
    return None


def is_family_instrument(instrument_id: str) -> bool:
    """True for any id of a declared head family: ``<head>:`` or ``<head>_<x>:``."""
    return _member_family(instrument_id) is not None


def is_family_head_instrument(instrument_id: str) -> bool:
    """True for an id on a declared family's own head (``<head>:``), not on a member head."""
    head, separator, _slug = instrument_id.partition(":")
    return bool(separator) and any(head == f.head for f in _registry().instrument_families())


def lifetime_convention_for_instrument(instrument_id: str) -> InstrumentConvention | None:
    """The convention that decides ``instrument_id``'s order-lifetime family."""
    convention = convention_for_instrument(instrument_id)
    if convention is not None:
        return convention
    if ":" not in instrument_id:
        bare = _registry().convention_for_head(instrument_id)
        return bare if bare is not None and bare.is_plain else None
    family = _member_family(instrument_id)
    return None if family is None else family.other_members


def is_event_instrument(instrument_id: str) -> bool:
    """True for an event-keyed id: ``<head>:<event marker><key>``, marker declared by the head."""
    convention = convention_for_instrument(instrument_id)
    return (
        convention is not None
        and convention.event_slug_prefix is not None
        and instrument_slug(instrument_id).startswith(convention.event_slug_prefix)
    )


def is_refused_instrument(instrument_id: str) -> bool:
    """True when the id's head is a venue refused on every path (no adapter exists yet)."""
    convention = convention_for_instrument(instrument_id)
    return convention is not None and convention.refused_everywhere is not None


def reject_unsupported_instrument(instrument_id: str) -> None:
    """Raise ``UnsupportedInstrumentVenueError`` for an id refused on every path.

    Guard for backtest/historical-fetch dispatch points whose fall-through branch would
    otherwise send such an id to the wrong fetcher.
    """
    convention = convention_for_instrument(instrument_id)
    if convention is not None and convention.refused_everywhere is not None:
        raise UnsupportedInstrumentVenueError((instrument_id,), convention.refused_everywhere)


def reject_live_unsupported_instruments(instrument_ids: Iterable[str]) -> None:
    """Raise ``UnsupportedInstrumentVenueError`` if any id is refused on paper and live.

    Guard for the paper/live client constructor only: such ids are backtest-only, and the
    runner's per-venue id lists would otherwise give them no client and no bars without any
    error. Not for backtest paths.
    """
    refused: dict[str, list[str]] = {}
    templates: dict[str, str] = {}
    for instrument_id in instrument_ids:
        convention = convention_for_instrument(instrument_id)
        if convention is not None and convention.refused_live is not None:
            refused.setdefault(convention.head, []).append(instrument_id)
            templates[convention.head] = convention.refused_live
    for head, ids in refused.items():
        raise UnsupportedInstrumentVenueError(tuple(ids), templates[head])


def is_generic_exchange_instrument(instrument_id: str) -> bool:
    """True when the id belongs to the generic exchange client, not a family stack.

    Exhaustive: an unknown head raises and a refused one raises
    ``UnsupportedInstrumentVenueError``, never silently routed. A game-state id is
    ``False`` (paper/live rejection is :func:`reject_live_unsupported_instruments`).
    """
    head = instrument_id.split(":", 1)[0]
    if not any(head.startswith(f.head) for f in _registry().instrument_families()):
        return True
    convention = convention_for_instrument(instrument_id)
    if convention is None:
        raise ValueError(f"unknown instrument prefix: {instrument_id!r}")
    if convention.refused_everywhere is not None:
        raise UnsupportedInstrumentVenueError((instrument_id,), convention.refused_everywhere)
    return False


def explicit_trade_bar_ids(config: RivusConfig) -> tuple[str, ...]:
    """The explicit trade-bar ids a run loads, in order.

    Tradable AND data/reference instruments (``config.all_data_instruments()``): the catalog
    resolver and the first-launch expiry gate must see the same set, or an id listed only as a
    reference skips the gate but is still subscribed.
    """
    return tuple(
        dict.fromkeys(i for i in config.all_data_instruments() if is_trade_bar_instrument(i))
    )

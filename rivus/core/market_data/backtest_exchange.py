"""Derive a backtest config's ``exchange`` from its instrument prefixes (never defaulted).

- all prediction-family ids: the family's exchange (``family_exchange``; inert at runtime,
  routing is by prefix);
- all prefixes of one native bar-fetch venue: that venue (``bar_fetch_venue_of_all``);
- otherwise fully prefix-routable (A-share / US equity, maybe with crypto families):
  :data:`PREFIX_ROUTED_EXCHANGE`, a sentinel selecting the source-backed fetcher, accepted by
  ``RivusConfig`` ONLY for such a backtest (paper/live require a real exchange).

Anything else raises here.
"""

from __future__ import annotations

from typing import Sequence

from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.market_data.bars.fetch_source_factory import source_backed_instrument_prefixes
from rivus.core.market_data.bars.sources.us_equity_bar_source import us_equity_instrument_prefixes
from rivus.core.prediction_markets.instrument_convention import is_family_instrument

# Sentinel ``exchange`` value for a backtest whose whole universe is served by the
# prefix-routing bar source and therefore needs no exchange streaming/REST client.
# Accepted by ``RivusConfig.validate`` only in backtest mode with a fully
# prefix-routable universe; never a valid paper/live exchange.
PREFIX_ROUTED_EXCHANGE = "prefix_routed"


def is_prefix_routed_exchange(raw: object) -> bool:
    """True when ``raw`` spells the backtest-only sentinel, ignoring case and surrounding space."""
    return isinstance(raw, str) and raw.strip().casefold() == PREFIX_ROUTED_EXCHANGE


def family_exchange() -> str:
    """The ``exchange`` derived for a universe made only of the instrument family's ids."""
    return require_venue_descriptors().family_exchange()


def _us_equity_prefixes() -> frozenset[str]:
    return frozenset({*us_equity_instrument_prefixes(), "us_equity"})


def _prefixes(instruments: Sequence[str]) -> set[str]:
    prefixes: set[str] = set()
    for instrument_id in instruments:
        prefix, separator, _feedcode = instrument_id.partition(":")
        if not separator:
            raise ValueError(
                f"backtest exchange derivation requires prefixed instruments; got {instrument_id!r}"
            )
        prefixes.add(prefix)
    return prefixes


def all_instruments_prefix_routable(instruments: Sequence[str]) -> bool:
    """Return True when every instrument prefix is served by the source-backed router."""
    if not instruments:
        return False
    return _prefixes(instruments) <= source_backed_instrument_prefixes()


def _prefixes_or_none(instruments: Sequence[str]) -> set[str] | None:
    prefixes: set[str] = set()
    for instrument_id in instruments:
        prefix, separator, _feedcode = instrument_id.partition(":")
        if not separator:
            return None
        prefixes.add(prefix)
    return prefixes


def infer_backtest_exchange(instruments: Sequence[str]) -> str | None:
    """Non-raising twin of :func:`derive_backtest_exchange`: ``None`` when empty or unroutable."""
    if not instruments:
        return None
    prefixes = _prefixes_or_none(instruments)
    if prefixes is None:
        return None
    if all(is_family_instrument(i) for i in instruments):
        return family_exchange()
    if prefixes - source_backed_instrument_prefixes():
        return None
    if (
        native := require_venue_descriptors().bar_fetch_venue_of_all(frozenset(prefixes))
    ) is not None:
        return native
    return PREFIX_ROUTED_EXCHANGE


def derive_backtest_exchange(instruments: Sequence[str]) -> str:
    """Derive the backtest ``exchange`` from instrument prefixes (no silent default).

    Raises ``ValueError`` when the universe is empty or carries a prefix that is
    neither a native bar-fetch family nor otherwise prefix-routable — the
    caller must fail loudly, never fall back to a guessed exchange.
    """
    if not instruments:
        raise ValueError("cannot derive backtest exchange from an empty instrument universe")
    prefixes = _prefixes(instruments)
    if all(is_family_instrument(i) for i in instruments):
        return family_exchange()
    unsupported = prefixes - source_backed_instrument_prefixes()
    if unsupported:
        raise ValueError(
            "cannot derive backtest exchange: instrument prefix(es) "
            f"{sorted(unsupported)} are not prefix-routable and match no native "
            "exchange family"
        )
    if (
        native := require_venue_descriptors().bar_fetch_venue_of_all(frozenset(prefixes))
    ) is not None:
        return native
    # Fully prefix-routable, but not a single native-exchange family (A-share,
    # US-equity, or a mix): serve bars through the source-backed fetcher and
    # construct no exchange client.
    return PREFIX_ROUTED_EXCHANGE


def derive_paper_exchange(instruments: Sequence[str]) -> str:
    """Derive a PAPER engine's ``exchange``: the backtest derivation, except that a universe
    of only US-equity ids trades the descriptor's US-equity paper venue instead of the
    backtest-only sentinel that paper launch refuses. A mixed or A-share universe still
    derives the sentinel and is refused loudly at launch.
    """
    exchange = derive_backtest_exchange(instruments)
    if exchange == PREFIX_ROUTED_EXCHANGE and _prefixes(instruments) <= _us_equity_prefixes():
        return require_venue_descriptors().us_equity_paper_exchange()
    return exchange

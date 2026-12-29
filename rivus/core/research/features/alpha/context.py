"""AlphaContext protocol and ``SimpleBarContext``, a replay context without a
``MarketContext`` portfolio.

FROZEN: still used by ``AlphaIcRunner`` and every ``AlphaFamily.compute``. New code
takes :class:`DataContext`; no new consumer or ``get_bars`` call site.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.prediction_markets.contracts.prediction_contract_spec import contract_life_end
from rivus.core.research.features.errors import UnprovisionedContextFrequencyError

if TYPE_CHECKING:
    from rivus.core.market_data.baskets.client import BasketClient
    from rivus.core.market_data.baskets.types import BasketDefinition
    from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
        PredictionContractSpec,
    )


@runtime_checkable
class AlphaContext(Protocol):
    """Structural protocol for per-bar alpha contexts.

    ``reference_instrument_ids`` (resolved fetch ids) are readable via ``get_bars`` but
    never scored; discover them there, never by a literal ticker.
    """

    @property
    def timestamp(self) -> datetime: ...

    @property
    def instruments(self) -> list[str]: ...

    @property
    def full_instruments(self) -> list[str]: ...

    @property
    def active_instruments(self) -> list[str]: ...

    @property
    def reference_instrument_ids(self) -> frozenset[str]: ...

    def get_bars(self, instrument_id: str, lookback: int) -> list[Bar]: ...


@runtime_checkable
class BasketAwareContext(Protocol):
    """Optional basket surface (``has_basket`` / ``get_basket``) on :class:`AlphaContext`.
    Families probe it structurally, never by class, and check ``has_basket``.
    """

    @property
    def has_basket(self) -> bool: ...

    def get_basket(self, etf_instrument_id: str) -> "BasketDefinition": ...


class SimpleBarContext:
    """Lightweight bar-only context for alpha computation.

    With ``basket_client``, ``get_basket(etf)`` reads as of ``timestamp``; without it
    ``has_basket`` is False and ``get_basket`` raises. ``reference_instrument_ids`` are
    loaded but excluded from ``full_instruments``/``active_instruments``, matching
    ``MarketContext`` so eval and trading score identically.
    """

    def __init__(
        self,
        timestamp: datetime,
        bars: dict[str, dict[str, list[Bar]]],
        contract_specs: "dict[str, PredictionContractSpec] | None" = None,
        basket_client: "BasketClient | None" = None,
        reference_instrument_ids: frozenset[str] = frozenset(),
    ) -> None:
        self._timestamp = timestamp
        # Sort ascending by timestamp so families can safely read bars[-1] as current bar.
        self._bars = {
            inst: {freq: sorted(bs, key=lambda b: b.timestamp) for freq, bs in freqs.items()}
            for inst, freqs in bars.items()
        }
        self._contract_specs: "dict[str, PredictionContractSpec]" = (
            contract_specs if contract_specs is not None else {}
        )
        self._basket_client: "BasketClient | None" = basket_client
        self._reference_instrument_ids: frozenset[str] = reference_instrument_ids

    @property
    def timestamp(self) -> datetime:
        return self._timestamp

    @property
    def reference_instrument_ids(self) -> frozenset[str]:
        """Loaded-but-never-scored reference instruments (same name as ``MarketContext``)."""
        return self._reference_instrument_ids

    @property
    def full_instruments(self) -> list[str]:
        """Get list of all instruments with available data (full static set).

        Excludes ``reference_instrument_ids`` (data-only constituents loaded
        for a basket family but never scoreable/tradeable) — mirrors
        ``MarketContext.full_instruments``.
        """
        return sorted(set(self._bars.keys()) - self._reference_instrument_ids)

    @property
    def instruments(self) -> list[str]:
        """Alias for full_instruments."""
        return self.full_instruments

    @property
    def active_instruments(self) -> list[str]:
        """Subset of full_instruments that are currently active."""
        if not self._contract_specs:
            return self.full_instruments
        ts = self._timestamp
        return [
            iid
            for iid in self.full_instruments
            if (spec := self._contract_specs.get(iid)) is None
            or (spec.market_start <= ts and contract_life_end(spec) > ts)
        ]

    def get_bars(self, instrument_id: str, lookback: int) -> list[Bar]:
        """The trailing ``lookback`` bars for ``instrument_id``.

        No frequency argument: a context serves one frequency, so source cannot encode a
        different one. An absent instrument reads empty (not yet listed); one provisioned at
        several frequencies raises.
        """
        per_frequency = self._bars.get(instrument_id)
        if not per_frequency:
            return []
        if len(per_frequency) > 1:
            raise UnprovisionedContextFrequencyError(instrument_id, sorted(per_frequency), lookback)
        (all_bars,) = per_frequency.values()
        return all_bars[-lookback:] if lookback > 0 else all_bars

    def bars(self, instrument_id: str, *, lookback: int, frequency: str | None = None) -> list[Bar]:
        """Stored candidate source calls ``context.bars(...)``; it reads ``get_bars``.

        A ``frequency`` literal has no provisioned frequency to be checked against here
        (only the replay context has one), so it is refused rather than ignored.
        """
        if frequency is not None:
            raise TypeError(
                f"{type(self).__name__}.get_bars() takes no 'frequency' argument "
                "and this context has no provisioned frequency to check "
                f"{frequency!r} against."
            )
        return self.get_bars(instrument_id, lookback)

    @property
    def has_basket(self) -> bool:
        """True when this context was constructed with a basket client."""
        return self._basket_client is not None

    def get_basket(self, etf_instrument_id: str) -> "BasketDefinition":
        """Return the basket snapshot effective at ``self.timestamp`` for ``etf_instrument_id``."""
        if self._basket_client is None:
            raise ValueError(
                f"No basket surface available for instrument {etf_instrument_id!r}. "
                "SimpleBarContext was not constructed with 'basket_client'. "
                "Families that require basket definitions must be evaluated with a context "
                "that has a BasketClient configured."
            )
        return self._basket_client.get_basket(etf_instrument_id, as_of=self._timestamp)

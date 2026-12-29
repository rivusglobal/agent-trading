"""Market Context"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Callable, Dict, List, Optional

from rivus.core.backtesting.retention_ledger import RetentionLedger
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.contracts.portfolio_value_source import PortfolioValueSource
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.market_data.fields.book_snapshot import BookSnapshot
from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
    PredictionContractSpec,
    contract_life_end,
    direction_window_start,
)
from rivus.core.prediction_markets.contracts.types import PredictionContractSubtype

if TYPE_CHECKING:
    from rivus.core.market_data.baskets.client import BasketClient
    from rivus.core.market_data.baskets.types import BasketDefinition


@dataclass(frozen=True)
class ExecutionPendingOrderSnapshot:
    """Immutable strategy-facing view of an engine-owned pending order."""

    order_id: str
    signal_id: str
    strategy_id: str
    instrument_id: str
    quantity: Decimal
    order_type: str
    created_bar_timestamp: datetime
    price: Optional[Decimal]
    trigger_price: Optional[Decimal]
    ttl_bars: Optional[int]
    bars_elapsed: int
    reduce_only: bool
    reason: Optional[str]


@dataclass(frozen=True)
class ExecutionFillSnapshot:
    """Immutable strategy-facing view of a recorded fill."""

    trade_id: str
    instrument_id: str
    timestamp: datetime
    quantity: Decimal
    price: Decimal
    fees: Decimal
    fill_type: Optional[str]
    requested_price: Optional[Decimal]
    slippage_bps: Optional[Decimal]
    fill_proportion: Optional[Decimal]
    reason: Optional[str]


@dataclass(frozen=True)
class ExecutionOrderStatusSnapshot:
    """Immutable mode-neutral lifecycle status exposed to strategies."""

    order_id: str
    instrument_id: str
    status: str
    timestamp: datetime
    order_type: Optional[str]
    quantity: Decimal
    trade_id: Optional[str] = None
    reason: Optional[str] = None


@dataclass(frozen=True)
class ExecutionFeedbackSnapshot:
    """Mode-neutral execution feedback available on every strategy context."""

    pending_orders: tuple[ExecutionPendingOrderSnapshot, ...] = ()
    recent_fills: tuple[ExecutionFillSnapshot, ...] = ()
    order_statuses: tuple[ExecutionOrderStatusSnapshot, ...] = ()

    def pending_for(self, instrument_id: str) -> tuple[ExecutionPendingOrderSnapshot, ...]:
        """Return pending orders for one instrument."""
        return tuple(order for order in self.pending_orders if order.instrument_id == instrument_id)

    def fills_for(self, instrument_id: str) -> tuple[ExecutionFillSnapshot, ...]:
        """Return recent fills for one instrument."""
        return tuple(fill for fill in self.recent_fills if fill.instrument_id == instrument_id)

    def statuses_for(self, instrument_id: str) -> tuple[ExecutionOrderStatusSnapshot, ...]:
        """Return known order statuses for one instrument."""
        return tuple(
            status for status in self.order_statuses if status.instrument_id == instrument_id
        )


# Identity-only sentinel marking a MarketContext whose execution snapshot is built on first read.
LAZY_EXECUTION_FEEDBACK = ExecutionFeedbackSnapshot()


def resolve_prediction_contract_active(
    spec: Optional[PredictionContractSpec], timestamp: datetime
) -> bool:
    """Whether a prediction contract is active at ``timestamp``; shared by
    ``active_instruments`` and ``TradingEngine._engine_universe``.

    - ``spec is None`` (crypto): always active.
    - DIRECTION: ``[expiry - duration_minutes, expiry)``; Gamma ``market_start`` is
      listing time (~24 h early) and unused. Missing/non-positive duration raises.
    - Others: ``[market_start, contract_life_end)`` (a resolved generic event's venue
      close can be later than ``expiry``).
    - ``timestamp == expiry`` is expired.
    """
    if spec is None:
        return True
    start = spec.market_start
    if spec.contract_subtype == PredictionContractSubtype.DIRECTION:
        if spec.duration_minutes is None or spec.duration_minutes <= 0:
            raise ValueError(
                f"Direction contract {spec.instrument_id!r} has invalid duration_minutes"
            )
        start = direction_window_start(spec.expiry, spec.duration_minutes)
    return start <= timestamp < contract_life_end(spec)


def resolve_prediction_contract_expired(
    spec: Optional[PredictionContractSpec], timestamp: datetime
) -> bool:
    """Whether the contract's own window has concluded (``timestamp >= expiry``).

    Unlike :func:`resolve_prediction_contract_active`, a not-yet-started window is not
    expired (staleness detection). ``spec is None`` is never expired.
    """
    if spec is None:
        return False
    return timestamp >= contract_life_end(spec)


class ReadCapExceededError(RuntimeError):
    """A ``get_bars`` caller asked for more bars than the effective per-frequency cap
    ``max(declared_warmup, max_historical_bars)``: the strategy under-declared. Distinct
    from the retention-eviction ``RuntimeError`` of
    :meth:`MarketContext._assert_shortfall_is_not_eviction`.
    """

    def __init__(self, instrument_id: str, frequency: str, lookback: int, cap: int) -> None:
        self.instrument_id = instrument_id
        self.frequency = frequency
        self.lookback = lookback
        self.cap = cap
        super().__init__(
            f"{instrument_id!r} @ {frequency!r}: requested {lookback} bars but the "
            f"effective read cap for this frequency is {cap} "
            "(max(declared required_warmup_bars, max_historical_bars)). "
            "The strategy is querying deeper than its own declared warmup "
            "requirement, or, if it declares no requirement for this frequency, "
            "deeper than max_historical_bars. Fix by declaring the true "
            "requirement in required_warmup_bars() so the cap is raised to cover "
            "it, or reduce the read to at most the declared depth."
        )


class UnprovisionedFrequencyError(RuntimeError):
    """A ``get_bars`` caller read a frequency the run never provisioned a read cap for.

    The cap map covers ``EngineConfig.frequencies``, which also gates writes; reaching an
    unlisted one means they diverged and the window was silently capped.
    """

    def __init__(
        self, instrument_id: str, frequency: str, lookback: int, provisioned: List[str]
    ) -> None:
        self.instrument_id = instrument_id
        self.frequency = frequency
        self.lookback = lookback
        self.provisioned = list(provisioned)
        super().__init__(
            f"{instrument_id!r} @ {frequency!r}: requested {lookback} bars at a "
            f"frequency this run never provisioned. Provisioned frequencies: "
            f"{self.provisioned or '<none>'}. Bars exist for {frequency!r} but no "
            "effective read cap was resolved for it, so the read was capped at the "
            "raw max_historical_bars scalar rather than at "
            "max(declared required_warmup_bars, max_historical_bars) — the silent "
            "truncation the effective cap exists to prevent. Either add "
            f"{frequency!r} to the job's configured frequencies (and declare it in "
            "the strategy's required_warmup_bars()), or stop reading it — a "
            "frequency outside the run's allowlist is normally never loaded at all, "
            "so this read would otherwise return an empty list."
        )


@dataclass(frozen=True)
class MarketContext:
    """Immutable market state at a point in time.

    Guarantees no lookahead: all data is from timestamp or earlier.
    """

    timestamp: datetime
    portfolio: Portfolio

    # Historical bars by instrument and frequency
    # bars[instrument_id][frequency] = List[Bar] (sorted by timestamp)
    #
    # Typed as a read-only ``Mapping`` so the engine can supply either a plain
    # materialized ``dict`` (tests, tools, direct construction) OR a lazy
    # slice-on-access view (``LazyMarketBars``) that only bisect-slices the
    # (instrument, frequency) pairs a strategy actually reads. A ``dict`` still
    # satisfies this annotation, so every existing direct construction is unchanged.
    bars: Mapping[str, Mapping[str, List[Bar]]]

    # Current order book snapshots by instrument
    books: Dict[str, BookSnapshot]

    # Configured run starting capital. Engine-created contexts supply this so
    # strategies can convert an initial-capital fraction into a stable absolute
    # sizing decision even after warm starts or marked-to-market PnL changes.
    # ``None`` preserves compatibility with direct/manual contexts.
    initial_capital: Decimal | None = None

    # Read-only source for the engine's current marked-to-market portfolio value.
    # The engine supplies this for strategy signal generation. ``None`` preserves
    # compatibility with direct/manual MarketContext construction in tests and tools.
    portfolio_value_source: PortfolioValueSource | None = None

    # Mode-neutral read model for execution feedback. Strategies can inspect
    # pending orders, recent fills, and current known order statuses through
    # this immutable snapshot without branching on backtest/paper/live mode.
    execution: ExecutionFeedbackSnapshot = field(default_factory=ExecutionFeedbackSnapshot)

    # Prediction-contract specs keyed by instrument_id. Crypto instruments are
    # NOT present in this dict — they're treated as always-active. Used by the
    # ``active_instruments`` property to filter out contracts that have already
    # expired at ``self.timestamp``. Defaults to an empty dict so existing
    # callers (and tests) that omit it keep working unchanged.
    contract_specs: Dict[str, PredictionContractSpec] = field(default_factory=dict)

    # Data-universe vs score-universe split (basket-surface spec): instrument
    # ids whose bars are loaded (reachable via ``get_bars()``) but that must
    # never appear in ``full_instruments``/``active_instruments`` — e.g. ETF
    # constituent bars loaded for a basket family but never scoreable/tradeable.
    # Defaults to an empty frozenset so every existing caller/test that omits
    # it keeps full_instruments unchanged (like ``contract_specs``/``aux``).
    reference_instrument_ids: frozenset[str] = field(default_factory=frozenset)

    # Basket surface (additive, optional — mirrors the funding facet). A plain
    # field, not a cached property: BasketClient itself does the lazy
    # in-memory series caching, so re-passing the same client instance into
    # every MarketContext snapshot costs nothing.
    basket_client: "BasketClient | None" = None

    # Fail-loud safety net for a never-known reference instrument,
    # a mutable ``set`` reference
    # OWNED by the engine (mirrors ``basket_client`` — the field binding is
    # frozen, the referenced object is not). Every ``MarketContext`` snapshot
    # within one backtest run shares the SAME set instance, so misses recorded
    # by ``get_bars`` accumulate across every tick. ``None`` (the default) is
    # the back-compat no-op for every existing ``MarketContext(...)``
    # construction across the test suite. Checked once by
    # ``BacktestExecutor.run`` after the full run; paper/live share the same
    # engine, so the set is written there on a miss too, but never read.
    unresolved_instrument_queries: "set[str] | None" = None

    # Engine-supplied precomputed value of ``full_instruments`` (already sorted
    # and with ``reference_instrument_ids`` excluded). When the engine builds a
    # snapshot over a lazy ``bars`` view it passes its own cached instrument list
    # here so ``full_instruments`` / ``active_instruments`` stay O(1) instead of
    # re-materializing ``bars.keys()`` (which the lazy view keeps un-sliced) and
    # re-sorting every access. ``None`` (the default) preserves the exact prior
    # behavior for every direct/manual construction: recompute from ``bars`` and
    # ``books`` keys on demand.
    full_instrument_ids: Optional[List[str]] = None

    # Streaming-retention attribution, OWNED by the engine (mirrors
    # ``unresolved_instrument_queries`` — the binding is frozen, the referenced
    # object is not), so evictions recorded on any tick are visible to every
    # later snapshot. Lets :meth:`get_bars` attribute a short read to the right
    # one of its three causes. ``None`` — the default for every non-engine
    # construction — makes the guard inert.
    retention_ledger: Optional[RetentionLedger] = None

    # The SAME per-frequency effective read cap
    # (``max(declared_warmup, max_historical_bars)``) the engine computed via
    # :func:`rivus.core.market_data.warmup.resolve_effective_read_cap_by_frequency`
    # and handed to the ``LazyMarketBars`` view backing ``bars``. Lets
    # :meth:`get_bars` tell "the cap produced this short window" apart from
    # retention eviction: a read is cap-caused precisely when its ``lookback``
    # exceeds this frequency's entry, which can only happen when the caller
    # asks for MORE than the run ever provisioned (declaration or ceiling,
    # whichever is deeper) — a strategy under-provisioning bug, never a
    # retention concern. ``None`` — the default for every non-engine
    # construction — makes this guard inert, exactly like ``retention_ledger``.
    read_cap_by_frequency: Optional[Mapping[str, int]] = None
    _execution_builder: Optional[Callable[[], ExecutionFeedbackSnapshot]] = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        # PredictionContractSpec.expiry is always tz-aware (enforced by its
        # own __post_init__). Comparing a naive ``self.timestamp`` against
        # those tz-aware expiries inside ``active_instruments`` raises
        # ``TypeError`` mid-backtest. Catch the misuse at construction time —
        # but only when contract_specs is populated, to preserve backward
        # compatibility for crypto-only callers / tests that omit timezone.
        if self.contract_specs and self.timestamp.tzinfo is None:
            raise ValueError(
                "MarketContext.timestamp must be timezone-aware when "
                "contract_specs is non-empty (prediction-market contracts "
                "carry tz-aware expiries)."
            )
        if self._execution_builder is not None and self.execution is LAZY_EXECUTION_FEEDBACK:
            object.__delattr__(self, "execution")

    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> ExecutionFeedbackSnapshot:
            if name == "execution" and self._execution_builder is not None:
                snapshot = self._execution_builder()
                object.__setattr__(self, "execution", snapshot)
                object.__setattr__(self, "_execution_builder", None)
                return snapshot
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def get_bars(self, instrument_id: str, lookback: int, frequency: str = "1m") -> List[Bar]:
        """Get recent bars for instrument."""
        if instrument_id not in self.bars:
            if self.unresolved_instrument_queries is not None:
                self.unresolved_instrument_queries.add(instrument_id)
            return []

        if frequency not in self.bars[instrument_id]:
            return []

        all_bars = self.bars[instrument_id][frequency]
        if lookback <= 0:
            return all_bars
        window = all_bars[-lookback:]
        if len(window) < lookback:
            self._assert_shortfall_is_not_undercapped(instrument_id, frequency, lookback)
            self._assert_shortfall_is_not_eviction(instrument_id, frequency, lookback, window)
        return window

    def _assert_shortfall_is_not_undercapped(
        self,
        instrument_id: str,
        frequency: str,
        lookback: int,
    ) -> None:
        """Raise when a short read is caused by exceeding the effective read cap.

        The cap is ``max(declared_warmup, max_historical_bars)`` per frequency, so exceeding it
        means the strategy under-declared (``required_warmup_bars()``, or the job ceiling for an
        undeclared frequency). Runs BEFORE :meth:`_assert_shortfall_is_not_eviction`.

        A no-op without ``read_cap_by_frequency`` (non-engine construction). When the map is
        supplied it must cover the frequency, else raise: it is built from the same
        ``EngineConfig.frequencies`` allowlist that admits bars, and treating a missing entry as "no
        cap" would serve a window silently truncated at the raw ``max_historical_bars``.
        """
        if self.read_cap_by_frequency is None:
            return
        if frequency not in self.read_cap_by_frequency:
            raise UnprovisionedFrequencyError(
                instrument_id, frequency, lookback, sorted(self.read_cap_by_frequency)
            )
        cap = self.read_cap_by_frequency[frequency]
        if lookback <= cap:
            return
        raise ReadCapExceededError(instrument_id, frequency, lookback, cap)

    def _assert_shortfall_is_not_eviction(
        self,
        instrument_id: str,
        frequency: str,
        lookback: int,
        window: List[Bar],
    ) -> None:
        """Raise when a short read is caused by streaming retention.

        Causes are listed in :mod:`rivus.core.backtesting.retention_ledger`; only eviction is a bug.

        - History does not reach back that far: no eviction recorded, return.
        - Read cap: already raised by :meth:`_assert_shortfall_is_not_undercapped`. Without a
          ``read_cap_by_frequency`` map the RAW retained depth below tells it apart.
        - Retention evicted bars: it assumes one bar per interval, false for gappy series. A short
          window would give a plausible wrong result, so raise.

        The RAW pool is checked, not only the eviction record, so a small eviction is not blamed for
        a window the cap produced.
        """
        if self.retention_ledger is None:
            return
        cutoff = self.retention_ledger.evicted_cutoff(instrument_id, frequency)
        if cutoff is None:
            return
        raw_depth = self.retention_ledger.raw_depth_at(instrument_id, frequency, self.timestamp)
        if raw_depth >= lookback:
            # Enough history is retained; the read cap produced the short window.
            return
        oldest = window[0].timestamp.isoformat() if window else "none retained"
        raise RuntimeError(
            f"Streaming retention evicted bars still needed by {instrument_id!r} @ "
            f"{frequency!r}: asked for {lookback} bars at "
            f"{self.timestamp.isoformat()}, but only {raw_depth} are retained "
            f"(oldest {oldest}; everything before {cutoff.isoformat()} was "
            "evicted). The retention window is sized in bar intervals "
            "(bars x frequency), which under-reaches for a series with gaps — an "
            "instrument that emits no bar for an empty bucket, or one that skips "
            "weekends and holidays, spans more wall-clock per bar than a dense "
            "series does. Returning a short window here would let the strategy "
            "compute over fewer bars than it requested and report a plausible "
            "wrong result, so this fails instead. Either declare the deeper "
            "requirement via required_warmup_bars, or run this config on the "
            "eager path (streaming=False), which retains the whole window."
        )

    def get_latest_bar(self, instrument_id: str, frequency: str = "1m") -> Optional[Bar]:
        """Get most recent bar for instrument."""
        bars = self.get_bars(instrument_id, lookback=1, frequency=frequency)
        return bars[0] if bars else None

    def get_book(self, instrument_id: str) -> Optional[BookSnapshot]:
        """Get current order book snapshot for instrument."""
        return self.books.get(instrument_id)

    @property
    def pending_orders(self) -> tuple[ExecutionPendingOrderSnapshot, ...]:
        """Alias for ``execution.pending_orders``."""
        return self.execution.pending_orders

    @property
    def recent_fills(self) -> tuple[ExecutionFillSnapshot, ...]:
        """Alias for ``execution.recent_fills``."""
        return self.execution.recent_fills

    @property
    def order_statuses(self) -> tuple[ExecutionOrderStatusSnapshot, ...]:
        """Alias for ``execution.order_statuses``."""
        return self.execution.order_statuses

    def get_recent_fills(self, instrument_id: str) -> tuple[ExecutionFillSnapshot, ...]:
        """Return recent fills for one instrument."""
        return self.execution.fills_for(instrument_id)

    def get_pending_orders(self, instrument_id: str) -> tuple[ExecutionPendingOrderSnapshot, ...]:
        """Return pending orders for one instrument."""
        return self.execution.pending_for(instrument_id)

    def get_order_statuses(self, instrument_id: str) -> tuple[ExecutionOrderStatusSnapshot, ...]:
        """Return known order statuses for one instrument."""
        return self.execution.statuses_for(instrument_id)

    def get_mid_price(self, instrument_id: str) -> Optional[float]:
        """Get current mid price from order book."""
        book = self.get_book(instrument_id)
        if not book or not book.is_valid:
            return None

        if not book.bids or not book.asks:
            return None

        best_bid = book.bids[0][0]
        best_ask = book.asks[0][0]
        return (best_bid + best_ask) / 2.0

    @property
    def has_basket(self) -> bool:
        """True when this context was constructed with a basket client."""
        return self.basket_client is not None

    def get_basket(self, etf_instrument_id: str) -> "BasketDefinition":
        """Return the basket snapshot effective at ``self.timestamp`` for ``etf_instrument_id``.

        Delegates to ``BasketClient.get_basket(etf_instrument_id, as_of=self.timestamp)``.
        Raises ``ValueError`` when no basket client is configured — mirrors
        ``SimpleBarContext.get_basket``'s fail-loud contract.
        """
        if self.basket_client is None:
            raise ValueError(
                f"No basket surface available for instrument {etf_instrument_id!r}. "
                "MarketContext was not constructed with 'basket_client'. "
                "Strategies that require basket definitions must declare basket need "
                "so the trading-path hydration wires a BasketClient before the run starts."
            )
        return self.basket_client.get_basket(etf_instrument_id, as_of=self.timestamp)

    @property
    def full_instruments(self) -> List[str]:
        """All instruments with data, sorted (deterministic cross-sectional ordering), excluding
        ``reference_instrument_ids``.
        """
        if self.full_instrument_ids is not None:
            return self.full_instrument_ids
        return sorted(
            (set(self.bars.keys()) | set(self.books.keys())) - self.reference_instrument_ids
        )

    @property
    def instruments(self) -> List[str]:
        """Alias for full_instruments."""
        return self.full_instruments

    @property
    def active_instruments(self) -> List[str]:
        """Subset of ``full_instruments`` tradeable now (see
        :func:`resolve_prediction_contract_active`); crypto is always active.
        """
        if not self.contract_specs:
            return self.full_instruments
        ts = self.timestamp
        return [
            instrument_id
            for instrument_id in self.full_instruments
            if resolve_prediction_contract_active(self.contract_specs.get(instrument_id), ts)
        ]

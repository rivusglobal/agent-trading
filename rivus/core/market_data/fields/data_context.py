"""DataContext — the read-only, clock-bound, universe-bound data capability.

A strategy/family receives a :class:`DataContext` and reads fields through it, and every read is
cut in the store at ``self.timestamp`` — there is no caller-supplied ``asof`` parameter. That stops
accidental look-ahead by code that uses the context as given. It is not a sandbox: strategies are
ordinary in-process Python and can reach the store or build a context with another clock.

The context exposes exactly three field-read methods plus the bound ``universe``: :meth:`get_field`
(grid-aligned view), :meth:`get_raw_field` (native-cadence view for external fields) and
:meth:`get_raw_bar_field` (cadence-aware raw view for built-in BAR fields; no FFILL, so an interior
gap drops out instead of duplicating the prior bar), plus the lenient
:meth:`get_raw_bar_field_or_empty` variant for a cross-sectional strategy's per-instrument warmup
reads (returns ``[]`` instead of raising ``FieldCoverageError`` for the engine's own zero-bars-yet
case; every other read stays fail-loud). Deliberately absent: ``get_bars``, ``has_field``, any
helper math, any portfolio member, and any write surface.
Portfolio is an ARGUMENT to strategies, never a context member.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Callable, Iterator, Mapping, Sequence, TypeVar

from rivus.core.contracts.errors import CandidateContractTypeError, CandidateContractViolationError
from rivus.core.infra.process.state import ProcessCache
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS
from rivus.core.market_data.catalog.canonical import canonicalize_source_id_if_needed
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fields.book_quote import BookQuote
from rivus.core.market_data.fields.constant import DEFAULT_GRID
from rivus.core.market_data.fields.coverage_log import (
    FieldCoverageEvent,
    FieldCoverageLog,
    FieldCoverageReason,
    FieldReadShape,
    FieldSkip,
    SkipRun,
)
from rivus.core.market_data.fields.errors import (
    FieldCoverageError,
    InstrumentNotLoadedError,
    MixedCalendarLookbackError,
    UnknownFieldError,
)
from rivus.core.market_data.fields.field.store import FieldStore
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.error.errors import (
    WalletPositionsActivationMissingError,
)
from rivus.core.market_data.fields.ingestion.informational_wallet_positions import (
    InformationalWalletPositions,
)
from rivus.core.market_data.fields.ingestion.wallet.positions_baseline import (
    activation_relative_snapshot,
)
from rivus.core.market_data.fields.split_adjustment import (
    off_share_basis,
    share_basis_frequency,
)
from rivus.core.market_data.fields.types import ResolvedUniverse
from rivus.core.market_data.fields.unserved_bar_grid_error import UnservedBarGridError
from rivus.core.market_data.trading_calendar import (
    MarketCalendar,
    is_calendar_bound_instrument,
    resolve_market_calendar,
)
from rivus.core.research.features.bar.grid import BarGrid

if TYPE_CHECKING:
    from rivus.core.market_data.fields.ingestion.informational_wallet_positions import (
        InformationalWalletPositions,
    )
    from rivus.core.market_data.fields.ingestion.wallet.positions_baseline import (
        WalletPositionsBaseline,
    )
    from rivus.core.market_data.fields.ingestion.wallet.types import WalletPositionsSnapshot

_T = TypeVar("_T")


_CALENDARS: ProcessCache[tuple[str, ...], frozenset[MarketCalendar]] = ProcessCache(
    "rivus.core.market_data.fields.data_context._CALENDARS"
)


def _calendars_of(instrument_ids: tuple[str, ...]) -> frozenset[MarketCalendar]:
    return _CALENDARS.memo(instrument_ids, lambda: _compute_calendars_of(instrument_ids))


def _compute_calendars_of(instrument_ids: tuple[str, ...]) -> frozenset[MarketCalendar]:
    return frozenset(
        resolve_market_calendar(i) if is_calendar_bound_instrument(i) else MarketCalendar.CONTINUOUS
        for i in instrument_ids
    )


@dataclass(frozen=True)
class DataContext:
    """Immutable read capability over the field store at one instant.

    Parameters
    ----------
    timestamp:
        The clock. Every read is as-of this instant — only observations with
        ``timestamp <= self.timestamp`` are visible. Tz-aware UTC.
    universe:
        The instrument set (and per-instrument metadata) this context is bound
        to.
    store:
        The :class:`FieldStore` the reads delegate to. Named ``_store`` on
        access is discouraged; it is a constructor argument, not public API —
        strategies use the read methods, not the store directly.
    bar_grid:
        The panel grid this context lives on: the interval AND the
        trading calendar every :meth:`get_field` window is measured in.
        Required and undefaulted — the caller that owns the panel
        (``FieldIcEvaluator``, the engine, a strategy building its own context)
        declares it, and a family can no longer name a grid of its own that
        disagrees with the panel's evaluation timestamps.
    """

    timestamp: datetime
    universe: ResolvedUniverse
    _store: FieldStore = field(repr=False)
    bar_grid: BarGrid = field(kw_only=True)
    _declared_field_names: frozenset[str] | None = field(default=None, repr=False, compare=False)
    # Catalog external field names installed in the process. When set alongside
    # ``_declared_field_names``, reads outside both are logged as UNKNOWN_FIELD rather than
    # UNDECLARED_FIELD so typos stay distinct from undeclared catalog fields.
    _known_catalog_field_names: frozenset[str] | None = field(
        default=None, repr=False, compare=False
    )
    # The bar frequencies the run declares (its config ``bar_frequencies`` plus any reference
    # instrument's own). A raw bar read on any other grid raises ``UnservedBarGridError``.
    # ``None`` only for an evaluation-panel context, which belongs to no run and declares none.
    _served_bar_grids: frozenset[str] | None = field(default=None, repr=False, compare=False)
    # The worldview's reference instruments an alpha evaluation loaded (never scored, each at its
    # own frequency). Empty outside an evaluation panel.
    _reference_instrument_ids: frozenset[str] = field(
        default=frozenset(), repr=False, compare=False
    )
    # Canonical ids of everything an evaluation panel loaded (scored on any day, and references),
    # built once by the evaluator. ``None`` outside an evaluation panel.
    _loaded_instrument_ids: frozenset[str] | None = field(default=None, repr=False, compare=False)
    # (wallet, decision time) -> the wallet's latest FRESH positions snapshot, ``None`` when none
    # is fresh. ``None`` in every run that produces no snapshots (a backtest, an eval).
    _wallet_positions: Callable[[str, datetime], "WalletPositionsSnapshot | None"] | None = field(
        default=None, repr=False, compare=False
    )
    # (wallet, decision time) -> this run's positions activation A and the wallet's holdings at
    # A, ``None`` before A is known. The engine binds whether it may claim A.
    # Unset while ``_wallet_positions`` is set: the default read refuses (never full holdings).
    _wallet_positions_activation: (
        Callable[[str, datetime], "WalletPositionsBaseline | None"] | None
    ) = field(default=None, repr=False, compare=False)
    # instrument -> its current top-of-book quote. ``None`` in every run with
    # no live book (a backtest, an eval): ``get_book_quote`` then answers NO_QUOTE.
    _book_quote: Callable[[str], BookQuote] | None = field(default=None, repr=False, compare=False)
    # field name -> ascending positions in ``universe.active_instruments`` whose window of that
    # field can be complete now, ``None`` when unknown. Set by an evaluation panel only.
    _covered_positions: Callable[[str], Sequence[int] | None] | None = field(
        default=None, repr=False, compare=False
    )
    _coverage: FieldCoverageLog = field(default_factory=FieldCoverageLog, repr=False, compare=False)

    @property
    def bar_frequency(self) -> str:
        """The run's primary bar frequency (e.g. ``"5m"``): the grid its strategy runs on."""
        return self.bar_grid.bar_frequency.value

    def bars_for_minutes(self, minutes: int) -> int:
        """How many bars of :attr:`bar_frequency` span ``minutes`` (30 min on ``5m`` is 6).

        Raises ``CandidateContractViolationError`` when ``minutes`` is not a positive whole
        number of bars, never rounding a lookback to a different duration.
        """
        bar_seconds = int(FREQUENCY_DELTAS[self.bar_grid.bar_frequency].total_seconds())
        if minutes < 1 or (minutes * 60) % bar_seconds != 0:
            raise CandidateContractViolationError(
                f"{minutes} min is not a positive whole number of {self.bar_frequency} bars"
            )
        return minutes * 60 // bar_seconds

    @property
    def reference_instrument_ids(self) -> frozenset[str]:
        """Prefixed fetch ids of the references this evaluation loaded, never scored.

        Read each with ``get_raw_bar_field(id, "close", grid=<its declared frequency>)``: a
        reference exists only at that frequency, so ``get_field`` on the panel grid cannot see it.
        Empty outside an evaluation panel and when the worldview declares none.
        """
        return self._reference_instrument_ids

    def _require_served_grid(self, grid: str) -> None:
        if self._served_bar_grids is not None and grid not in self._served_bar_grids:
            raise UnservedBarGridError(grid, self._served_bar_grids)

    def get_wallet_positions(
        self, wallet: str, *, include_pre_activation: bool = False
    ) -> "WalletPositionsSnapshot | InformationalWalletPositions | None":
        """``wallet``'s positions OPENED OR CHANGED since this run's activation A, or ``None``.
        Copy only the wallet's new activity: what it already held at
        A is never a buy instruction.

        Default: the latest fresh snapshot with each row cut to its post-A part (a reduction
        comes off that part first and never goes below zero; a flip to the other side is new;
        rows with no post-A part are dropped; ``avg_entry_price`` is still the whole holding's).
        A is the run's: a backtest's window start (the parent start for a checkpoint child, so a
        resume keeps it), the holdings at A folded from the same staged fills; a paper engine's
        first read while it holds nothing claims A durably with the holdings at A, a restart
        reads it back. ``None`` when no snapshot is fresh, before A (a backtest decision before
        the window start; a paper engine until a COMPLETE fresh snapshot can be its baseline):
        a caller that gets ``None`` must buy nothing. Raises when the run installed no
        activation, never answering with the full holdings instead.

        ``include_pre_activation=True``: the FULL holdings, pre-A included, as
        ``InformationalWalletPositions`` (``informational`` is True). For context and
        reconciliation only: every quantity and price in it is opaque, and arithmetic on it or
        an order field holding it raises ``InformationalSizingError``. The guard covers those
        quantities and prices, not market choice: a strategy may still pick WHICH market to buy
        from an informational row at a weight derived elsewhere. ``None`` when no snapshot is
        fresh.

        Paper downtime is not excluded: a change made while the engine was stopped counts as
        post-A in this read, unlike the wallet-follow copier's downtime rule.

        Paper: only a snapshot read within ``VENUE_WALLET_POSITIONS_MAX_AGE_SECONDS`` of
        ``self.timestamp`` counts: a failed or stalled read ages the previous snapshot out.
        Backtest: the same shape, derived as of ``self.timestamp`` from the wallet's stored fills
        (a gap in that history fails the run). Backtest limits: only TRADE fills are folded, so a
        merge, split, redeem or transfer is invisible (a position redeemed on the venue stays
        held and ``redeemable`` after resolution; a merge leaves both legs held), and
        ``last_event_ts`` is the last fill time, not the API's ``last_event_at``. Raises in a run
        that installs no reader (an eval) and for a wallet the strategy did not declare in
        ``positions_wallets``.
        """
        if self._wallet_positions is None:
            raise CandidateContractViolationError(
                "this run produces no wallet positions snapshots (a paper engine or a backtest "
                "declaring 'positions_wallets' does)"
            )
        if type(include_pre_activation) is not bool:
            raise CandidateContractTypeError(
                "include_pre_activation must be a bool, got "
                f"{type(include_pre_activation).__name__}"
            )

        if include_pre_activation:
            full = self._wallet_positions(wallet, self.timestamp)
            return None if full is None else InformationalWalletPositions.of(full)
        if self._wallet_positions_activation is None:
            raise WalletPositionsActivationMissingError(wallet)
        baseline = self._wallet_positions_activation(wallet, self.timestamp)
        if baseline is None:
            return None
        snapshot = self._wallet_positions(wallet, self.timestamp)
        if snapshot is None:
            return None
        return activation_relative_snapshot(snapshot, baseline)

    def get_book_quote(self, instrument_id: str) -> BookQuote:
        """``instrument_id``'s current best bid, best ask, mid and venue timestamp.

        A quote, never a bar: a market that has not traded has no bars but can have a book. The
        answer is explicit: ``BookQuote.state`` is QUOTED for a two-sided book, ONE_SIDED when the
        venue's book has one side (that best price, ``mid`` None) and NO_QUOTE when it is empty or
        none has been received (and always in a backtest or eval, which have no recorded book:
        nothing is synthesised). ``is_quoted`` is true for QUOTED only. The quote is the live book
        when the strategy runs, not as of
        ``self.timestamp``; ``as_of`` is its venue time so the caller can judge its age. Paper
        pricing and sizing only until paper and backtest agree.
        """
        if self._book_quote is None:
            return BookQuote.no_quote()
        return self._book_quote(instrument_id)

    def _require_declared_field(self, instrument_id: str, name: str, shape: FieldReadShape) -> None:
        if self._declared_field_names is None or name in self._declared_field_names:
            return
        if (
            self._known_catalog_field_names is not None
            and name not in self._known_catalog_field_names
        ):
            self._record_skip(
                name,
                instrument_id,
                FieldCoverageReason.UNKNOWN_FIELD,
                "UnknownFieldError",
                shape,
            )
            raise UnknownFieldError(name, self._store.registered_field_names())
        self._record_skip(
            name,
            instrument_id,
            FieldCoverageReason.UNDECLARED_FIELD,
            "UnknownFieldError",
            shape,
        )
        raise UnknownFieldError(
            name,
            self._store.registered_field_names(),
            undeclared_catalog_field=self._known_catalog_field_names is not None,
        )

    def _handle_field_coverage_error(
        self, instrument_id: str, shape: FieldReadShape, exc: FieldCoverageError
    ) -> None:
        self._record_skip(
            exc.name,
            exc.instrument_id,
            FieldCoverageReason.ZERO_FIELD_COVERAGE,
            stored_class_name(exc),
            shape,
        )
        if (
            self._loaded_instrument_ids is not None
            and canonicalize_source_id_if_needed(instrument_id) not in self._loaded_instrument_ids
        ):
            raise InstrumentNotLoadedError(
                exc.name, instrument_id, self._reference_instrument_ids
            ) from exc

    def _share_basis_frequency(self) -> str:
        return share_basis_frequency(self.bar_grid.bar_frequency.value, self._served_bar_grids)

    def _read_aligned(self, instrument_id: str, name: str, lookback: int) -> list[float]:
        if self._share_basis_frequency() != self.bar_grid.bar_frequency.value:
            return self._store.read_aligned_on_daily_basis(
                instrument_id, name, lookback, self.bar_grid, asof=self.timestamp
            )
        return self._store.read_aligned(
            instrument_id, name, lookback, self.bar_grid, asof=self.timestamp
        )

    def _record_split_factor_skip_if_unknown(
        self, instrument_id: str, name: str, shape: FieldReadShape
    ) -> None:
        frequency = self._share_basis_frequency()
        if self._store.split_factor_unknown(instrument_id, name, self.timestamp, frequency):
            self._record_skip(
                name,
                instrument_id,
                FieldCoverageReason.SPLIT_FACTOR_UNKNOWN,
                "SplitFactorUnknown",
                shape,
            )

    def _guarded_read(
        self, instrument_id: str, name: str, shape: FieldReadShape, read: Callable[[], _T]
    ) -> _T:
        """Run ``read`` for a declared, registered field, recording every skip it raises."""
        self._require_declared_field(instrument_id, name, shape)
        try:
            result = read()
        except FieldCoverageError as exc:
            self._handle_field_coverage_error(instrument_id, shape, exc)
            raise
        except UnknownFieldError:
            self._record_skip(
                name, instrument_id, FieldCoverageReason.UNKNOWN_FIELD, "UnknownFieldError", shape
            )
            raise
        self._record_split_factor_skip_if_unknown(instrument_id, name, shape)
        return result

    def _guarded_read_or_none(
        self, instrument_id: str, name: str, shape: FieldReadShape, read: Callable[[], _T]
    ) -> _T | None:
        """Like :meth:`_guarded_read`, returning ``None`` on :class:`FieldCoverageError`.

        Still raises :class:`InstrumentNotLoadedError` when ``instrument_id`` was never loaded.
        """
        self._require_declared_field(instrument_id, name, shape)
        try:
            result = read()
        except FieldCoverageError as exc:
            self._handle_field_coverage_error(instrument_id, shape, exc)
            return None
        except UnknownFieldError:
            self._record_skip(
                name, instrument_id, FieldCoverageReason.UNKNOWN_FIELD, "UnknownFieldError", shape
            )
            raise
        self._record_split_factor_skip_if_unknown(instrument_id, name, shape)
        return result

    def _record_skip(
        self,
        field_name: str,
        instrument_id: str,
        reason: FieldCoverageReason,
        error_class: str,
        shape: FieldReadShape,
    ) -> None:
        self._coverage.record(
            self.timestamp, FieldSkip(field_name, instrument_id, reason, error_class, shape)
        )

    def get_field(self, instrument_id: str, name: str, lookback: int) -> list[float]:
        """Return exactly ``lookback`` grid-aligned floats for ``name``.

        The window is the trailing ``lookback`` points of ``self.bar_grid``
        ending at ``self.timestamp`` — real exchange sessions on a
        calendar-bound grid, elapsed-time steps on a continuous one. There is
        deliberately NO per-call grid parameter: a panel has exactly
        one grid, owned by the context, so a family cannot measure its features
        on a different grid than the one its evaluation label is measured on.

        Alignment follows the field's registered policy; leading slots before the
        first observation are NaN and never back-filled. As-of ``self.timestamp``.

        A daily stock read counts sessions, so more than one slot of it is refused in a
        universe that also holds another calendar (see :meth:`lookback_window`).
        """
        if lookback > 1:
            self.lookback_window(instrument_id, self.timestamp)
        shape = FieldReadShape(lookback=lookback, grid=self.bar_grid.bar_frequency.value)
        return self._guarded_read(
            instrument_id,
            name,
            shape,
            lambda: self._read_aligned(instrument_id, name, lookback),
        )

    def lookback_window(self, instrument_id: str, asof: datetime) -> tuple[BarGrid, datetime]:
        """:meth:`BarGrid.instrument_window`, refused when its slots would not line up.

        A session window and another calendar's window put different dates in the same slot, so
        a panel or basket built from them would compare different days.
        """
        grid, window_end = self.bar_grid.instrument_window(instrument_id, asof)
        if grid is not self.bar_grid:
            others = _calendars_of(self.universe.full_instruments) - {grid.market_calendar}
            if others:
                raise MixedCalendarLookbackError(
                    f"daily lookback of {instrument_id!r} counts {grid.market_calendar.value} "
                    f"sessions, but the universe also trades on "
                    f"{sorted(c.value for c in others)}: slot i would be a different date per "
                    "name. Use a one-calendar universe, or align get_raw_bar_field "
                    "observations by timestamp."
                )
        return grid, window_end

    def get_raw_field(
        self, instrument_id: str, name: str, window: int | None = None
    ) -> list[FieldObservation]:
        """Return native-cadence observations for ``name``, oldest-first.

        As-of ``self.timestamp``; ``window`` bounds the number of trailing
        observations returned (``None`` = all as-of observations).
        """
        off_basis = off_share_basis(name, self._share_basis_frequency())
        return self._guarded_read(
            instrument_id,
            name,
            FieldReadShape(window=window),
            lambda: (
                []
                if off_basis
                else self._store.read_raw(instrument_id, name, window, asof=self.timestamp)
            ),
        )

    def get_raw_bar_field(
        self, instrument_id: str, name: str, grid: str = DEFAULT_GRID, window: int | None = None
    ) -> list[FieldObservation]:
        """Return real native-cadence observations of a built-in BAR field.

        The cadence-aware RAW view of ``name`` at the explicit ``grid`` cadence,
        oldest-first, as-of ``self.timestamp``. NO grid projection, NO forward-fill:
        an interior gap (a period with no sealed bar) drops out as a genuinely
        SHORTER list rather than a stale duplicate of the prior bar's value — unlike
        :meth:`get_field`, whose FFILL alignment makes an interior gap read as a
        finite (non-NaN) duplicate and so blinds any "sufficient real history" gate
        to it. Scoped to built-in BAR fields
        (``close``/``high``/``low``/``open``/``volume``/``trade_count``); external
        fields use :meth:`get_raw_field`. ``window`` bounds the number of trailing
        observations returned (``None`` = all as-of observations).

        ``grid`` stays a per-call frequency string here, unlike :meth:`get_field`:
        this view applies no grid projection at all, so its ``grid``
        selects which bar-shard CADENCE to read and never participates in window
        arithmetic. It is not a panel grid, which is why a multi-cadence
        consumer reading bars at distinct cadences through one context reads raw
        rather than aligned.
        """
        self._require_served_grid(grid)
        return self._guarded_read(
            instrument_id,
            name,
            FieldReadShape(window=window, grid=grid),
            lambda: self._store.read_raw_bars(
                instrument_id, name, window, grid, asof=self.timestamp
            ),
        )

    def get_raw_bar_field_or_empty(
        self, instrument_id: str, name: str, grid: str = DEFAULT_GRID, window: int | None = None
    ) -> list[FieldObservation]:
        """Like :meth:`get_raw_bar_field`, but returns ``[]`` instead of raising.

        ``[]`` means only "this instrument has no bars yet on a grid the run serves". A ``grid``
        the run does not serve raises ``UnservedBarGridError``, exactly as in the strict read.

        Sanctioned ONLY for a cross-sectional strategy's per-instrument scoring
        loop (and a per-game loop over games that tip off at different times, so a
        not-yet-started game legitimately has no bar), where a registered
        BAR field with genuinely zero bars-so-far for
        one instrument is the extreme (zero) end of the SAME "insufficient real
        history" signal these strategies already skip on (``len(obs) <
        window``) — not a new decision path. Every other caller (`get_field`,
        `get_raw_field`, and any `get_raw_bar_field` call that does not
        explicitly opt into this variant) still raises. ``FieldStore``'s
        fail-loud contract for a genuine data gap is untouched — this only ever
        catches the specific "this instrument has zero bars in the engine's own
        live cache as of this tick" case, which cannot arise for a genuinely
        missing/corrupt shard because the executor's pre-flight coverage check
        already rejected that before the engine was constructed.
        """
        self._require_served_grid(grid)
        try:
            return self._store.read_raw_bars(instrument_id, name, window, grid, asof=self.timestamp)
        except FieldCoverageError as exc:
            self._record_skip(
                exc.name,
                exc.instrument_id,
                FieldCoverageReason.ZERO_FIELD_COVERAGE,
                stored_class_name(exc),
                FieldReadShape(window=window, grid=grid),
            )
            return []

    def record_partial_field_coverage_skip(
        self,
        *,
        field_name: str,
        instrument_id: str,
        lookback: int | None = None,
        window: int | None = None,
        grid: str | None = None,
    ) -> None:
        self._record_skip(
            field_name,
            instrument_id,
            FieldCoverageReason.PARTIAL_FIELD_COVERAGE_SKIP,
            "FieldCoverageError",
            FieldReadShape(lookback=lookback, window=window, grid=grid),
        )

    def field_coverage_events(self) -> list[FieldCoverageEvent]:
        return self._coverage.events()

    def field_coverage_event_count(self) -> int:
        return self._coverage.event_count()

    def field_coverage_tally(self) -> Mapping[tuple[str, str, str], int]:
        """Exact skip counts by (instrument_id, field_name, reason); the live mapping, no copy."""
        return self._coverage.tally()

    def field_coverage_reason_counts(self) -> dict[str, int]:
        return self._coverage.reason_counts()


# Module functions, not methods: user code is handed a ``DataContext`` and can import neither, so
# it cannot see an instrument set that differs between an evaluation and a backtest.
def active_covered(ctx: DataContext, name: str, lookback: int) -> Iterator[str]:
    """``ctx.universe.active()`` less instruments already known to have no full ``name`` window.

    Each one left out is recorded as the partial-coverage skip that reading it and finding NaN
    would record, in universe order with the caller's own reads and skips.
    """
    active = ctx.universe.active_instruments
    declared = ctx._declared_field_names
    positions = (
        None
        if ctx._covered_positions is None or (declared is not None and name not in declared)
        else ctx._covered_positions(name)
    )
    if positions is None:
        yield from active
        return
    skip = FieldSkip(
        name,
        "",
        FieldCoverageReason.PARTIAL_FIELD_COVERAGE_SKIP,
        "FieldCoverageError",
        FieldReadShape(lookback=lookback, grid=ctx.bar_grid.bar_frequency.value),
    )
    start = 0
    for position in positions:
        ctx._coverage.record_run(SkipRun(ctx.timestamp, skip, active[start:position]))
        yield active[position]
        start = position + 1
    ctx._coverage.record_run(SkipRun(ctx.timestamp, skip, active[start:]))


def sampled_coverage_runs(ctx: DataContext) -> Sequence[SkipRun]:
    """The context's sampled skips, unrendered (see ``FieldCoverageLog.sampled_runs``)."""
    return ctx._coverage.sampled_runs()


def read_field_or_none(
    ctx: DataContext, instrument_id: str, name: str, lookback: int
) -> list[float] | None:
    """Internal non-raising twin of :meth:`DataContext.get_field` for covered-only callers.

    Records the coverage skip on :class:`FieldCoverageError` for loaded instruments and returns
    ``None``. ``InstrumentNotLoadedError``, ``UnknownFieldError``, and
    ``MixedCalendarLookbackError`` still propagate.
    """
    if lookback > 1:
        ctx.lookback_window(instrument_id, ctx.timestamp)
    shape = FieldReadShape(lookback=lookback, grid=ctx.bar_grid.bar_frequency.value)
    return ctx._guarded_read_or_none(
        instrument_id,
        name,
        shape,
        lambda: ctx._read_aligned(instrument_id, name, lookback),
    )


def read_raw_field_or_empty(
    ctx: DataContext, instrument_id: str, name: str, window: int | None = None
) -> list[FieldObservation]:
    """Internal non-raising twin of :meth:`DataContext.get_raw_field`."""
    off_basis = off_share_basis(name, ctx._share_basis_frequency())
    result = ctx._guarded_read_or_none(
        instrument_id,
        name,
        FieldReadShape(window=window),
        lambda: (
            []
            if off_basis
            else ctx._store.read_raw(instrument_id, name, window, asof=ctx.timestamp)
        ),
    )
    return [] if result is None else result


def read_raw_bar_field_or_empty(
    ctx: DataContext,
    instrument_id: str,
    name: str,
    grid: str = DEFAULT_GRID,
    window: int | None = None,
) -> list[FieldObservation]:
    """Internal non-raising twin of :meth:`DataContext.get_raw_bar_field`."""
    ctx._require_served_grid(grid)
    result = ctx._guarded_read_or_none(
        instrument_id,
        name,
        FieldReadShape(window=window, grid=grid),
        lambda: ctx._store.read_raw_bars(instrument_id, name, window, grid, asof=ctx.timestamp),
    )
    return [] if result is None else result

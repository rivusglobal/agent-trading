"""TradingEngine methods moved verbatim from ``trading_engine.py``: universe_fields."""

import logging
import uuid
from collections.abc import Iterable
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    runtime_checkable,
)

from rivus.core.backtesting.market_context import (
    resolve_prediction_contract_active,
)
from rivus.core.contracts.errors import CandidateContractTypeError, CandidateContractViolationError
from rivus.core.contracts.signal import CancelSide, Signal, SignalOrderType, SignalType
from rivus.core.contracts.target_weight_domain import (
    STRUCTURAL_TARGET_WEIGHT_DOMAIN,
    is_target_weight_admitted,
)
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.fields.contract_terms import ContractTerms
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.fields.field.series_writer import (
    FieldObservationBuffer,
    FlushResult,
)
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.source_registry import known_external_field_names
from rivus.core.market_data.fields.instrument_meta import InstrumentMeta
from rivus.core.market_data.fields.types import ResolvedUniverse
from rivus.core.market_data.trading_calendar import (
    MarketCalendar,
)
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.strategies.pipeline.order_type import OrderType
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.constant import (
    EVENT_RESOLUTION_STORE_RECHECK,
    OVERSIZED_INTENT_REASON,
    SNAPSHOT_MIN_INTERVAL,
)
from rivus.core.trading.engine.contract.terms_adapter import contract_terms_from_spec
from rivus.core.trading.engine.field.health_check import FieldHealthScope, check_field_health
from rivus.core.trading.engine.field.pit_exclusions_file import read_pit_exclusions_from_env
from rivus.core.trading.engine.field_store import build_engine_field_store
from rivus.core.trading.engine.read.storage_read_errors_hook import require_storage_read_errors
from rivus.core.trading.engine.settlement import (
    _corrupt_resolution_errors,
)
from rivus.core.trading.engine.sharpe_annualization import (
    instrument_calendar,
)
from rivus.core.trading.engine.trading_engine_state import TradingEngineState

if TYPE_CHECKING:
    from rivus.core.market_data.fields.data_context import DataContext
    from rivus.core.market_data.fields.field.store import FieldStore
    from rivus.core.market_data.fields.ingestion.wallet.positions_baseline import (
        WalletPositionsBaseline,
    )
    from rivus.core.market_data.fields.instrument_meta import InstrumentMeta
    from rivus.core.market_data.fields.types import ResolvedUniverse
    from rivus.core.trading.engine.field.types import FieldHealth

logger = logging.getLogger(__name__)


@runtime_checkable
class _RankingStrategy(Protocol):
    def get_last_rebalance_rankings(self) -> Dict[str, float]: ...


class EngineUniverseFields(TradingEngineState):
    def _ensure_field_store(self) -> "FieldStore":
        """Lazily build and cache the engine-owned :class:`FieldStore`.

        Built-in BAR fields are served in place from the live in-memory ``_historical_bars``,
        so a field read reflects the bars the engine has sealed so far — no disk round-trip,
        no lookahead. Gamestate EVENT fields are appended by the paper engine through
        :meth:`append_field_observation`. The on-disk root is removed on
        :meth:`stop`. Import is function-local (fields→features→engine cycle).
        """
        if self._field_store is not None:
            return self._field_store

        store, root = build_engine_field_store(
            self._historical_bars,
            effective_fields=self._effective_fields or {},
            inline_live_field_names=self._inline_live_field_names,
            observation_buffer=FieldObservationBuffer(),
        )
        if self._field_store_seed is not None:
            self._field_store_seed(store)
        self._field_store = store
        self._field_store_root = root
        logger.info(
            "engine_field_store_initialized",
            extra={"root": str(root)},
        )
        return self._field_store

    @property
    def field_store(self) -> "FieldStore":
        """The engine-owned :class:`FieldStore` (built lazily on first access)."""
        return self._ensure_field_store()

    def append_field_observation(
        self, instrument_id: str, field_name: str, observation: "object"
    ) -> None:
        """Append one EVENT-field observation into the engine-owned store.

        The single write seam for non-bar fields (e.g. NBA gamestate), called by
        the paper engine at event arrival. Built-in BAR fields are NOT appended
        here — the store rejects that loudly; they are served from the in-memory
        bars. ``observation`` is a
        :class:`~rivus.core.market_data.fields.field.types.FieldObservation`
        (typed at the call site; kept ``object`` here so the engine module never
        eager-imports the fields package).
        """

        if not isinstance(observation, FieldObservation):
            raise TypeError(
                "append_field_observation requires a FieldObservation, got "
                f"{type(observation).__name__}"
            )
        self._ensure_field_store().append(instrument_id, field_name, observation)

    def flush_field_observations(
        self,
        *,
        field_name: str | None = None,
        root: Path | None = None,
    ) -> FlushResult:
        """Flush buffered field observations to parquet in one atomic write per file.

        Returns an empty :class:`FlushResult` with zero disk I/O when no store
        exists yet or no pending observations match the scope.
        """
        if self._field_store is None:
            return FlushResult(flushed_paths=(), rows_written=0)
        return self._field_store.flush_observations(field_name=field_name, root=root)

    def reload_static(self) -> None:
        """Reconnect hook: re-verify the declared external fields.

        Nothing is reloaded: the engine's :class:`FieldStore` reads the parquet on
        every call and ingestion replaces whole files atomically, so a file replaced
        on this engine's filesystem is already what the next read returns. This
        re-evaluates the start gate's freshness check against those files and
        records the verdict as :attr:`field_health` (published on the run record).
        It never stops the engine and touches no order path.
        Runs after gap reconciliation on reconnect.
        Long runs with no reconnect are covered by the hourly
        ``UnifiedRealtimeEngine.field_health``.
        """
        self.verify_declared_fields(datetime.now(timezone.utc).date())

    def verify_declared_fields(self, today_utc: date) -> "FieldHealth | None":
        """Evaluate and record :attr:`field_health` for the declared external fields."""

        static_fields = (
            {
                name: defn
                for name, defn in self._effective_fields.items()
                if name not in self._inline_live_field_names
            }
            if self._effective_fields
            else {}
        )
        if not static_fields:
            self._field_health = None
        else:
            pit_exclusions = read_pit_exclusions_from_env()
            static_scopes = tuple(
                (name, scoped)
                for name, scoped in self._field_health_instruments_by_field
                if name not in self._inline_live_field_names
            )
            health_scope: tuple[str, ...] | FieldHealthScope = (
                FieldHealthScope(
                    instruments=self._field_health_instruments,
                    instruments_by_field=static_scopes,
                )
                if static_scopes
                else self._field_health_instruments
            )
            self._field_health = check_field_health(
                self._ensure_field_store(),
                static_fields,
                health_scope,
                today_utc,
                pit_exclusions=pit_exclusions or None,
            )
        return self._field_health

    @property
    def field_health(self) -> "FieldHealth | None":
        """Latest declared-field verdict from :meth:`verify_declared_fields`."""
        return self._field_health

    def _build_universe_specs_snapshot(self) -> Dict[str, PredictionContractSpec]:
        """Take one lock-consistent snapshot of the prediction-contract specs."""
        with self._contract_specs_lock:
            return dict(self._contract_specs)

    def _resolve_universe_once(self) -> Dict[str, PredictionContractSpec]:
        """Return the resolve-once contract-spec snapshot for the universe path.

        Specs change only on rollover (``replace_contract_specs``) or checkpoint restore, so one
        snapshot invalidated there is faithful. The check-then-act is under ``_contract_specs_lock``
        (reentrant): rollover runs on a background thread in paper/live, and an unlocked rebuild
        could overwrite its invalidation with a stale snapshot until the next rollover.
        """
        with self._contract_specs_lock:
            snapshot = self._resolved_universe_specs
            if snapshot is None:
                snapshot = self._build_universe_specs_snapshot()
                self._resolved_universe_specs = snapshot
            return snapshot

    def _resolve_universe_terms_once(self) -> Dict[str, ContractTerms]:
        """Return the resolve-once ``ContractTerms`` projection of the specs.

        Memoized alongside
        :meth:`_resolve_universe_once`'s own snapshot and invalidated at the
        SAME two boundaries (checkpoint restore, ``replace_contract_specs``) — no
        third invalidation site. Built lazily off the specs snapshot and
        cached; a spec that fails to project raises immediately rather than
        being silently dropped (a wiring regression must not look like "no
        active contract" -- see ``contract_terms_from_spec``).
        """
        with self._contract_specs_lock:
            terms = self._resolved_universe_contract_terms
            if terms is None:
                specs = self._resolve_universe_once()
                terms = {inst: contract_terms_from_spec(spec) for inst, spec in specs.items()}
                self._resolved_universe_contract_terms = terms
            return terms

    def _resolve_universe_spec_metas_once(self) -> Dict[str, "InstrumentMeta"]:
        """Return the resolve-once ``InstrumentMeta`` projection of the specs.

        Memoized alongside :meth:`_resolve_universe_once` /
        :meth:`_resolve_universe_terms_once` and invalidated at the SAME two
        boundaries (checkpoint restore, ``replace_contract_specs``) — no third
        invalidation site. Without the memo a rolling-contract catalog pays O(len(specs)) allocation
        on every tick. Dict key order matches ``contract_specs``.
        """

        with self._contract_specs_lock:
            metas = self._resolved_universe_spec_metas
            if metas is None:
                specs = self._resolve_universe_once()
                terms = self._resolve_universe_terms_once()
                # terms is built 1:1 from specs under this same held lock
                # (both resolve-once calls below re-derive from the current
                # snapshot when cold), so inst in specs guarantees inst in
                # terms — index directly rather than a defensive .get().
                metas = {
                    inst: InstrumentMeta(instrument_id=inst, contract=terms[inst]) for inst in specs
                }
                self._resolved_universe_spec_metas = metas
            return metas

    def _engine_universe(self, timestamp: datetime) -> "ResolvedUniverse":
        """Build a :class:`ResolvedUniverse` from the engine's known instruments: those with bars
        plus ``contract_specs`` keys, minus reference instruments (as
        ``MarketContext.full_instruments``). ``active_instruments`` applies
        ``resolve_prediction_contract_active`` at ``timestamp`` (a resolved NBA moneyline leaves it
        at resolution but stays in ``full_instruments``). No catalog resolution in the tick loop.

        Spec-derived ids and ``InstrumentMeta`` are resolve-once (rebuilding them per tick was
        O(len(specs)**2) and dominated long runs); membership still follows live
        ``_historical_bars``. Both resolve-once reads are taken under ONE held lock so a concurrent
        rollover cannot pair a stale snapshot with new metas.
        """

        with self._contract_specs_lock:
            contract_specs = self._resolve_universe_once()
            spec_metas = self._resolve_universe_spec_metas_once()
            game_specs = dict(self._nba_game_specs) if self._nba_game_specs else {}

        has_membership = self._config.universe_membership is not None
        has_untradable_spans = bool(self._config.untradable_spans)
        is_static = (
            not contract_specs
            and not game_specs
            and not has_membership
            and not has_untradable_spans
        )
        if is_static:
            cached_static = self._static_universe_cache
            if cached_static is not None and cached_static[0] == self._instrument_universe_version:
                return cached_static[1]

        reference_ids = self._reference_instrument_ids
        plain_metas = self._plain_instrument_metas

        ids: List[str] = []
        metas: Dict[str, InstrumentMeta] = {}
        for inst in self._historical_bars:
            if inst in reference_ids:
                continue
            ids.append(inst)
            cached_meta = spec_metas.get(inst)
            if cached_meta is not None:
                metas[inst] = cached_meta
            else:
                plain_meta = plain_metas.get(inst)
                if plain_meta is None:
                    plain_meta = InstrumentMeta(instrument_id=inst, contract=None)
                    plain_metas[inst] = plain_meta
                metas[inst] = plain_meta
        for inst, meta in spec_metas.items():
            if inst in metas or inst in reference_ids:
                continue
            ids.append(inst)
            metas[inst] = meta

        if is_static:
            full_tuple = tuple(ids)
            resolved = ResolvedUniverse(
                full_instruments=full_tuple,
                active_instruments=full_tuple,
                metas=metas,
            )
            self._static_universe_cache = (self._instrument_universe_version, resolved)
            return resolved

        active_ids = [
            inst
            for inst in ids
            if (not has_membership or not self._outside_index(inst))
            and (not has_untradable_spans or not self._without_bars(inst))
            and resolve_prediction_contract_active(
                contract_specs.get(inst) or game_specs.get(inst), timestamp
            )
            and not self._nba_game_resolved(inst, game_specs.get(inst), timestamp)
        ]
        return ResolvedUniverse(
            full_instruments=tuple(ids),
            active_instruments=tuple(active_ids),
            metas=metas,
        )

    def _nba_game_resolved(
        self, instrument_id: str, spec: Optional[PredictionContractSpec], timestamp: datetime
    ) -> bool:
        """True once a registered NBA game's stored venue resolution is at or before ``timestamp``.

        Realtime registers a nominal ``expiry`` (game date + 2 days), so without this
        a resolved game stays tradable and a re-entry would settle instantly at the
        payout; the backtest drops it at ``resolved_at``. Store read only (no network),
        cached once found and re-read at most once per ``EVENT_RESOLUTION_STORE_RECHECK``.

        Shares ``_event_resolution_absent_checked_at`` with the settlement sweep, so a
        universe miss can delay the sweep of a held position by at most
        ``EVENT_RESOLUTION_STORE_RECHECK``. A resolution already read stays known while
        a recheck is throttled or a re-read fails, and a storage fault is never cached
        as a backtest miss (a backtest miss is permanent, see ``_absence_cached``).
        """
        if spec is None:
            return False
        cached = self._found_resolutions.get((spec.venue, spec.condition_id))
        known_resolved = cached is not None and cached[0].resolved_at <= timestamp
        if self._absence_cached(instrument_id, timestamp):
            return known_resolved
        retry_at = self._resolution_read_retry_at.get(instrument_id)
        if retry_at is not None and timestamp < retry_at:
            return known_resolved
        try:
            resolution = self._venue_resolution_for(spec, timestamp)
        except require_storage_read_errors() as exc:
            logger.warning(
                "nba_game_resolution_store_read_failed",
                extra={"instrument_id": instrument_id, "error": str(exc)},
            )
            self._resolution_read_retry_at[instrument_id] = (
                timestamp + EVENT_RESOLUTION_STORE_RECHECK
            )
            return known_resolved
        except _corrupt_resolution_errors() as exc:
            # SO-13: one unreadable record never ends the run from the universe check. It
            # is counted (``_venue_resolution_for``), retried one recheck later, and a held
            # position is still named or quarantined by the settlement paths.
            logger.warning(
                "nba_game_resolution_unreadable",
                extra={"instrument_id": instrument_id, "error_type": exc.code},
            )
            self._resolution_read_retry_at[instrument_id] = (
                timestamp + EVENT_RESOLUTION_STORE_RECHECK
            )
            return known_resolved
        self._resolution_read_retry_at.pop(instrument_id, None)
        if resolution is None:
            self._event_resolution_absent_checked_at[instrument_id] = timestamp
            return known_resolved
        return resolution.resolved_at <= timestamp

    def _intents_to_signals(self, intents: "Sequence[object]", timestamp: datetime) -> List[Signal]:
        """Translate pipeline ``TradingIntent``s into engine ``Signal``s (the one boundary adapter;
        sizing/pricing/fill after this is the same for both contracts).

        An intent becomes ``TARGET_WEIGHT`` with its order type and limit/stop price carried across,
        ``confidence`` 1.0, signed weight keeping direction. With ``target_quantity`` it becomes
        ``TARGET_QUANTITY`` of exactly those shares (never re-priced from the weight); its id goes
        to ``_exact_share_signal_ids``, so reductions skip the no-trade band and min-notional and
        are never widened by the venue minimum.

        Raises:
            CandidateContractViolationError: ``|target_weight| > 1`` on an engine with no
                ``on_intent_rejected`` (backtest, eval: re-authoring can fix it, so the blame
                is carried as a type). Never transformed.

        With ``on_intent_rejected`` (paper, live) that intent is refused and reported
        instead, and the step's other signals may only reduce or close what is held
        (``_reduce_only_signal_ids``): a partly refused book must not open new risk.

        The import is function-local (fields -> features -> engine cycle).
        """

        # Translation table: pipeline OrderType -> engine SignalOrderType.
        # CANCEL intents are FLAT with zero weight (TradingIntent.__post_init__),
        # so the Signal's value is Decimal("0") with no special-casing here.
        intent_order_type_to_signal = {
            OrderType.MARKET: SignalOrderType.MARKET,
            OrderType.LIMIT: SignalOrderType.LIMIT,
            OrderType.STOP: SignalOrderType.STOP,
            OrderType.CANCEL: SignalOrderType.CANCEL,
        }

        if issubclass(type(intents), (str, bytes)) or not issubclass(type(intents), Iterable):
            raise CandidateContractTypeError(
                "Pipeline strategy.target_intents must return a list of TradingIntent "
                f"objects, got {type(intents).__name__}"
            )
        signals: List[Signal] = []
        rejected = False
        self._exact_share_signal_ids = set()
        self._reduce_only_signal_ids = set()
        cancel_side_map = {
            Side.LONG: CancelSide.BUY,
            Side.SHORT: CancelSide.SELL,
        }
        for index, intent in enumerate(intents):
            if not isinstance(intent, TradingIntent):
                raise CandidateContractTypeError(
                    "Pipeline strategy.target_intents must return TradingIntent "
                    f"objects, got {type(intent).__name__}"
                )
            if not is_target_weight_admitted(STRUCTURAL_TARGET_WEIGHT_DOMAIN, intent.target_weight):
                self._refuse_oversized_intent(intent.instrument_id, intent.target_weight)
                rejected = True
                continue
            signal_cancel_side = (
                None if intent.cancel_side is None else cancel_side_map[intent.cancel_side]
            )
            signals.append(
                Signal(
                    signal_id=f"intent-{index}-{uuid.uuid4().hex[:8]}",
                    strategy_id=type(self._strategy).__name__,
                    instrument_id=intent.instrument_id,
                    timestamp=timestamp,
                    signal_type=(
                        SignalType.TARGET_WEIGHT
                        if intent.target_quantity is None
                        else SignalType.TARGET_QUANTITY
                    ),
                    value=(
                        intent.target_weight
                        if intent.target_quantity is None
                        else intent.target_quantity
                    ),
                    confidence=1.0,
                    reason=intent.reason,
                    order_type=intent_order_type_to_signal[intent.order_type],
                    limit_price=intent.limit_price,
                    stop_price=intent.stop_price,
                    entries_only=(
                        intent.order_type is OrderType.CANCEL and intent.cancel_side is None
                    ),
                    valid_for=intent.valid_for,
                    post_only=intent.post_only,
                    cancel_side=signal_cancel_side,
                )
            )
            if intent.target_quantity is not None:
                self._exact_share_signal_ids.add(signals[-1].signal_id)
        if rejected:
            self._reduce_only_signal_ids = {signal.signal_id for signal in signals}
        return signals

    def _refuse_oversized_intent(self, instrument_id: str, weight: Decimal) -> None:
        """Report one intent above the structural bound, or raise where nothing can
        report it. Logged once per instrument: strategies restate it every step."""
        if self._on_intent_rejected is None:
            raise CandidateContractViolationError(
                "TradingIntent.target_weight is outside the structural admission bound: "
                f"strategy_id={type(self._strategy).__name__!r} "
                f"instrument_id={instrument_id!r} weight={weight!r} "
                f"bound=|weight|<={STRUCTURAL_TARGET_WEIGHT_DOMAIN.max_abs_weight!r}"
            )
        if instrument_id != self._last_rejected_instrument_id:
            self._last_rejected_instrument_id = instrument_id
            logger.warning(
                "order_rejected_above_account_equity",
                extra={"instrument_id": instrument_id, "target_weight": str(weight)},
            )
        self._on_intent_rejected(instrument_id, OVERSIZED_INTENT_REASON)

    def _build_data_context(self, timestamp: datetime) -> "DataContext":
        """Build the phase-4 :class:`DataContext` at ``timestamp`` (no lookahead).

        The sibling of :meth:`_build_market_context` for pipeline ``Strategy``
        code. Binds the engine clock, the engine universe, and the engine-owned
        store into a read-only capability whose as-of cut is ``timestamp`` (applied
        inside the store — strategy code has no lookahead parameter).
        """

        # CONTINUOUS is the engine's decision clock. A daily lookback on an exchange-calendar
        # instrument still counts sessions (BarGrid.instrument_window, applied in the store).
        bar_grid = self._primary_bar_grid
        if bar_grid is None:
            bar_grid = BarGrid(Frequency(self._config.primary_frequency), MarketCalendar.CONTINUOUS)
            self._primary_bar_grid = bar_grid
        store = self._ensure_field_store()
        cached_declared = self._declared_field_names_cache
        if cached_declared is not None and cached_declared[0] is store:
            declared_field_names = cached_declared[1]
        else:
            declared_field_names = frozenset(store.registered_field_names())
            self._declared_field_names_cache = (store, declared_field_names)
        known_catalog_field_names = self._known_catalog_field_names
        if known_catalog_field_names is None:
            known_catalog_field_names = known_external_field_names()
            self._known_catalog_field_names = known_catalog_field_names
        return DataContext(
            timestamp=timestamp,
            universe=self._engine_universe(timestamp),
            _store=store,
            bar_grid=bar_grid,
            _declared_field_names=declared_field_names,
            _known_catalog_field_names=known_catalog_field_names,
            _served_bar_grids=frozenset(self._config.frequencies),
            _wallet_positions=self._wallet_positions,
            _wallet_positions_activation=self._bound_wallet_positions_activation(),
            _book_quote=self._book_quote,
        )

    def _bound_wallet_positions_activation(
        self,
    ) -> Callable[[str, datetime], "WalletPositionsBaseline | None"] | None:
        """The positions activation with ``may_claim`` bound PER WALLET.

        A wallet may claim its A while this engine holds nothing in any market of that wallet's
        current snapshot. A position copied from another wallet never blocks it, so one late wallet
        cannot stop the engine; a wallet that may not claim is skipped loudly or refused by the
        activation itself, which gets what the engine holds.
        """
        reader = self._wallet_positions_activation
        if reader is None:
            return None

        def activation(wallet: str, at: datetime) -> "WalletPositionsBaseline | None":
            held = {
                instrument_id
                for instrument_id, p in self._tracker.portfolio.positions.items()
                if p.quantity != 0
            }
            may_claim = True
            if held:
                snapshots = self._wallet_positions
                snapshot = None if snapshots is None else snapshots(wallet, at)
                if snapshot is not None:
                    may_claim = not any(row.instrument_id in held for row in snapshot.rows)
            return reader(wallet, at, may_claim, frozenset(held))

        return activation

    def _strategy_rebalance_rankings(self) -> Dict[str, float]:
        """Return the strategy's last rebalance rankings, or an empty mapping.

        ``get_last_rebalance_rankings`` is an optional strategy method that neither strategy
        contract declares.
        """
        if not isinstance(self._strategy, _RankingStrategy):
            return {}
        return self._strategy.get_last_rebalance_rankings()

    def _note_universe_calendars(self) -> None:
        """Add the current trading universe's venue calendars (Sharpe annualization)."""
        if self._universe_calendars_version == self._instrument_universe_version:
            return
        self._universe_calendars.update(
            instrument_calendar(i) for i in self._cached_full_instruments()
        )
        self._universe_calendars_version = self._instrument_universe_version

    def _note_snapshot_for_sharpe(self, timestamp: datetime) -> None:
        """Count a recorded snapshot toward the Sharpe annualization inputs.

        Mirrors ``EngineResult.trading_snapshots``: warmup snapshots before
        ``start_trading_date`` do not count. A session day is the snapshot's UTC
        date -- XNYS and XSHG regular sessions each fall inside one UTC date.
        """
        self._note_universe_calendars()
        start = self._config.start_trading_date
        if start is not None and timestamp < start:
            return
        self._trading_snapshots += 1
        if timestamp.date() != self._last_trading_snapshot_day:
            self._trading_session_days += 1
            self._last_trading_snapshot_day = timestamp.date()

    def _should_snapshot(self, timestamp: datetime) -> bool:
        """Check if we should record portfolio state."""
        if self._last_snapshot_time is None:
            return True
        return (timestamp - self._last_snapshot_time) >= SNAPSHOT_MIN_INTERVAL

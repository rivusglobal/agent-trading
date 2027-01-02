"""
Rivus Trading System Configuration

Defines the RivusConfig dataclass for configuring a run across backtest, paper
and live trading modes.

Supports loading from JSON files and programmatic construction with
validation of required fields.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Final,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Union,
)

from rivus.core.contracts.backtest_result_metadata import (
    BacktestResultMetadata,
    backtest_result_metadata_from_dict,
)
from rivus.core.contracts.constant import (
    DEFAULT_MARKET_FRAME_WATCHDOG_SECONDS,
    EXECUTION_POLICIES,
    VENUE_DECLARATION_POLICY,
    FeedId,
)
from rivus.core.contracts.exchange import (
    declares_game_market,
    is_schedule_driven,
    valid_exchanges,
)
from rivus.core.contracts.execution_mode import ExecutionMode
from rivus.core.contracts.execution_venue import (
    stamp_consistency_error,
)
from rivus.core.contracts.feed_delays import (
    check_feed_delay_seconds,
    feed_delays_from_dict,
    feed_delays_to_dict,
)
from rivus.core.contracts.oos_keys import WindowField
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.contracts.venue.ticker import venue_symbol
from rivus.core.infra.config.errors import ConfigValidationError
from rivus.core.infra.config.fields import (
    ENGINE_CONFIG_ENVELOPE_KEYS,
    KNOWN_CONFIG_FIELDS,
    LIMIT_RETREAT_ONLY_FIELDS,
    PERSISTED_KEY_ATTRIBUTES,
    RECOGNISED_REFUSED_CONFIG_KEYS,
    RETIRED_CONFIG_FIELDS,
)
from rivus.core.infra.config.value_text import (
    bar_frequency_text,
    closed_list_text,
    closed_set_text,
    id_text,
    ids_text,
    redact,
    timestamp_text,
    unknown_keys_text,
    withheld_text,
)
from rivus.core.infra.storage.block_field import MAX_STORED_DECIMAL_DIGITS, finite_decimal
from rivus.core.infra.wire_adapter import (
    JsonMapping,
    JsonObject,
    is_bool,
    is_dict,
    is_list,
    is_mapping,
    is_str,
)
from rivus.core.market_data.backtest_exchange import (
    PREFIX_ROUTED_EXCHANGE,
    all_instruments_prefix_routable,
    family_exchange,
    infer_backtest_exchange,
)
from rivus.core.market_data.bar_stream.bar.types import BarSource
from rivus.core.market_data.bars.sources.us_equity_bar_source import us_equity_instrument_prefixes
from rivus.core.market_data.catalog.errors import NoAvailableDataClientError
from rivus.core.market_data.catalog.index_membership import MembershipSchedule
from rivus.core.market_data.fields.ingestion.wallet.positions_declaration import (
    follows_positions_universe,
)
from rivus.core.market_data.hooks.fetch_id_resolver_hook import require_fetch_id_resolver
from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.market_data.ref import universe_if_declared
from rivus.core.prediction_markets.constant import (
    BAR_DATA_SOURCE_CLOB_BASELINE,
    VALID_BAR_DATA_SOURCES,
)
from rivus.core.prediction_markets.discovery.universe_filter_kind import (
    PredictionUniverseKind,
    asset_class_for_filter,
    declared_kind,
    is_game_market_filter,
)
from rivus.core.prediction_markets.game_market.filter import (
    parse_game_market_league,
    parse_game_market_types,
)
from rivus.core.prediction_markets.game_market.game_slug_league import (
    game_slug,
    is_line_market_slug,
)
from rivus.core.prediction_markets.game_market.nba_feed_game_types import (
    NbaFeedGameTypesError,
    nba_feed_game_types_from_params,
)
from rivus.core.prediction_markets.game_market.types import GameMarketType
from rivus.core.prediction_markets.instrument_convention import (
    is_family_head_instrument,
    is_family_instrument,
    is_game_state_instrument,
    is_refused_instrument,
)
from rivus.core.research.features.signal_definition import SignalDefinition
from rivus.core.trading.engine.config import VALID_FREQUENCIES, VALID_MARKET_RULE_POLICIES
from rivus.core.trading.engine.constant import DEFAULT_FILL_TIMEOUT_SECONDS
from rivus.core.trading.engine.fee.model import FeeModelConfig, FeeModelKind, fee_model_from_dict
from rivus.core.trading.engine.fill.allowance import (
    validate_participation_rate,
    venue_routed_participation_refusal,
)
from rivus.core.trading.engine.fill.modelling import (
    normalize_fee_model_by_prefix,
    normalize_max_participation_rate_by_prefix,
    normalize_slippage_bps_by_prefix,
    validate_prefix_key,
)
from rivus.core.trading.engine.fill.types import FillVolumeBasis, LimitFillPolicy
from rivus.core.trading.engine.market.price_domain import PriceDomain, price_domain_from_dict
from rivus.core.trading.engine.orders.stop_types import StopFillModel
from rivus.core.trading.engine.orders.types import OrderSizingMark, PartialRemainderPolicy
from rivus.core.trading.engine.perp_funding import is_unsupported_funding_perp
from rivus.core.trading.engine.risk.pre_trade_limits import (
    PreTradeLimits,
    default_pre_trade_limits,
    live_limits_ceiling_refusal,
    pre_trade_limits_from_dict,
)
from rivus.core.trading.engine.venue.order_rules import (
    VenueOrderRules,
    venue_order_rules_from_dict,
)
from rivus.core.trading.execution.market_rule_policy_resolution import STAMPED_SOURCES
from rivus.core.trading.live.venue_connection import installed_extension, setting_defaults

logger = logging.getLogger(__name__)

# Valid modes for RivusConfig: the wire values of ``ExecutionMode``
VALID_MODES = tuple(m.value for m in ExecutionMode)

# Valid exchanges (``rivus.core.contracts.exchange.valid_exchanges``). One entry is the
# backtest-only ``prefix_routed`` sentinel (``backtest_exchange.PREFIX_ROUTED_EXCHANGE``):
# it selects the source-backed prefix-routing bar fetcher (A-share /
# US-equity universes that need no exchange streaming/REST client) and is REJECTED
# for paper/live, where a real execution venue is required.


def _is_sized_in_dollars(instrument_id: str) -> bool:
    """A contract whose size is money and whose margin is the coin, like ``BTC-USD-SWAP``."""
    prefix = instrument_id.partition(":")[0]
    _, *quote_and_kind = venue_symbol(instrument_id).split("-")
    return (
        prefix in require_venue_descriptors().contract_unit_prefixes()
        and len(quote_and_kind) == 2
        and quote_and_kind[0] == "USD"
    )


def known_instrument_prefixes() -> frozenset[str]:
    """Instrument-id prefixes whose ids a validation error may echo (see
    ``config_value_text.is_safe_id``): every venue's routed prefixes plus the exchange labels."""
    registry = require_venue_descriptors()
    return (
        registry.instrument_prefixes()
        | registry.prediction_convention_heads()
        | frozenset(valid_exchanges())
    )


# The retired exchange label for the Polymarket NBA universe; refused, never aliased.
RETIRED_NBA_EXCHANGE: Final[str] = "nba"
RETIRED_NBA_EXCHANGE_MESSAGE: Final[str] = (
    f"exchange '{RETIRED_NBA_EXCHANGE}' was retired: relaunch from the "
    "worldview, which writes exchange 'polymarket' with the nba prediction "
    "universe; a stored 'nba' config is not migrated. Remove 'exchange' from the "
    "strategy config_params / config_overrides (a backtest derives 'polymarket' "
    "from the nba universe) or set it to 'polymarket'"
)

# Risk-manager fields removed with the risk manager: backtest, paper and live run one gate set, with
# no automatic loss stop and no size/position/leverage/daily-loss guard. Unlike
# RETIRED_CONFIG_FIELDS these are REJECTED, never ignored: a stored live config that still carries a
# stop must not boot silently without it. Strip them with
# ``rivus.application.trading.engines.risk_gate_retirement.strip_retired_risk_fields_from_store``.
REJECTED_RISK_CONFIG_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "risk_profile",
        "enable_daily_loss_limit",
        "max_daily_loss_pct",
        "max_position_loss_pct",
        "max_order_notional",
        "max_position_notional",
    }
)


@dataclass(frozen=True)
class _ReferenceInstrumentEntry:
    """Decoded shape of one ``reference_instruments`` entry (string id or mapping)."""

    instrument_id: object
    raw_frequencies: object
    optional_flag: object = False
    hedge_flag: object = False


def _parse_reference_entry(
    ref: object, default_frequencies: object
) -> Optional[_ReferenceInstrumentEntry]:
    """Parse one raw ``reference_instruments`` entry into a typed record."""
    if is_str(ref):
        return _ReferenceInstrumentEntry(instrument_id=ref, raw_frequencies=default_frequencies)
    if is_dict(ref):
        if "frequencies" in ref:
            raw_freqs = ref["frequencies"]
        elif "bar_frequencies" in ref:
            raw_freqs = ref["bar_frequencies"]
        else:
            raw_freqs = default_frequencies
        return _ReferenceInstrumentEntry(
            instrument_id=ref["instrument_id"] if "instrument_id" in ref else None,
            raw_frequencies=raw_freqs,
            optional_flag=ref["optional"] if "optional" in ref else False,
            hedge_flag=ref["hedge"] if "hedge" in ref else False,
        )
    return None


def _declared_reference_ids(data: Mapping[str, Any]) -> List[str]:
    """Prefixed ids of the declared ``reference_instruments`` entries."""
    ids: List[str] = []
    for reference in data.get("reference_instruments") or []:
        if isinstance(reference, str):
            ids.append(reference)
        elif isinstance(reference, Mapping):
            instrument_id = reference.get("instrument_id")
            if isinstance(instrument_id, str):
                ids.append(instrument_id)
    return ids


def _inferred_reference_exchange(data: Mapping[str, Any]) -> Optional[str]:
    """The market-data venue of a backtest rolling universe whose exchange is inferred."""
    if (
        str(data.get("exchange") or "").strip()
        or str(data.get("reference_exchange") or "").strip()
        or not data.get("prediction_universes")
        or data.get("mode") != ExecutionMode.BACKTEST
    ):
        return None
    reference_ids = _declared_reference_ids(data)
    if not reference_ids:
        return None

    reference_exchange = infer_backtest_exchange(reference_ids)
    if reference_exchange is None:
        return None
    market_data_exchanges = require_venue_descriptors().market_data_exchanges()
    return reference_exchange if reference_exchange in market_data_exchanges else None


def _inferred_exchange(data: Mapping[str, Any]) -> Optional[str]:
    """Infer an unambiguous venue from declared, prefixed data instruments.

    A rolling prediction universe has no concrete tradable instruments until the
    runner resolves it. Its declared reference feed is therefore the canonical
    venue signal. Explicit exchanges still win, and an ambiguous/unsupported
    declaration remains invalid instead of receiving a guessed default.
    """
    if str(data.get("exchange") or "").strip():
        return None

    universes = data.get("prediction_universes")
    if universes and all(declared_kind(f) is PredictionUniverseKind.GAME_MARKET for f in universes):
        # A game_market universe trades Polymarket and has no reference feed to infer from.
        return family_exchange()

    instruments: List[str] = []
    if data.get("prediction_universes"):
        instruments = _declared_reference_ids(data)
    if instruments and _inferred_reference_exchange(data) is not None:
        # A rolling universe trades Polymarket; the declared reference feed names
        # only the market-data venue (see ``_inferred_reference_exchange``).
        return family_exchange()
    if not instruments:
        instruments = [
            instrument_id
            for instrument_id in data.get("instruments") or []
            if isinstance(instrument_id, str)
        ]
    if not instruments:
        return None

    exchange = infer_backtest_exchange(instruments)
    if exchange is None:
        return None
    if exchange == family_exchange() and ExecutionMode.routes_to_venue_value(data.get("mode")):
        return None
    if exchange == PREFIX_ROUTED_EXCHANGE and data.get("mode") != ExecutionMode.BACKTEST:
        return None
    return exchange


# A user-submitted backtest / tune / alpha-eval config declares a data closure: instruments ×
# bar_frequencies × date range × resolved prediction contracts. The TRUSTED prewarm parent
# (``rivus.application.compute.workers.runner._run_user_strategy_finite`` / ``_run_eval_direct``)
# turns that declaration into venue API calls on the user's behalf — one bar backfill per
# instrument×frequency, one Polymarket CLOB fetch per resolved contract, plus catalog resolution. An
# over-declared job amplifies into unbounded venue traffic. These bounds reject such a job LOUDLY at
# validation time, BEFORE any dispatch/prewarm work starts. They are the validation-bounds half of
# outbound-load protection; runtime per-venue rate limiting lives in
# ``rivus.core.market_data.fetch.governor``.
#
# Every bound is chosen with comfortable headroom over the largest real config
# today (config/research/*, seeded worldviews, and the staging repro
# ``rolling_btc_volume_reversal_15m15s``) so no existing green path breaks — see
# the per-constant rationale. Bounds are enforced, never clamped: an over-sized
# declaration fails; it is never silently truncated to the bound.

# Max distinct tradable + reference instruments a job may DECLARE statically.
# Evidence: the largest real universe is the full US-equity listing (~5,588
# symbols, docs/data/catalog.md). 8000 clears that with ~40% headroom for
# catalog growth plus reference instruments, while still rejecting clearly
# abusive tens-of-thousands declarations.
MAX_DECLARED_INSTRUMENTS_PER_JOB = 8000

# Max distinct bar frequencies a job may declare. VALID_FREQUENCIES has 11
# members; real configs use 1–2 (the default is ["1m", "5m"]). 6 is generous
# headroom over any real multi-timeframe strategy while blocking a config that
# requests every frequency purely to multiply the prewarm-unit count.
MAX_BAR_FREQUENCIES_PER_JOB = 6

# Max instrument×frequency prewarm units — the true prewarm-call count (each
# pair is one bar-cache warm). 16000 = MAX_DECLARED_INSTRUMENTS_PER_JOB (8000) ×
# 2 typical frequencies; it comfortably covers a full US universe at its usual
# 1–2 frequencies while capping the cartesian blow-up of a big universe × many
# frequencies. Not applied to a pre-resolved prediction universe (pairs = contracts
# × frequencies there; see ``declared_closure_errors``).
MAX_INSTRUMENT_FREQUENCY_PAIRS_PER_JOB = 16000

# Max backtest date-range span (days) per frequency tier. Finer frequencies amplify harder — more
# bars backfilled, and (for rolling prediction universes) more contracts resolved per day — so they
# are bounded tighter. The coarser tiers get a long span because the cold store legitimately holds
# ~5.15 years of 15m/1h/1d crypto history, and equity daily history runs longer still. A job's span
# is checked against the tightest tier among its declared frequencies.
MAX_DATE_SPAN_DAYS_SUBMINUTE = 2 * 365  # 1s/15s: sparse history, highest amplification
MAX_DATE_SPAN_DAYS_INTRADAY = 8 * 365  # 60s..30m: clears the ~5.15yr 15m catalog
MAX_DATE_SPAN_DAYS_HOURLY_PLUS = 12 * 365  # 1h/2h/6h: full multi-year history + headroom
# 1d: one bar per day, so no amplification; the default alpha window starts at the equity catalog
# start and grows every year.
MAX_DATE_SPAN_DAYS_DAILY = 40 * 365

# Tightest-tier span per valid frequency. MUST cover every VALID_FREQUENCIES
# member (drift-guarded by tests/v3/test_config_closure_bounds.py).
_FREQUENCY_TIER_MAX_SPAN_DAYS: Dict[str, int] = {
    "1s": MAX_DATE_SPAN_DAYS_SUBMINUTE,
    "5s": MAX_DATE_SPAN_DAYS_SUBMINUTE,
    "15s": MAX_DATE_SPAN_DAYS_SUBMINUTE,
    "60s": MAX_DATE_SPAN_DAYS_INTRADAY,
    "1m": MAX_DATE_SPAN_DAYS_INTRADAY,
    "5m": MAX_DATE_SPAN_DAYS_INTRADAY,
    "15m": MAX_DATE_SPAN_DAYS_INTRADAY,
    "30m": MAX_DATE_SPAN_DAYS_INTRADAY,
    "1h": MAX_DATE_SPAN_DAYS_HOURLY_PLUS,
    "2h": MAX_DATE_SPAN_DAYS_HOURLY_PLUS,
    "6h": MAX_DATE_SPAN_DAYS_HOURLY_PLUS,
    "1d": MAX_DATE_SPAN_DAYS_DAILY,
}

# Max ``prediction_universes[*].max_contracts`` a job may declare, AND the field
# is required on every filter (no unbounded universe). Real worldviews/tests
# declare 2–20. 50 gives
# headroom over the largest real declaration (20) while forbidding an unbounded
# universe. NOTE: rolling intraday-direction universes bypass ``max_contracts``
# at resolution (universe_resolver.py: ``enforce_max_contracts=not
# is_rolling_intraday_direction``), so this declaration bound does NOT cap their
# concrete resolved contract count. That count is deliberately NOT rejected at
# validation time (a multi-month rolling backtest legitimately resolves thousands of
# contracts): the runtime per-venue rate limiter
# (``rivus.core.market_data.fetch.governor``) is the control against a
# genuine runaway that resolves to tens of thousands of contracts — it paces every
# real venue call to the venue's documented limit, so a runaway is throttled to
# the venue's own pace rather than rejected by a count.
MAX_PREDICTION_UNIVERSE_MAX_CONTRACTS = 50


class BarSourceRemovedError(ConfigValidationError):
    """Raised when a config selects ``BarSource.SHARED_STORE``, removed with its producer."""


def _unknown_bar_source_message(raw: object) -> str:
    selectable = [s.value for s in BarSource if s != BarSource.SHARED_STORE]
    return f"bar_source must be one of {selectable}, got: {closed_set_text(raw, selectable)}"


def _date_span_days_or_error(
    start: str, end: str, context: str
) -> tuple[Optional[int], Optional[str]]:
    """Return ``(span_days, None)`` or ``(None, error_message)``.

    Parses the leading ``YYYY-MM-DD`` of each ISO date/datetime string. This is a
    string-input boundary: a malformed date is translated into a collected
    validation error (returned, not raised) so the caller keeps its
    collect-into-``errors``-then-raise-once contract instead of short-circuiting
    on the first bad value. The narrow ``try`` only converts a parse failure into
    that user-facing message — it never swallows a logic error.
    """
    try:
        d0 = date.fromisoformat(start[:10])
        d1 = date.fromisoformat(end[:10])
    except ValueError:
        return None, (
            f"{context}: backtest window dates must be ISO 'YYYY-MM-DD', "
            f"got start={timestamp_text(start)} end={timestamp_text(end)}"
        )
    return (d1 - d0).days, None


def _prediction_universe_closure_errors(
    prediction_universes: Sequence[Any], context: str
) -> List[str]:
    """Return errors for missing/oversized ``max_contracts`` on each filter."""
    errors: List[str] = []
    for idx, filt in enumerate(prediction_universes):
        if not isinstance(filt, Mapping):
            # Shape (must be a filter object) is validated by the runner/worldview
            # loader; the closure bound only speaks to max_contracts.
            continue
        # The bound caps venue request amplification of the Polymarket crypto
        # resolver. An NBA filter resolves from a local schedule + price parquet, makes
        # no venue call, and never had the cap applied (``apply_nba_filter``); a 50-game
        # ceiling would forbid a regular season outright.

        if asset_class_for_filter(dict(filt)) is PredictionUniverseKind.NBA:
            continue
        # A game-market filter is bounded by ``GAME_MARKET_MAX_RANGE_DAYS`` (enforced in
        # ``GameMarketFilter.from_dict``) and the Gamma page cap, not by a contract count.
        if is_game_market_filter(dict(filt)):
            continue
        raw = filt.get("max_contracts")
        if raw is None:
            errors.append(
                f"{context}: prediction_universes[{idx}] must declare max_contracts "
                f"(no unbounded prediction universe); cap it at "
                f"<= {MAX_PREDICTION_UNIVERSE_MAX_CONTRACTS}"
            )
            continue
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            errors.append(
                f"{context}: prediction_universes[{idx}].max_contracts must be a positive "
                f"integer, got {redact(raw)}"
            )
            continue
        value = int(raw)
        if value <= 0:
            errors.append(
                f"{context}: prediction_universes[{idx}].max_contracts must be positive, "
                f"got {value}"
            )
        elif value > MAX_PREDICTION_UNIVERSE_MAX_CONTRACTS:
            errors.append(
                f"{context}: prediction_universes[{idx}].max_contracts {value} exceeds the "
                f"per-job bound {MAX_PREDICTION_UNIVERSE_MAX_CONTRACTS}"
            )
    return errors


@dataclass(frozen=True)
class DeclaredClosure:
    """The declared dimensions of one dispatched job that :func:`declared_closure_errors` bounds."""

    n_instruments: int
    bar_frequencies: Sequence[str]
    instrument_frequency_pairs: int
    date_range: Optional[tuple[str, str]]
    prediction_universes: Sequence[Any]
    resolved_from_prediction_universe: bool = False


def declared_closure_errors(context: str, declared: DeclaredClosure) -> List[str]:
    """Return closure-bound violation messages for one dispatched job.

    Shared by the backtest/tune path (:meth:`RivusConfig.validate`) and the
    alpha-eval path (:func:`validate_alpha_eval_closure`) so the bounds live in
    exactly one place. Returns an empty list when every dimension is within
    bounds; the caller raises. Each message names the offending dimension AND
    the bound so an over-declared job fails actionably. ``date_range`` is the raw
    ``(start, end)`` window (or ``None``); the span is parsed here so a malformed
    date is collected as an error rather than raised mid-check.

    ``resolved_from_prediction_universe`` exempts ``n_instruments`` from
    ``MAX_DECLARED_INSTRUMENTS_PER_JOB`` and ``instrument_frequency_pairs`` from
    ``MAX_INSTRUMENT_FREQUENCY_PAIRS_PER_JOB``. Pairs are contracts x frequencies, so a
    ~16k-contract 15m window exceeds the pair cap with a single frequency; the date-span tier
    bound still limits the window. Both bounds target a genuinely user/caller-DECLARED static
    list (its own rationale cites the full US-equity listing, ~5,588 symbols); it was never meant
    to re-cap a rolling intraday-prediction-universe's RESOLVED contract count, which the
    dedicated ``MAX_RESOLVED_PREDICTION_CONTRACTS_PER_JOB`` guard already covered and was
    deliberately removed for: a rolling intraday-direction universe legitimately resolves to many
    contracts. That original wording also called the runtime ``JobRequestGovernor`` "the sole
    backstop"; a later change deleted its per-job request COUNTER as unreachable by construction,
    so that half no longer holds and this exemption rests solely on the legitimacy of a large
    resolved contract count. Outbound load is bounded by per-venue RATE, not by any count.
    Without this exemption, ``RivusConfig.validate()``'s re-check inside the sandboxed child (after
    the trusted parent's ``materialize_closure`` has already mutated ``instruments`` to the
    resolved contract list) silently reinstates the exact cap that decision removed, via a
    different, generic code path.
    """
    errors: List[str] = []
    if (
        declared.n_instruments > MAX_DECLARED_INSTRUMENTS_PER_JOB
        and not declared.resolved_from_prediction_universe
    ):
        errors.append(
            f"{context}: declared instrument count {declared.n_instruments} exceeds the per-job "
            f"bound {MAX_DECLARED_INSTRUMENTS_PER_JOB}"
        )
    distinct_freqs = sorted(set(declared.bar_frequencies))
    if len(distinct_freqs) > MAX_BAR_FREQUENCIES_PER_JOB:
        errors.append(
            f"{context}: declared bar_frequencies count {len(distinct_freqs)} exceeds the "
            f"per-job bound {MAX_BAR_FREQUENCIES_PER_JOB} (got "
            f"{closed_list_text(distinct_freqs, VALID_FREQUENCIES)})"
        )
    if (
        declared.instrument_frequency_pairs > MAX_INSTRUMENT_FREQUENCY_PAIRS_PER_JOB
        and not declared.resolved_from_prediction_universe
    ):
        errors.append(
            f"{context}: instrument×frequency prewarm-unit count "
            f"{declared.instrument_frequency_pairs} exceeds the per-job bound "
            f"{MAX_INSTRUMENT_FREQUENCY_PAIRS_PER_JOB}"
        )
    if declared.date_range is not None:
        span_days, span_error = _date_span_days_or_error(
            declared.date_range[0], declared.date_range[1], context
        )
        if span_error is not None:
            errors.append(span_error)
        elif span_days is not None and (
            span_days < 0 or (span_days == 0 and declared.date_range[1] <= declared.date_range[0])
        ):
            errors.append(
                f"{context}: window end {timestamp_text(declared.date_range[1])} is not after "
                f"start {timestamp_text(declared.date_range[0])}"
            )
        elif span_days is not None:
            tiered = [
                (f, _FREQUENCY_TIER_MAX_SPAN_DAYS[f])
                for f in distinct_freqs
                if f in _FREQUENCY_TIER_MAX_SPAN_DAYS
            ]
            if tiered:
                offending_freq, tier_max = min(tiered, key=lambda pair: pair[1])
                if span_days > tier_max:
                    errors.append(
                        f"{context}: backtest date span {span_days}d exceeds the "
                        f"{tier_max}d bound for its finest frequency {offending_freq!r}"
                    )
    errors.extend(_prediction_universe_closure_errors(declared.prediction_universes, context))
    return errors


def validate_alpha_eval_closure(config: JsonMapping) -> None:
    """Reject an over-declared alpha-eval job before any parent prewarm/network.

    The alpha-eval dispatch (``rivus.application.compute.workers.runner._run_eval_direct``) builds a
    plain-dict config that never passes through :meth:`RivusConfig.validate`, so its
    declared closure — ``universe`` × single ``bar_frequency`` × [is..oos] span,
    plus ``prediction_universes`` — is bounded here with the SAME constants.
    Raises :class:`ConfigValidationError` naming the offending dimension.
    """
    universe = universe_if_declared(config).as_list()
    prediction_universes = config.get("prediction_universes") or []
    # The alpha-eval config is required to carry bar_frequency; guessing
    # one here would mis-size the declared closure for a non-1h job.
    bar_frequency = str(config.get("bar_frequency") or "").strip()
    if not bar_frequency:
        raise ConfigValidationError(
            "alpha eval closure validation failed: config is missing required bar_frequency"
        )
    n_instruments = len(universe)
    # Span covers the full declared window the parent may prewarm: earliest IS
    # start to latest (IS/OOS) end.
    starts = [
        str(config[k])
        for k in (WindowField.IS_START.value, WindowField.OOS_START.value)
        if config.get(k)
    ]
    ends = [
        str(config[k])
        for k in (WindowField.IS_END.value, WindowField.OOS_END.value)
        if config.get(k)
    ]
    date_range: Optional[tuple[str, str]] = None
    if starts and ends:
        date_range = (min(starts), max(ends))
    errors = declared_closure_errors(
        "alpha eval job",
        DeclaredClosure(
            n_instruments=n_instruments,
            bar_frequencies=[bar_frequency],
            instrument_frequency_pairs=n_instruments,  # single bar_frequency
            date_range=date_range,
            prediction_universes=prediction_universes,
        ),
    )
    if errors:
        raise ConfigValidationError(
            f"alpha eval closure validation failed with {len(errors)} error(s):\n"
            + "\n".join(f"  - {e}" for e in errors)
        )


def _refuse_removed_keys(data: Mapping[str, Any]) -> None:
    """Raise for the keys whose support was removed (alpha_id, user_script_path, risk gates)."""
    if "alpha_id" in data:
        raise ConfigValidationError(
            "alpha_id is no longer supported. Replace with alpha_definition "
            "(SignalDefinition object)."
        )
    # It named an arbitrary .py file the in-process engine path exec'd. A
    # legacy to_dict() dump always carried its default None, which is
    # inert and dropped below with the other unknown keys so a persisted
    # engine still boots; any other value is refused.
    if "user_script_path" in data and data["user_script_path"] is not None:
        raise ConfigValidationError(
            "user_script_path is no longer supported: register the strategy in the "
            "worldview strategy catalog instead."
        )

    rejected_present = sorted(key for key in data if key in REJECTED_RISK_CONFIG_FIELDS)
    if rejected_present:
        raise ConfigValidationError(
            f"{', '.join(rejected_present)} no longer exist: the "
            "risk manager was removed, so backtest, paper and live share one gate set. "
            "Strip these keys from the stored config and relaunch."
        )


def _warn_retired_keys(data: Mapping[str, Any]) -> None:
    retired_present = sorted(key for key in data if key in RETIRED_CONFIG_FIELDS)
    if retired_present:
        logger.warning(
            "retired_config_fields_ignored",
            extra={
                "event": "retired_config_fields_ignored",
                "fields": retired_present,
                "strategy_name": data.get("strategy_name"),
                "action": (
                    "these keys no longer affect the run: warmup_bars is resolved "
                    "solely from the strategy's required_warmup_bars() declaration, "
                    "data_feed_mode no longer exists — a direct venue "
                    "WebSocket is the only feed path — and sandbox was removed "
                    "from the schema"
                ),
            },
        )


_EXTENSION_MISSING = (
    "A setting saved with the venue connection extension "
    "(rivus.core.trading.live.venue_connection) needs that extension, which is not installed."
)


class _ReadOnlySettings(Mapping[str, str]):
    """Read-only, and unlike ``MappingProxyType`` it survives ``deepcopy`` and pickle."""

    def __init__(self, settings: Mapping[str, str]) -> None:
        self._settings = dict(settings)

    def __getitem__(self, key: str) -> str:
        return self._settings[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._settings)

    def __len__(self) -> int:
        return len(self._settings)

    def __repr__(self) -> str:
        return repr(self._settings)


def _resolve_extension_settings(settings: Mapping[str, str]) -> Mapping[str, str]:
    """The extension's settings, parsed, with its defaults for those a record lacks."""
    extension = installed_extension()
    if extension is None:
        if settings:
            raise ConfigValidationError(_EXTENSION_MISSING)
        return _ReadOnlySettings({})
    unclaimed = sorted(settings.keys() - extension.setting_defaults.keys())
    if unclaimed:
        raise ConfigValidationError(f"No installed extension owns these settings: {unclaimed}")
    merged = {**extension.setting_defaults, **settings}
    return _ReadOnlySettings(
        {key: extension.parse_setting(key, value) for key, value in merged.items()}
    )


def _refuse_unknown_keys(data: Mapping[str, Any]) -> None:
    # user_script_path=None is the inert legacy to_dict() default (a non-None
    # value was refused above); retired keys were warned about above; underscore-prefixed
    # keys (_backtest_metrics, _performance_gates, ...) are metadata by convention. Every other
    # key outside KNOWN_CONFIG_FIELDS is a typo or an unwired knob: refuse, never drop.
    unknown_keys = sorted(
        key
        for key in data
        if key not in KNOWN_CONFIG_FIELDS
        and key not in RETIRED_CONFIG_FIELDS
        and key != "user_script_path"
        and not key.startswith("_")
    )
    if unknown_keys:
        keys_text = unknown_keys_text(
            unknown_keys, KNOWN_CONFIG_FIELDS, RECOGNISED_REFUSED_CONFIG_KEYS
        )
        raise ConfigValidationError(
            f"Unknown config key(s): {keys_text}. RivusConfig accepts only "
            "KNOWN_CONFIG_FIELDS; strip launch-envelope keys before from_dict."
            + ("" if installed_extension() else f" {_EXTENSION_MISSING}")
        )


def _coerce_capital_fields(filtered: Dict[str, Any]) -> None:
    """initial_capital -> Decimal; max_position_pct -> None (no cap) or Decimal."""
    if "initial_capital" in filtered:
        raw = filtered["initial_capital"]
        if not isinstance(raw, Decimal):
            try:
                filtered["initial_capital"] = Decimal(str(raw))
            except InvalidOperation:
                raise ConfigValidationError(
                    f"initial_capital must be a valid number, got: {redact(raw)}"
                ) from None

    if "monthly_contribution" in filtered:
        raw = filtered["monthly_contribution"]
        if raw is None:
            filtered["monthly_contribution"] = None
        elif not isinstance(raw, Decimal):
            try:
                filtered["monthly_contribution"] = Decimal(str(raw))
            except InvalidOperation:
                raise ConfigValidationError(
                    f"monthly_contribution must be a number or null, got: {redact(raw)}"
                ) from None

    if "max_position_pct" in filtered:
        raw = filtered["max_position_pct"]
        if raw is None:
            filtered["max_position_pct"] = None
        elif not isinstance(raw, Decimal):
            try:
                filtered["max_position_pct"] = Decimal(str(raw))
            except InvalidOperation:
                raise ConfigValidationError(
                    f"max_position_pct must be a number or null, got: {redact(raw)}"
                ) from None


def _coerce_enum_field(filtered: Dict[str, Any], name: str, enum_type: type[Enum]) -> None:
    """``filtered[name]`` str -> ``enum_type`` member; a member passes through."""
    if name not in filtered:
        return
    raw = filtered[name]
    values = [m.value for m in enum_type]
    try:
        filtered[name] = enum_type(raw)
    except ValueError:
        raise ConfigValidationError(
            f"{name} must be one of {values}, got: {closed_set_text(raw, values)}"
        ) from None


def _coerce_enum_fields(filtered: Dict[str, Any]) -> None:
    if "bar_source" in filtered:
        raw = filtered["bar_source"]
        try:
            filtered["bar_source"] = BarSource(raw)
        except ValueError:
            raise ConfigValidationError(_unknown_bar_source_message(raw)) from None
    _coerce_enum_field(filtered, "stop_fill_model", StopFillModel)
    _coerce_enum_field(filtered, "fill_volume_basis", FillVolumeBasis)
    _coerce_enum_field(filtered, "limit_fill_policy", LimitFillPolicy)
    _coerce_enum_field(filtered, "partial_remainder_policy", PartialRemainderPolicy)
    _coerce_enum_field(filtered, "order_sizing_mark", OrderSizingMark)


def _decimal_input(filtered: Dict[str, Any], name: str) -> str | int | float | Decimal | None:
    """The raw value of a set decimal-valued field (``None`` when unset); non-numbers raise."""
    raw = filtered.get(name)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float, Decimal)):
        raise ConfigValidationError(f"{name} must be a decimal number, got: {redact(raw)}")
    return raw


def _coerce_rate_and_volume_fields(filtered: Dict[str, Any]) -> None:
    """JSON str/number -> float fee rates, Decimal participation rate and thin-bar volume.

    Ranges of the fee rates are checked by validate(). The participation rate and volume are
    bounded like the stored-block reader (finite, <= 28 digits, sane exponent) so a value this
    boundary accepts is one the batch aggregate can later read back.
    """
    for name in ("min_venue_fee_rate", "assumed_venue_fee_rate"):
        raw = _decimal_input(filtered, name)
        if raw is None:
            continue
        try:
            filtered[name] = float(finite_decimal(str(raw)))
        except (ValueError, InvalidOperation):
            raise ConfigValidationError(
                f"{name} must be a finite decimal number, got: {redact(raw)}"
            ) from None

    raw = _decimal_input(filtered, "max_participation_rate")
    if raw is not None:
        try:
            filtered["max_participation_rate"] = finite_decimal(str(raw))
        except (ValueError, InvalidOperation):
            raise ConfigValidationError(
                f"max_participation_rate must be a finite decimal number in (0, 1] with at "
                f"most {MAX_STORED_DECIMAL_DIGITS} digits, got: {redact(raw)}"
            ) from None

    raw = _decimal_input(filtered, "thin_bar_min_volume")
    if raw is not None:
        try:
            parsed_volume = finite_decimal(str(raw))
        except (ValueError, InvalidOperation):
            parsed_volume = None
        if parsed_volume is None or parsed_volume < 0:
            raise ConfigValidationError(
                f"thin_bar_min_volume must be a finite decimal number >= 0 with at most "
                f"{MAX_STORED_DECIMAL_DIGITS} digits, got: {redact(raw)}"
            )
        filtered["thin_bar_min_volume"] = parsed_volume


@dataclass(frozen=True)
class _RecordField:
    """A config field that arrives as a plain dict and is parsed into a typed record."""

    name: str
    record_type: type
    parse: Callable[[Dict[str, Any]], Any]
    parse_errors: tuple[type[Exception], ...]
    null_allowed: bool


_FEE_MODEL = _RecordField(
    "fee_model", FeeModelConfig, fee_model_from_dict, (KeyError, ValueError), True
)
_PRICE_DOMAIN = _RecordField(
    "price_domain", PriceDomain, price_domain_from_dict, (KeyError, ValueError), True
)
_VENUE_ORDER_RULES = _RecordField(
    "venue_order_rules",
    VenueOrderRules,
    venue_order_rules_from_dict,
    (KeyError, ValueError, ArithmeticError),
    False,
)
_LIMITS = _RecordField(
    "limits",
    PreTradeLimits,
    pre_trade_limits_from_dict,
    (KeyError, ValueError, ArithmeticError),
    False,
)
_BACKTEST_RESULT_METADATA = _RecordField(
    "backtest_result_metadata",
    BacktestResultMetadata,
    backtest_result_metadata_from_dict,
    (KeyError, TypeError, ValueError),
    True,
)
_UNIVERSE_MEMBERSHIP = _RecordField(
    "universe_membership",
    MembershipSchedule,
    MembershipSchedule.from_config,
    (AttributeError, TypeError, ValueError),
    True,
)


def _coerce_record_field(filtered: Dict[str, Any], field_spec: _RecordField) -> None:
    """``filtered[name]`` plain dict -> typed record; a record passes through.

    Malformed input raises (no silent default); ``None`` is skipped only when null is allowed.
    """
    name = field_spec.name
    if name not in filtered or (field_spec.null_allowed and filtered[name] is None):
        return
    raw = filtered[name]
    if isinstance(raw, field_spec.record_type):
        return
    if not isinstance(raw, dict):
        raise ConfigValidationError(
            f"{name} must be a mapping or {field_spec.record_type.__name__}, "
            f"got: {type(raw).__name__}"
        )
    try:
        filtered[name] = field_spec.parse(raw)
    except field_spec.parse_errors as exc:
        raise ConfigValidationError(f"invalid {name}: {withheld_text(exc)}") from None


def _coerce_fee_model_by_prefix(filtered: JsonObject) -> None:
    if "fee_model_by_prefix" not in filtered or filtered["fee_model_by_prefix"] is None:
        return
    raw_fees = filtered["fee_model_by_prefix"]
    if not is_mapping(raw_fees):
        raise ConfigValidationError(
            f"fee_model_by_prefix must be a mapping, got: {type(raw_fees).__name__}"
        )
    parsed_fees: Dict[str, FeeModelConfig] = {}
    try:
        for raw_prefix, raw_model in raw_fees.items():
            prefix = validate_prefix_key(raw_prefix, "fee_model_by_prefix")
            if type(raw_model) is FeeModelConfig:
                parsed_fees[prefix] = raw_model
            elif is_mapping(raw_model):
                parsed_fees[prefix] = fee_model_from_dict(raw_model)
            else:
                raise ConfigValidationError(
                    f"fee_model_by_prefix[{prefix!r}] must be a mapping or FeeModelConfig, "
                    f"got: {type(raw_model).__name__}"
                )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigValidationError(f"invalid fee_model_by_prefix: {withheld_text(exc)}") from None
    filtered["fee_model_by_prefix"] = parsed_fees


def _coerce_slippage_bps_by_prefix(filtered: JsonObject) -> None:
    if "slippage_bps_by_prefix" not in filtered or filtered["slippage_bps_by_prefix"] is None:
        return
    raw_slip = filtered["slippage_bps_by_prefix"]
    if not is_mapping(raw_slip):
        raise ConfigValidationError(
            f"slippage_bps_by_prefix must be a mapping, got: {type(raw_slip).__name__}"
        )
    parsed_slip: Dict[str, float] = {}
    try:
        for raw_prefix, raw_val in raw_slip.items():
            prefix = validate_prefix_key(raw_prefix, "slippage_bps_by_prefix")
            if type(raw_val) not in (str, int, float, Decimal):
                raise ConfigValidationError(
                    f"slippage_bps_by_prefix[{prefix!r}] must be a finite number, "
                    f"got: {type(raw_val).__name__}"
                )
            parsed_slip[prefix] = float(finite_decimal(str(raw_val)))
        filtered["slippage_bps_by_prefix"] = normalize_slippage_bps_by_prefix(parsed_slip)
    except (ValueError, InvalidOperation) as exc:
        raise ConfigValidationError(
            f"invalid slippage_bps_by_prefix: {withheld_text(exc)}"
        ) from None


def _coerce_max_participation_rate_by_prefix(filtered: JsonObject) -> None:
    if (
        "max_participation_rate_by_prefix" not in filtered
        or filtered["max_participation_rate_by_prefix"] is None
    ):
        return
    raw_rates = filtered["max_participation_rate_by_prefix"]
    if not is_mapping(raw_rates):
        raise ConfigValidationError(
            f"max_participation_rate_by_prefix must be a mapping, got: {type(raw_rates).__name__}"
        )
    parsed_rates: Dict[str, Decimal] = {}
    try:
        for raw_prefix, raw_val in raw_rates.items():
            prefix = validate_prefix_key(raw_prefix, "max_participation_rate_by_prefix")
            if type(raw_val) not in (str, int, float, Decimal):
                raise ConfigValidationError(
                    f"max_participation_rate_by_prefix[{prefix!r}] must be a finite "
                    f"decimal number in (0, 1], got: {type(raw_val).__name__}"
                )
            parsed_rates[prefix] = finite_decimal(str(raw_val))
        filtered["max_participation_rate_by_prefix"] = normalize_max_participation_rate_by_prefix(
            parsed_rates
        )
    except (ValueError, InvalidOperation) as exc:
        raise ConfigValidationError(
            f"invalid max_participation_rate_by_prefix: {withheld_text(exc)}"
        ) from None


def _coerce_prefix_override_fields(filtered: JsonObject) -> None:
    """Coerce optional per-prefix fill override maps from JSON dicts to typed dicts."""
    _coerce_fee_model_by_prefix(filtered)
    _coerce_slippage_bps_by_prefix(filtered)
    _coerce_max_participation_rate_by_prefix(filtered)


def _coerce_record_fields(filtered: Dict[str, Any]) -> None:
    for field_spec in (_FEE_MODEL, _PRICE_DOMAIN, _VENUE_ORDER_RULES, _LIMITS):
        _coerce_record_field(filtered, field_spec)
    _coerce_prefix_override_fields(filtered)


def _coerce_run_provenance_fields(filtered: Dict[str, Any]) -> None:
    """feed_delay_seconds {feed name: seconds} -> {FeedId: seconds}; backtest_result_metadata ->
    ``BacktestResultMetadata``.

    A malformed payload raises: losing batch provenance silently is the failure these fields
    exist to prevent.
    """
    if "feed_delay_seconds" in filtered:
        raw_delays = filtered["feed_delay_seconds"]
        if not is_dict(raw_delays):
            raise ConfigValidationError(
                f"feed_delay_seconds must be a mapping, got: {type(raw_delays).__name__}"
            )
        try:
            filtered["feed_delay_seconds"] = feed_delays_from_dict(raw_delays)
        except ValueError as exc:
            raise ConfigValidationError(
                f"invalid feed_delay_seconds: {withheld_text(exc)}"
            ) from None

    _coerce_record_field(filtered, _BACKTEST_RESULT_METADATA)
    _coerce_record_field(filtered, _UNIVERSE_MEMBERSHIP)


def _coerce_alpha_definition(filtered: Dict[str, Any]) -> None:
    """Deserialize alpha_definition from dict (when loaded from a JSON config file)."""
    if "alpha_definition" in filtered and isinstance(filtered["alpha_definition"], dict):
        d = filtered["alpha_definition"]
        params_raw = d.get("params", [])
        params = tuple(tuple(p) if isinstance(p, (list, tuple)) else p for p in params_raw)
        filtered["alpha_definition"] = SignalDefinition(
            name=d.get("name", ""),
            formula_string=d["formula_string"],
            description=d.get("description", ""),
            family=d.get("family", ""),
            params=params,
        )


_VENUE_DECLARATION_FIELDS: Final = (
    "broker_account_id",
    "selected_execution_venue",
    "execution_venue",
    "execution_account_id",
    "venue_declaration_policy",
)
_CHECKPOINT_FIELDS: Final = (
    "backtest_checkpoint_identity",
    "backtest_prior_checkpoint_path",
    "backtest_checkpoint_output_path",
    "backtest_checkpoint_manifest_output_path",
    "backtest_batch_is_final",
    "backtest_batch_parent_start",
    "backtest_batch_parent_end",
)
_STRATEGY_IDENTITY_FIELDS: Final = (
    "strategy_class_name",
    "strategy_registry_user_id",
    "strategy_registry_worldview_id",
    "strategy_registry_strategy_id",
    "strategy_variant_id",
    "strategy_version",
    "strategy_source_ref",
    "strategy_source_code_hash",
    "strategy_source_version_id",
    "strategy_source_rel_path",
    "strategy_runtime_id",
)


@dataclass
class RivusConfig:
    """
    Configuration for the v3 trading system.

    Holds all parameters needed to wire up and run the v3 system
    in paper or live trading mode.

    Not frozen because it carries runtime state and may be modified
    after construction (e.g., defaults filled in from environment).
    """

    # Required fields
    mode: str = ""  # "paper" | "live"
    # No silent default: an unset exchange must fail validation loudly rather
    # than silently becoming "coinbase" (which selected the crypto CoinbaseClient
    # for an NBA paper engine and crash-looped). Must be set explicitly to one of
    # valid_exchanges(). See validate().
    exchange: str = ""  # "coinbase" | "okx" | "binance" | "bybit" | "polymarket" — required
    # Market-data venue when it differs from the traded ``exchange``: a rolling
    # Polymarket engine trades on ``polymarket`` and reads OKX bars. Stored configs lack it;
    # read it through :attr:`market_data_exchange`, never directly.
    reference_exchange: str = ""
    instruments: List[str] = field(default_factory=list)
    strategy_name: str = ""  # Stable strategy_id in the per-worldview catalog
    strategy_params: Dict[str, Any] = field(default_factory=dict)
    # Runnable implementation (injected by worker or registration resolver).
    strategy_module_path: Optional[str] = None
    strategy_class_name: Optional[str] = None
    strategy_registry_user_id: Optional[str] = None
    strategy_registry_worldview_id: Optional[str] = None
    # Registry strategy_id of the pinned version. ``strategy_name`` cannot serve: an
    # engine's name may be a builtin key (ML score) or a legacy variant's base strategy.
    strategy_registry_strategy_id: Optional[str] = None
    strategy_variant_id: Optional[str] = None
    # Immutable registry version the run is bound to; required whenever
    # ``strategy_registry_user_id`` is set (the runner refuses to resolve "latest").
    strategy_version: Optional[int] = None
    strategy_source_ref: Optional[str] = None
    strategy_source_code_hash: Optional[str] = None
    strategy_source_version_id: Optional[str] = None
    strategy_source_rel_path: Optional[str] = None
    strategy_runtime_id: Optional[str] = None
    # Optional for ordinary strategy configs, required by alpha-definition
    # configs and by the report-writer persistence path. This keeps non-alpha
    # RivusConfig construction lightweight while still preventing alpha artifacts
    # from being written without canonical worldview identity.
    worldview_id: Optional[str] = None
    # Settings owned by the installed venue connection extension, saved under their own keys.
    extension_settings: Mapping[str, str] = field(default_factory=dict)
    bar_source: BarSource = BarSource.ENGINE_BUILT
    initial_capital: Decimal = Decimal("100000")
    monthly_contribution: Optional[Decimal] = None
    bar_frequencies: List[str] = field(default_factory=lambda: ["1m", "5m"])
    state_dir: str = "./state"
    log_level: str = "INFO"

    # Optional overrides with sensible defaults
    fees_bps: float = 10.0  # Taker/flat fee rate
    # Maker (resting limit fill) fee rate. None means the venue has no
    # separate maker rate -- resolves to fees_bps (see resolved_maker_fees_bps).
    fees_maker_bps: Optional[float] = None
    # Optional pluggable fee model. None (default, all existing
    # configs) keeps the flat-bps path built from fees_bps/fees_maker_bps. When
    # set it takes precedence over the bps fields in the adapter fee calculation.
    # Crosses the JSON/subprocess/Batch boundary as a nested dict (serialized in
    # to_dict, coerced back in from_dict via fee_model_from_dict).
    fee_model: Optional[FeeModelConfig] = None
    # Optional per-instrument-prefix overrides (keyed by ``instrument_id.split(":", 1)[0]``).
    # Unmapped prefixes fall back to the global fee_model / slippage_bps / max_participation_rate.
    fee_model_by_prefix: Optional[Mapping[str, FeeModelConfig]] = None
    slippage_bps_by_prefix: Optional[Mapping[str, float]] = None
    max_participation_rate_by_prefix: Optional[Mapping[str, Union[Decimal, float]]] = None
    # Pre-registered taker-rate floor for a VENUE_SCHEDULE run. None (default) changes nothing.
    # When set, the run refuses to start (FeeRateBelowFloorError) if any resolved market
    # schedule charges less, instead of silently booking e.g. zero fees for a market whose
    # CURRENT Gamma schedule is fees-disabled. It never raises a rate; it only refuses.
    min_venue_fee_rate: Optional[float] = None
    # Run-scoped ASSUMED taker rate for a VENUE_SCHEDULE run (e.g. a prereg's counterfactual 0.03
    # for markets whose CURRENT Gamma schedule is fees-disabled). None (default) changes nothing.
    # When set, every mapped market is priced at this rate (exponent 1, taker only, fee_type
    # "assumed") in memory; the shared fee store is never written.
    assumed_venue_fee_rate: Optional[float] = None
    # Optional venue price-domain admission gate. None (default,
    # all existing configs) means unbounded -- today's existing behavior,
    # unchanged. When set, an order whose limit_price/stop_price falls
    # outside the domain is rejected at order admission instead of silently
    # simulating a fill no real venue could produce. Crosses the
    # JSON/subprocess/Batch boundary as a nested dict (serialized in to_dict,
    # coerced back in from_dict via price_domain_from_dict). Explicitly NOT
    # derived from fee_model.kind -- an orthogonal, independently-selected
    # field.
    price_domain: Optional[PriceDomain] = None
    # Venue minimum order size + sub-minimum exit disposition. The
    # default models no minimum. Live reads the minimum from the venue per token,
    # so a live config leaves ``min_order_size`` None and sets only the
    # disposition. Crosses the JSON boundary as a nested dict.
    venue_order_rules: VenueOrderRules = field(default_factory=VenueOrderRules)
    # Pre-trade admission limits (cash floor, gross leverage, per-instrument cost cap)
    # applied to every order's exposure-increasing part. Always on: the default is
    # ``default_pre_trade_limits()`` and null is refused. Crosses the JSON boundary as a dict.
    limits: PreTradeLimits = field(default_factory=default_pre_trade_limits)
    slippage_bps: float = 5.0
    # Backtest only: seconds a feed's publication lags the time it stamps.
    # A feed with no entry is 0, "not modelled": read it through ``feed_delay``, never directly.
    feed_delay_seconds: Dict[FeedId, int] = field(default_factory=dict)
    reconciliation_interval_seconds: float = 60.0
    health_port: int = 8080
    # Seconds a live adapter waits for an order fill before giving up. On a Polymarket venue
    # family it also sets the simulated exchange's market-order lifetime in backtest and paper:
    # ttl_bars = max(1, ceil(fill_timeout_seconds / bar seconds)) and event-time expires_at =
    # created_at + ttl_bars * bar seconds (so sparse contracts expire even with bars_elapsed == 0).
    fill_timeout_seconds: float = DEFAULT_FILL_TIMEOUT_SECONDS
    # Minutes a live-mode data gap may stay open before the engine owner is
    # emailed. None (default) disables alerting -- today's behavior. Wiring
    # is live-mode-only, decided at RealtimeRunner construction, not here.
    live_gap_alert_minutes: Optional[int] = None
    # PrimaryFeedSilenceMonitor threshold/cadence. Unlike live_gap_alert_minutes, None does NOT
    # disable the monitor -- it means use the monitor's defaults: a threshold that follows
    # primary_frequency, and DEFAULT_FEED_SILENCE_POLL_INTERVAL_SECONDS. The monitor is wired for
    # every realtime engine, paper or live.
    feed_silence_threshold_seconds: Optional[float] = None
    feed_silence_poll_interval_seconds: Optional[float] = None
    # Minimum share of resolved NBA games that must be venue-reachable. Venue-unreachable drops,
    # including games not attempted after the circuit opens, count against it. Normal skips (no
    # market, rejected slug) do not.
    nba_venue_coverage_min_share: float = 0.8

    # Backtest-specific fields
    backtest_start: str = ""
    backtest_end: str = ""
    primary_frequency: Optional[str] = None
    start_trading_date: str = ""
    limit_order_ttl_bars: int = 0
    max_historical_bars: int = 0
    record_timeline: bool = True
    # Also publish the signals, open orders and engine stops of every bar. Only a repeat asks.
    record_order_tables: bool = False
    # Bar-materialization streaming toggle (OOM fix). ``None`` (default) lets the
    # executor's auto-heuristic decide (sub-minute primary + long window);
    # ``True`` forces day-by-day streaming replay; ``False`` forces the eager
    # full-load path. Streaming is rejected for evaluate_alpha_only,
    # checkpoint-child, and independent-batch runs (see BacktestExecutor).
    streaming: Optional[bool] = None
    # Stateful bounded-batch child contract. These fields are absent
    # for every legacy single-job backtest. Paths are parent-created locations
    # inside the child's per-job scratch directory.
    backtest_checkpoint_identity: Optional[Dict[str, Any]] = None
    backtest_prior_checkpoint_path: Optional[str] = None
    backtest_checkpoint_output_path: Optional[str] = None
    backtest_checkpoint_manifest_output_path: Optional[str] = None
    backtest_batch_is_final: bool = True
    backtest_batch_parent_start: Optional[str] = None
    backtest_batch_parent_end: Optional[str] = None
    # Independent (parallel) backtest batch contract. Worker-owned —
    # set only by the independent batch dispatcher, never client-settable
    # (see WORKER_OWNED_BACKTEST_OVERRIDE_FIELDS). When True, the executor
    # raises if the run ends with any open position (flat-at-boundary
    # invariant) instead of silently tolerating the engine's synthetic close.
    backtest_batch_flat_at_boundary_required: bool = False
    # Optional; None = no position cap (no capping)
    max_position_pct: Optional[Decimal] = None
    # Execution policy: "market" (default), "limit_at_touch", "twap", or
    # "limit_retreat". Controls how market-order intent is executed.
    # See execution_policy.py.
    execution_policy: str = "market"
    # Bars an execution-policy limit may rest before the policy stops improving
    # price: 0 aborts on the same bar (cancels the resting limit, no market
    # fallback), >0 keeps chasing (a fresh limit is derived from each prior
    # sealed bar). Distinct from limit_order_ttl_bars, which is the engine's
    # pending-order expiry. Range-validated on EngineConfig. Default 1 matches
    # the value the executors were pinned at.
    limit_timeout_bars: int = 1
    # Bounded per-bar limit chase, distinct from limit_timeout_bars (whose
    # default already means "chase forever") and from limit_order_ttl_bars
    # (the engine's pending-order expiry). None (default) keeps the unbounded
    # chase unchanged; N chases for up to N unfilled attempts, then aborts
    # (cancels, no market fallback) on attempt N + 1. Range-validated on
    # EngineConfig. See execution_policy.py.
    limit_chase_max_bars: Optional[int] = None
    # How a simulated protective stop fills once triggered. Backtest
    # only: the default keeps today's stop-limit fill; MARKET_WORST_OF_BAR mirrors
    # the live reduce-only market exit. Paper/live do not read this field, so
    # validate() refuses a non-default value there instead of ignoring it.
    stop_fill_model: StopFillModel = StopFillModel.LEGACY_STOP_LIMIT
    # Which volume the participation cap applies to. Backtest only: TOTAL (default)
    # is the bar's whole volume; SAME_SIDE_TAKER caps a buy by taker-buy volume and a sell by
    # taker-sell volume (a market order's liquidity), OPPOSITE_SIDE_TAKER the reverse; both need
    # bars carrying the split (NBA bars re-produced with the buy_volume/sell_volume columns).
    # validate() refuses a non-default value in paper/live.
    fill_volume_basis: FillVolumeBasis = FillVolumeBasis.TOTAL
    # How simulated limit orders test reachability: at the limit is enough under TOUCH (default),
    # STRICT_TOUCH_THROUGH needs a trade beyond it (< / >). Refused in live and
    # confirm modes, where a real venue order book decides fills.
    limit_fill_policy: LimitFillPolicy = LimitFillPolicy.TOUCH
    # What the simulated venue does with the unfilled remainder of a partially filled MARKET or
    # LIMIT order (stage 5 of the exchange-client refactor): DROP abandons it
    # (every result recorded before the amendment), REST keeps it resting under the same order
    # id until it fills, is cancelled or expires. Explicit per run and stamped on the summary.
    # validate() refuses REST where orders reach a real venue.
    partial_remainder_policy: PartialRemainderPolicy = PartialRemainderPolicy.DROP
    # The price a position filled on this bar has when a backtest sizes the bar's new orders:
    # FILL_PRICE is every result recorded before the setting existed, BAR_CLOSE what paper and
    # live always do whatever this says. Explicit per run and stamped on the summary.
    order_sizing_mark: OrderSizingMark = OrderSizingMark.BAR_CLOSE
    # None = not declared. The resolved values (declared wins, else the rate is 1 and the thin-bar
    # minimum is the exchange default) come from ``engine.fill_modelling.resolve_fill_modelling``.
    # validate() refuses a declared rate in live/confirm and a declared minimum in paper/live.
    max_participation_rate: Optional[Decimal] = None
    thin_bar_min_volume: Optional[Decimal] = None
    # Pre-trade market-rule policy: "none" (default) or "a_share" for China
    # A-share T+1/lot-size/price-band/no-short enforcement on the simulated/
    # paper path. Orthogonal to execution_policy.
    market_rule_policy: str = "none"
    # Why the policy is what it is, stamped by the worker's resolution step
    # (``rivus.core.trading.execution.market_rule_policy_resolution``): "auto_a_share" (an
    # all-A-share universe with no declared policy) or "declared_opt_out" (an A-share run
    # that declared "none"). None = nothing stamped (declared, or a non-A-share default);
    # emitted by to_dict only when set, so every other config dict is unchanged.
    market_rule_policy_source: Optional[str] = None
    # Charge perp funding at each venue settlement. Off by default so every stored result keeps its
    # meaning; a run must opt in explicitly. Funding history is OKX-only, so a Binance perp with
    # this set is rejected in validate() rather than charged zero.
    charge_perp_funding: bool = False
    # Worker-owned: the sandbox parent's scratch copy of the stored funding history
    # the child charges from. ``None`` reads the backfill layout under the data root.
    perp_funding_root: Optional[str] = None
    # RetreatingLimitExecutor parameters (used when execution_policy ==
    # "limit_retreat"). See rivus.application.trading.engines.execution_policy.
    theo_std_bps: float = 10.0
    # Hard per-instrument cap (quote currency) on position cost basis, enforced by the
    # engine in backtest, paper and live; None = no cap. Also the saturation point of the
    # limit_retreat policy (1000 when unset).
    max_position_usd: Optional[float] = None
    base_edge_bps: float = 5.0
    # Protected diming parameters (used when execution_policy == "limit_retreat").
    # diming_levels=0 disables diming; diming_protection_bps sets minimum residual
    # spread; tick_size scales tick from bar close; spread_fraction estimates spread
    # from bar high-low.
    diming_levels: int = 0
    diming_protection_bps: float = 1.0
    tick_size: float = 0.0001
    spread_fraction: float = 0.1
    # Prod-sim Layer 2: when set, paper run records bars/trades to this dir for live replay match
    prod_sim_record_dir: Optional[str] = None
    # Optional path to a Polymarket NBA price parquet. Historical NBA bars are
    # loaded by ClientBarSource(PolymarketNbaPriceClient), which fetches the
    # tape on a cache miss. This path is no longer required for that.
    nba_prices_parquet_path: Optional[str] = None
    # Generic polymarket: historical read adapter. Dense fill
    # applies in backtest ``fetch_bars`` only; durable cache stays sparse.
    prediction_dense_bars: Optional[bool] = None
    # ``live`` = wires the plain PolymarketBarSource (scratch cache then Data API
    # on miss, default). ``rivus`` = wires PolymarketRivusBarSource: durable-first
    # historical read (TieredDurableCache, disk tier then S3), aggregates from
    # public trades via the common PolymarketBarSource on a miss. Streaming/live
    # is identical for both selector values — the selector only affects
    # historical seeding.
    prediction_data_source: str = "live"
    # Alpha signal definition. When set, signal scores are persisted
    # to data/signals/{formula_hash}.parquet after each backtest run.
    alpha_definition: Optional[SignalDefinition] = None
    # When True, skip order execution and portfolio tracking.
    # Only signal generation and IC evaluation run.
    evaluate_alpha_only: bool = False
    # When True, strategies accumulate per-bar signal scores and the runner
    # flushes them to {TRADING_BOT_ROOT}/signals/{strategy}_{start}_{end}.parquet
    # at end of backtest. Automatically enabled in backtest mode by the runner.
    record_signals: bool = False
    # Rolling-universe filters for prediction-market contracts. Each entry is a
    # dict matching ``PredictionUniverseFilter.from_dict`` (underlying,
    # contract_subtype, min_expiry_days_from_backtest_start, max_contracts).
    # The runner expands these into concrete instrument IDs at the start of
    # ``run_backtest`` by querying the persistent ``HistoricalSpecCatalog``.
    prediction_universes: List[Dict[str, Any]] = field(default_factory=list)
    # Prediction-contract specs resolved from ``prediction_universes`` by a
    # trusted parent BEFORE a network-isolated child backtest runs.
    # Each entry is a flat string row (``spec_to_row``) so the frozen
    # ``PredictionContractSpec`` round-trips losslessly through JSON. The child
    # rebuilds ``V3Runner._resolved_contract_specs`` from these instead of
    # re-running Polymarket catalog resolution over the network — the specs drive
    # expiry-based ``MarketContext.active_instruments`` filtering and would be
    # lost by a bare resolved-instrument-list hand-off. Empty for every
    # non-prediction config and every in-process (non-sandboxed) run.
    resolved_contract_specs: List[Dict[str, str]] = field(default_factory=list)
    # Per-game NBA moneyline identities (``spec_to_row`` rows: condition id, home YES token,
    # ``expiry`` = the venue's resolved_at) set by the trusted parent's ``materialize_closure``
    # once it has staged each game's venue resolution into the child's scratch. The engine
    # settles a held game from that resolution when it resolves, not at the end of the run.
    # Kept apart from ``resolved_contract_specs``: a game must not enter the universe-expiry
    # and fee-treatment paths that registry drives. Empty for every non-NBA config.
    resolved_nba_game_specs: List[Dict[str, str]] = field(default_factory=list)
    # The NBA games the parent dropped from the universe because the venue has no resolution
    # for them: ``{"instrument_id": ..., "reason": ...}`` rows, set by the same step. Recorded on
    # the reproducibility stamp so a dropped game is named on the result, not only in a log.
    excluded_nba_games: List[Dict[str, str]] = field(default_factory=list)
    # The number of stored bar versions the run reads and the sha256 of their sorted
    # ``(client, instrument, frequency, version_id, fetched_at)`` lines, set by the trusted parent
    # from its ``ensure`` outcomes so the reproducibility stamp can show whether a rerun's data
    # changed. ``None`` means the parent recorded none.
    bar_versions_read_count: Optional[int] = None
    bar_versions_read_digest: Optional[str] = None
    # Set True by the trusted parent once it has resolved
    # ``prediction_universes`` in-process, so the child sets
    # ``V3Runner._resolved_universe`` from this explicit signal rather than
    # deriving it from ``resolved_contract_specs`` being non-empty — an NBA-only
    # universe resolves concrete instruments but ZERO contract specs, and must
    # still be treated as pre-resolved (matching the in-process resolver, which
    # sets ``_resolved_universe = True`` unconditionally after resolution). False
    # for every non-prediction config and every in-process (non-sandboxed) run.
    prediction_universe_preresolved: bool = False
    # ESPN scoreboard units the parent's NBA universe resolution left out
    # (``skipped_scoreboard_unit_rows.units_to_config_rows``), set by the same step as
    # ``prediction_universe_preresolved`` so a sandboxed child's result still names them.
    # None = the parent has not reported (never "no skips"): a preresolved child refuses it.
    skipped_scoreboard_units: Optional[List[Dict[str, Optional[str]]]] = None
    # ``field:instrument`` series the run read as stored although their methodology is old;
    # set by the trusted parent (``materialize_closure``).
    field_series_stale: Optional[List[str]] = None
    # Set by the trusted parent (``materialize_closure``) from the closure's own
    # resolved ``BarRequirement.prewarm_start`` per ``(instrument_id, frequency)``
    # (for replay warmup seeding) -- one row per pair: ``{"instrument_id": ..., "frequency":
    # ..., "prewarm_start": <ISO8601 str>}``. ``prewarm_end`` is deliberately omitted:
    # ``BarRequirement``'s own docstring states ``prewarm_end == end`` on every path
    # today, and ``end`` is never widened by warmup, so carrying it would be
    # redundant data that could drift. The child rebuilds
    # ``V3Runner._resolved_warmup_windows`` from these rows instead of re-deriving
    # the prewarm window (a second `resolve_backtest_prewarm_window` call site is
    # exactly what this field exists to avoid). Empty for every non-backtest config
    # and every in-process (non-sandboxed) run -- ``BacktestExecutor.prepare()``
    # self-resolves via the one sanctioned closure-construction site
    # (``DataClosure.from_rivus_config``) in that case, mirroring
    # ``resolved_contract_specs``'s own in-process fallback.
    resolved_warmup_windows: List[Dict[str, str]] = field(default_factory=list)
    # Data-only instruments available to strategies via MarketContext.get_bars().
    # These are never injected into strategy ``instruments`` and are not traded
    # unless a strategy explicitly emits a signal for them. Entries may be either
    # a string instrument id (uses bar_frequencies) or a dict:
    # {"instrument_id": "...", "frequencies": ["15m", "1h"]}.
    reference_instruments: List[Any] = field(default_factory=list)
    # Optional Buy-and-Hold benchmark instrument id (e.g. "us_equity:SPY" or
    # "okx_spot:BTC-USDT"). Unlike ``reference_instruments``, declaring it never
    # excludes a tradable instrument from the strategy universe: a strategy may
    # trade and benchmark the same symbol or benchmark against a symbol outside
    # ``instruments`` (loaded in backtest mode only for benchmark computation).
    benchmark_instrument: Optional[str] = None
    # Memoized ``_reference_entries_resolved()`` output -- NOT a config value (never
    # read from/written to a config dict, excluded from equality/repr/serialization).
    # ``reference_instrument_ids()``/``frequencies_for_instrument()`` are called once
    # per streamed market event in the realtime hot loop
    # (``RealtimeRunner``'s ``for event in ... stream_events()``), and resolving a
    # bare canonical id does a real catalog-store lookup (``resolve_fetch_instrument_id``)
    # -- recomputing that per tick would add an avoidable I/O-bound catalog read to
    # every live/paper evaluation cycle. ``reference_instruments`` is set once at
    # construction and never reassigned after (no production call site mutates it in
    # place), so caching for the instance's lifetime is safe.
    _resolved_reference_entries_cache: Optional[List[tuple]] = field(
        default=None, init=False, repr=False, compare=False
    )
    # Basket-ETF instrument ids whose constituent definitions this job needs from the trading-path
    # ``BasketClient`` — the static, declared equivalent of the alpha-eval config's
    # ``basket_etf_instrument_ids`` field (``DataClosure.from_alpha_eval_config``). This is the
    # SINGLE source of truth the declared data closure reads (``DataClosure.from_rivus_config``) so
    # closure enumeration never instantiates or resolves the strategy class. A legacy config that
    # omits it while its strategy still overrides ``StrategyBase.declared_basket_etfs()`` is
    # migrated in the trusted parent by ``backfill_basket_declaration_from_strategy`` in
    # ``rivus.application.market_data.closure.basket_declaration`` (a loud, one-time deprecation
    # read at closure-materialization time). Empty for every non-basket config.
    basket_etf_instrument_ids: List[str] = field(default_factory=list)
    # The external (non-bar) field names this run reads,
    # declared by the strategy itself (there is no worldview superset). The engine
    # caller (BacktestExecutor / RealtimeRunner) hands exactly this set to the
    # engine-owned FieldStore, which registers those external FieldDefinitions and no
    # others. Empty ⇒ bars-only.
    required_fields: List[str] = field(default_factory=list)
    # Job-scoped result key prefix. When set, report_writer writes artifacts under
    # backtest_results/{backtest_results_subdir}/{timestamp}/ instead of
    # backtest_results/{strategy_name}/{timestamp}/. Carries the full 3-part scope
    # "{user_id}/{worldview_id}/{job_id}" (mirrors ModelStore). None = strategy_name.
    backtest_results_subdir: Optional[str] = None
    # Owning user for backtest-result persistence. The backtest-result
    # store has no user-less partition, so the report writer requires a real
    # owner. It is normally derived from the first segment of
    # ``backtest_results_subdir`` (worker-dispatched runs); a local-CLI run with
    # no scoped subdir must supply it here (or via ``--user-id``). When both are
    # absent the result write fails loudly.
    user_id: Optional[str] = None
    # Broker account the USER declared at live-engine launch (no default, never
    # filled in for them); validated by ``rivus.application.trading.engines.venue.declaration``
    # before
    # the engine record is written; live only.
    broker_account_id: Optional[str] = None
    # Venue stamped by that same launch-time declaration and persisted on the engine
    # record so a restart never re-selects. Selection-owned: launch overwrites any
    # caller-supplied value. Read via ``resolve_config_execution_venue``.
    selected_execution_venue: Optional[str] = None
    # The (venue, account) the USER declared for this live engine and the
    # policy stamp that marks the declaration as launch-validated. Stamped together by
    # ``rivus.application.trading.engines.venue.declaration``; a row without
    # ``venue_declaration_policy``
    # predates that stamp and is grandfathered (resolved as before, never re-selected).
    execution_venue: Optional[str] = None
    execution_account_id: Optional[str] = None
    venue_declaration_policy: Optional[str] = None
    # Worker-injected job identity + batch/window provenance, produced solely by
    # ``rivus.application.compute.workers.runner._backtest_config`` from the job's own meta row —
    # never caller-supplied (it is in ``RUNTIME_IDENTITY_FIELDS`` and
    # ``WORKER_OWNED_BACKTEST_OVERRIDE_FIELDS``, so a client override is
    # rejected). It is a DECLARED, SERIALIZED field because it is what carries
    # batch/window provenance across the net-isolation seam into the
    # sandbox child, where ``report_writer`` writes the per-result
    # ``manifest.json`` sidecar. Crosses the JSON/subprocess/Batch boundary as a
    # nested dict (emitted by to_dict, coerced back in from_dict via
    # backtest_result_metadata_from_dict). None for a local-CLI run.
    backtest_result_metadata: Optional[BacktestResultMetadata] = None
    # Per-date index membership frozen at launch (index-universe backtests only). Written by the
    # worker from the job's own record, never by a caller.
    universe_membership: Optional[MembershipSchedule] = None

    def __post_init__(self) -> None:
        """Derive primary_frequency from bar_frequencies when not explicitly set.

        The first entry in bar_frequencies is treated as primary_frequency when not set.
        """
        self.extension_settings = _resolve_extension_settings(self.extension_settings)
        if self.bar_source == BarSource.SHARED_STORE:
            raise BarSourceRemovedError(
                "bar_source=shared_store was removed with the standalone shared bar producer; "
                "use engine_built"
            )
        if self.bar_source not in tuple(BarSource):
            raise ConfigValidationError(_unknown_bar_source_message(self.bar_source))
        self.bar_source = BarSource(self.bar_source)
        if self.alpha_definition is not None and not self.worldview_id:
            raise ConfigValidationError(
                "worldview_id is required when alpha_definition is configured"
            )
        if self.primary_frequency is None:
            if not self.bar_frequencies:
                raise ValueError(
                    "bar_frequencies must not be empty when primary_frequency is not set"
                )
            self.primary_frequency = self.bar_frequencies[0]
        # Validate primary_frequency is in bar_frequencies when both are present
        if self.bar_frequencies and self.primary_frequency not in self.bar_frequencies:
            raise ValueError(
                f"primary_frequency {closed_set_text(self.primary_frequency, VALID_FREQUENCIES)} "
                "must be included "
                f"in bar_frequencies {closed_list_text(self.bar_frequencies, VALID_FREQUENCIES)}"
            )

    @classmethod
    def load_from_file(cls, path: str) -> "RivusConfig":
        """
        Load RivusConfig from a JSON file.

        The JSON file should contain a flat object with keys matching
        the RivusConfig field names. The initial_capital field is converted
        from string or number to Decimal.

        Args:
            path: Path to the JSON configuration file.

        Returns:
            RivusConfig instance populated from the file.

        Raises:
            FileNotFoundError: If the config file does not exist.
            json.JSONDecodeError: If the file contains invalid JSON.
            ConfigValidationError: If required fields are missing or invalid.
        """
        file_port = require_local_file_io()
        data = json.loads(file_port.read_bytes(Path(path)))

        return cls.from_dict(data)

    @classmethod
    def from_engine_config(cls, data: JsonMapping) -> "RivusConfig":
        """Construct RivusConfig from an engine launch/meta config dict.

        Strips ENGINE_CONFIG_ENVELOPE_KEYS (not config fields), then parses strictly: any other
        unknown key raises ConfigValidationError.
        """
        return cls.from_dict(
            {k: v for k, v in data.items() if k not in ENGINE_CONFIG_ENVELOPE_KEYS}
        )

    @classmethod
    def from_dict(cls, data: JsonMapping) -> "RivusConfig":
        """
        Construct RivusConfig from a dictionary.

        Handles type coercion for initial_capital (str/int/float -> Decimal)
        and raises ConfigValidationError listing every unknown key.

        Args:
            data: Dictionary of configuration values.

        Returns:
            RivusConfig instance.
        """
        _refuse_removed_keys(data)
        _warn_retired_keys(data)
        _refuse_unknown_keys(data)
        owned = setting_defaults()
        filtered = {
            PERSISTED_KEY_ATTRIBUTES.get(key, key): value
            for key, value in data.items()
            if key in KNOWN_CONFIG_FIELDS and key not in owned
        }
        filtered["extension_settings"] = {key: data[key] for key in owned if key in data}
        _coerce_capital_fields(filtered)
        _coerce_enum_fields(filtered)
        _coerce_rate_and_volume_fields(filtered)
        _coerce_record_fields(filtered)
        _coerce_run_provenance_fields(filtered)
        _coerce_alpha_definition(filtered)

        inferred_reference = _inferred_reference_exchange(filtered)
        inferred_exchange = _inferred_exchange(filtered)
        if inferred_exchange is not None:
            filtered["exchange"] = inferred_exchange
            if inferred_reference is not None:
                filtered["reference_exchange"] = inferred_reference

        return cls(**filtered)

    def _reference_entries_resolved(self) -> List[tuple]:
        """Return ``(raw_id, resolved_id, frequencies)`` for every valid entry.

        ``raw_id`` is exactly as declared in ``reference_instruments`` (a bare
        canonical symbol like ``"BTC"``, or an already-prefixed fetch id).
        ``resolved_id`` is the prefixed data-fetch id bars are actually stored
        under: already-prefixed ids (containing ``":"``) pass through
        byte-identical; a bare canonical id resolves via the shared catalog
        bridge (``require_fetch_id_resolver``, installed as the catalog API's
        ``resolve_fetch_instrument_id``) — the SAME bridge the worker's
        canonical -> fetch-id choke point
        (``rivus.application.market_data.catalog.fetch_resolution.resolve_config_fetch_instruments``)
        uses for ``instruments``/``reference_instruments``. That choke point
        only runs for the backtest/tune config builders; a caller that
        constructs ``RivusConfig`` by another path would otherwise see a
        declared bare id passed straight through, unresolved -- which no
        strategy's ``DataContext.get_raw_bar_field[_or_empty]`` read can ever
        match, since bars are always keyed by the prefixed fetch id.
        Returning the raw string here silently starves every consumer of
        reference bars (reversal/thin-margin vetoes, cross-sectional
        exclusion sets, etc.) with no error at all. Resolution is idempotent
        with any earlier/later resolution and fails loud (no fallback) when
        a bare id has no resolvable fetch id. This is the single place both
        :meth:`reference_instrument_ids` and :meth:`frequencies_for_instrument`
        read from, so the two never disagree on which id names which entry.

        Memoized on ``self`` (see ``_resolved_reference_entries_cache``'s field
        docstring) -- a bare canonical entry's resolution does a real
        catalog-store read, and this method is called once per streamed event
        in the realtime hot loop, not once per config lifetime.
        """
        if self._resolved_reference_entries_cache is not None:
            return self._resolved_reference_entries_cache
        entries: List[tuple] = []
        for ref in self.reference_instruments:
            raw_id: Optional[str] = None
            raw_freqs: Any = None
            if isinstance(ref, str):
                raw_id = ref
            elif isinstance(ref, dict):
                candidate = ref.get("instrument_id")
                if isinstance(candidate, str):
                    raw_id = candidate
                raw_freqs = ref.get("frequencies", ref.get("bar_frequencies"))
            if raw_id is None:
                continue
            if raw_freqs is None:
                frequencies = list(self.bar_frequencies)
            elif isinstance(raw_freqs, list):
                frequencies = list(raw_freqs)
            else:
                raise ConfigValidationError(
                    "reference_instruments entry for "
                    f"{id_text(raw_id, known_instrument_prefixes())} has a non-list "
                    "frequencies/bar_frequencies "
                    f"value: {redact(raw_freqs)}; this is a config data-shape defect, not "
                    "a missing-value case, and must not silently degrade to an "
                    "empty frequency list"
                )
            resolved_id = self._resolve_reference_fetch_id(raw_id, frequencies)
            entries.append((raw_id, resolved_id, frequencies))
        self._resolved_reference_entries_cache = entries
        return entries

    def _resolve_reference_fetch_id(self, raw_id: str, frequencies: List[str]) -> str:
        """Resolve one reference-instrument id to its prefixed data-fetch id.

        Already-prefixed ids (containing ``":"``) pass through byte-identical
        -- a prefixed id names a data client directly and carries no canonical
        catalog key to resolve. A bare canonical id resolves at its own first
        declared frequency (``frequencies`` already applies the config's
        ``bar_frequencies`` fallback), mirroring
        ``rivus.application.market_data.catalog.fetch_resolution._resolve_reference_instruments``'s
        frequency precedence.
        """
        if ":" in raw_id:
            return raw_id
        frequency = frequencies[0] if frequencies else None
        if not frequency:
            raise ConfigValidationError(
                "cannot resolve canonical reference_instruments entry "
                f"{id_text(raw_id, known_instrument_prefixes())} "
                "to a fetch id: no bar frequency available"
            )
        try:
            return require_fetch_id_resolver()(raw_id, frequency)
        except (NoAvailableDataClientError, KeyError) as exc:
            raise ConfigValidationError(
                "cannot resolve canonical reference_instruments entry "
                f"{id_text(raw_id, known_instrument_prefixes())} "
                f"at frequency {closed_set_text(frequency, VALID_FREQUENCIES)} to a fetch id: "
                f"{withheld_text(exc)}"
            ) from None

    @property
    def market_data_exchange(self) -> str:
        """The exchange whose market-data client serves the non-Polymarket bars.

        Read-side normalizer: stored configs carry only ``exchange`` (``okx`` for a rolling
        Polymarket engine reading OKX bars), so the absent field resolves to it unchanged.
        """
        return self.reference_exchange or self.exchange

    def reference_instrument_ids(self) -> List[str]:
        """Return data-only reference instrument ids, deduped in config order.

        Each id is resolved to the prefixed data-fetch id bars are actually
        stored under (see :meth:`_reference_entries_resolved`) -- a bare
        canonical declaration (e.g. ``"BTC"``) never leaks through as an id
        no strategy's bar reads could match.
        """
        ids = [resolved_id for _raw_id, resolved_id, _freqs in self._reference_entries_resolved()]
        return list(dict.fromkeys(ids))

    def _reference_flag_instrument_ids(
        self, selector: Callable[[_ReferenceInstrumentEntry], bool], *, require_all: bool
    ) -> List[str]:
        """Resolved reference ids whose entries match ``selector``."""
        flags: Dict[str, List[bool]] = {}
        for ref in self.reference_instruments:
            entry = _parse_reference_entry(ref, self.bar_frequencies)
            if entry is None or not is_str(entry.instrument_id):
                continue
            flags.setdefault(entry.instrument_id, []).append(selector(entry))
        by_resolved: Dict[str, List[bool]] = {}
        for raw_id, resolved_id, _freqs in self._reference_entries_resolved():
            by_resolved.setdefault(resolved_id, []).extend(flags[raw_id])
        aggregator = all if require_all else any
        ids = [resolved for resolved, declared in by_resolved.items() if aggregator(declared)]
        return list(dict.fromkeys(ids))

    def optional_reference_instrument_ids(self) -> List[str]:
        """Resolved ids of the references the worldview marks ``"optional": true``.

        An optional reference with no bars in the window is an all-NaN series reported on the
        run metadata; every other reference still fails the run.
        """
        # A reference declared twice is optional only when every declaration says so.
        return self._reference_flag_instrument_ids(
            lambda entry: entry.optional_flag is True, require_all=True
        )

    def hedge_reference_instrument_ids(self) -> List[str]:
        """Resolved ids of backtest-only hedge reference entries (``"hedge": true``)."""
        return self._reference_flag_instrument_ids(
            lambda entry: entry.hedge_flag is True, require_all=False
        )

    def drop_reference_instruments(self, resolved_ids: set[str]) -> None:
        """Remove references (by resolved fetch id) the run found no bars for (optional ones
        only)."""
        dropped = resolved_ids
        if not dropped:
            return
        kept_raw = {
            raw_id
            for raw_id, resolved_id, _freqs in self._reference_entries_resolved()
            if resolved_id not in dropped
        }
        self.reference_instruments = [
            ref
            for ref in self.reference_instruments
            if (ref if isinstance(ref, str) else ref["instrument_id"]) in kept_raw
        ]
        self._resolved_reference_entries_cache = None

    @property
    def declares_prediction_universe_filter(self) -> bool:
        """Whether the run's universe is Polymarket's without naming an instrument.

        A declared prediction universe, or a paper run whose universe is the declared wallets'
        positions. The execution-venue selector reads it as
        ``declares_prediction_universe``.
        """

        return bool(self.prediction_universes) or follows_positions_universe(
            self.mode, self.instruments, self.strategy_params
        )

    def benchmark_instrument_id(self) -> Optional[str]:
        """Return the validated prefixed ``benchmark_instrument`` id, or ``None`` when unset."""
        raw = self.benchmark_instrument
        if raw is None or not is_str(raw) or ":" not in raw or raw != raw.strip():
            return None
        prefix, pair = raw.split(":", 1)
        if not prefix.strip() or not pair.strip():
            return None
        return raw

    def benchmark_only_instrument_ids(self) -> List[str]:
        """Return ``[benchmark_instrument]`` when loaded solely for backtest benchmarking.

        Empty when unset, in realtime modes (paper/live/confirm), or already present in
        ``instruments`` or ``reference_instruments`` (a tradable same-symbol benchmark stays
        in the tradable universe and is never benchmark-only).
        """
        bench = self.benchmark_instrument_id()
        if bench is None or ExecutionMode.is_realtime_value(self.mode):
            return []
        if bench in self.instruments or bench in self.reference_instrument_ids():
            return []
        return [bench]

    def all_data_instruments(self) -> List[str]:
        """Return tradable instruments, data-only references, and backtest benchmark, deduped."""
        return list(
            dict.fromkeys(
                [
                    *self.instruments,
                    *self.reference_instrument_ids(),
                    *self.benchmark_only_instrument_ids(),
                ]
            )
        )

    def frequencies_for_instrument(self, instrument_id: str) -> List[str]:
        """Return configured frequencies for an instrument's data fetches.

        Tradable instruments use ``bar_frequencies``. Reference instruments may
        override with ``frequencies`` or ``bar_frequencies`` in their entry.
        ``instrument_id`` may be either an entry's raw declared id (e.g. a
        bare canonical ``"BTC"``) or its resolved prefixed fetch id (e.g.
        ``"okx_perp:BTC-USDT-SWAP"``, what :meth:`reference_instrument_ids`
        and :meth:`all_data_instruments` actually return) -- callers that
        iterate ``all_data_instruments()`` and then look up frequencies by
        that same id must still match the entry, or they'd silently fall
        back to ``bar_frequencies`` for every resolved reference instrument.
        """
        for raw_id, resolved_id, frequencies in self._reference_entries_resolved():
            if instrument_id == raw_id or instrument_id == resolved_id:
                return frequencies
        return list(self.bar_frequencies)

    def feed_delay(self, feed: FeedId) -> int:
        """Seconds ``feed`` lags its stamps in this run; 0 (not modelled) when none is declared."""
        return self.feed_delay_seconds.get(feed, 0)

    def effective_prediction_dense_bars(self) -> bool:
        if self.prediction_dense_bars is not None:
            return self.prediction_dense_bars
        return self.mode == ExecutionMode.BACKTEST

    def _venue_declaration_errors(self) -> List[str]:
        """Consistency of the venue declaration; empty for a row with no declaration at all.

        ``validate`` also runs on stored rows at boot, restart and takeover, so the
        declaration is required only where the launch stamped it. Rows that predate the
        stamp still validate, but a live engine build refuses them. A declaration field
        WITHOUT the stamp was never validated by launch and is refused.
        """
        if self.venue_declaration_policy is None:
            if self.execution_venue is not None or self.execution_account_id is not None:
                return [
                    "execution_venue / execution_account_id require venue_declaration_policy: "
                    "only the launch-time declaration may set them"
                ]
            return []
        if self.venue_declaration_policy != VENUE_DECLARATION_POLICY:
            return [
                f"venue_declaration_policy must be {VENUE_DECLARATION_POLICY!r} or unset, "
                f"got {closed_set_text(self.venue_declaration_policy, (VENUE_DECLARATION_POLICY,))}"
            ]
        if not ExecutionMode.routes_to_venue_value(self.mode):
            return [
                "venue_declaration_policy is live-only; mode "
                f"{closed_set_text(self.mode, VALID_MODES)} declares no venue"
            ]
        venue_values = list(require_venue_descriptors().declarable())
        if self.execution_venue not in venue_values:
            return [
                f"execution_venue must be one of {venue_values}, got "
                f"{closed_set_text(self.execution_venue, venue_values)}"
            ]
        if not self.execution_account_id or not self.execution_account_id.strip():
            return ["execution_venue requires execution_account_id (no default account)"]
        route = require_venue_descriptors().route(VenueId(self.execution_venue))
        errors: List[str] = []
        if self.exchange != route.exchange:
            errors.append(
                f"exchange {closed_set_text(self.exchange, valid_exchanges())} contradicts "
                "execution_venue "
                f"{self.execution_venue!r} (expects {route.exchange!r})"
            )
        if self.selected_execution_venue != route.execution_venue:
            errors.append(
                "selected_execution_venue "
                f"{closed_set_text(self.selected_execution_venue, venue_values)} contradicts "
                f"execution_venue {self.execution_venue!r} (expects "
                f"{route.execution_venue!r})"
            )
        if self.broker_account_id != self.execution_account_id:
            errors.append(
                f"broker_account_id {redact(self.broker_account_id)} contradicts "
                f"execution_account_id {redact(self.execution_account_id)}"
            )
        return errors

    def validate(self) -> None:
        """
        Validate the configuration for completeness and correctness.

        Raises:
            ConfigValidationError: If any validation check fails.
        """
        errors: List[str] = []
        errors.extend(self._mode_errors())
        stamp_error = stamp_consistency_error(
            exchange=self.exchange,
            instruments=self.instruments,
            selected_execution_venue=self.selected_execution_venue,
            declares_prediction_universe=self.declares_prediction_universe_filter,
        )
        if stamp_error is not None:
            errors.append(stamp_error)
        errors.extend(self._venue_declaration_errors())
        errors.extend(self._broker_and_reference_exchange_errors())
        errors.extend(self._exchange_errors())
        errors.extend(self._fill_model_errors())
        errors.extend(self._participation_and_policy_errors())
        extension = installed_extension()
        if extension is not None:
            errors.extend(extension.setting_errors(self, stamp_error))
        errors.extend(self._prediction_data_source_errors())
        errors.extend(self._prediction_universe_errors())
        errors.extend(self._instrument_errors())
        errors.extend(self._reference_instrument_errors())
        errors.extend(self._benchmark_instrument_errors())
        errors.extend(self._identity_errors())
        errors.extend(self._fee_and_slippage_errors())
        errors.extend(self._venue_fee_rate_errors())
        errors.extend(self._perp_funding_errors())
        errors.extend(self._watchdog_errors())
        errors.extend(self._backtest_required_errors())
        errors.extend(self._results_subdir_errors())
        errors.extend(self._declared_closure_errors())

        if errors:
            raise ConfigValidationError(
                f"RivusConfig validation failed with {len(errors)} error(s):\n"
                + "\n".join(f"  - {e}" for e in errors)
            )

    def _mode_errors(self) -> List[str]:
        """Capacity of the mode and the live-only platform checks that hang off it."""
        errors: List[str] = []
        routes_to_venue = ExecutionMode.routes_to_venue_value(self.mode)
        is_realtime = ExecutionMode.is_realtime_value(self.mode)
        if self.max_position_usd is not None and not self.max_position_usd > 0:
            errors.append(f"max_position_usd must be > 0 or None, got {self.max_position_usd}")

        # Mode. An empty or unknown mode is reported here and then has no capability: it neither
        # routes to a venue, nor runs realtime, nor is a backtest, so each mode-gated check below
        # treats it as it always did.
        if not self.mode:
            errors.append("mode is required (paper or live)")
        elif self.mode not in VALID_MODES:
            errors.append(
                f"mode must be one of {VALID_MODES}, got: {closed_set_text(self.mode, VALID_MODES)}"
            )

        if routes_to_venue:
            # Platform ceiling (live only): a permissive backtest limits dict must not reach a
            # live engine. The typed refusal names the limit.
            ceiling = live_limits_ceiling_refusal(self.limits)
            if ceiling is not None:
                errors.append(ceiling.message)
        if self.bar_source is BarSource.SHARED_STREAM and self.mode and not is_realtime:
            # The stream is the live feed. A backtest reads stored bars, so asking
            # for it is a misconfiguration to refuse here, not to ignore.
            errors.append(
                "bar_source=shared_stream is for paper or live engines, got mode "
                f"{closed_set_text(self.mode, VALID_MODES)}"
            )
        return errors

    def _broker_and_reference_exchange_errors(self) -> List[str]:
        """A broker account is live-only; polymarket venue mixing; reference exchange wiring."""
        errors: List[str] = []
        routes_to_venue = ExecutionMode.routes_to_venue_value(self.mode)
        if not routes_to_venue and self.broker_account_id is not None:
            errors.append(
                "broker_account_id is live-only; mode "
                f"{closed_set_text(self.mode, VALID_MODES)} never places real orders"
            )
        # Two Polymarket venues in one config: the resolver would pick the Polymarket path for
        # the whole config and silently route the ``polymarket_us:`` ids over the
        # international adapter.
        if any(is_refused_instrument(i) for i in self.instruments) and any(
            is_family_head_instrument(i) for i in self.instruments
        ):
            errors.append(
                "instruments mix 'polymarket:' and 'polymarket_us:' ids; they are different "
                "venues: use one per config"
            )
        if self.reference_exchange and (
            self.exchange != require_venue_descriptors().family_exchange()
            or self.reference_exchange not in require_venue_descriptors().market_data_exchanges()
        ):
            errors.append(
                f"reference_exchange {closed_set_text(self.reference_exchange, valid_exchanges())} "
                "is only valid for exchange "
                f"'polymarket' and must name a market-data exchange; got exchange "
                f"{closed_set_text(self.exchange, valid_exchanges())}"
            )
        elif self.reference_exchange and not any(
            require_venue_descriptors().venue_for_prefix(inst.split(":", 1)[0])
            == self.reference_exchange
            for inst in set(self.reference_instrument_ids()) - set(self.instruments)
        ):
            # A label with no feed behind it must not satisfy the geo capability check.
            errors.append(
                f"reference_exchange {closed_set_text(self.reference_exchange, valid_exchanges())} "
                "needs at least one declared "
                "reference instrument served by that exchange"
            )
        return errors

    def _exchange_errors(self) -> List[str]:
        """The traded exchange is set, known, launchable, and fits the mode and instruments."""
        if not self.exchange:
            return [
                "exchange must be set explicitly (one of "
                f"{'/'.join(valid_exchanges())}); no silent default"
            ]
        if self.exchange == RETIRED_NBA_EXCHANGE:
            return [RETIRED_NBA_EXCHANGE_MESSAGE]
        if self.exchange not in valid_exchanges():
            return [
                f"exchange must be one of {valid_exchanges()}, got: "
                f"{closed_set_text(self.exchange, valid_exchanges())}"
            ]
        # A venue adapter exists but no permit-gated launch path does. Refused in
        # every mode so no engine, backtest or paper run can reach it.
        refusal = require_venue_descriptors().config_launch_refusal(self.exchange)
        if refusal is not None:
            return [refusal]

        if self.exchange == PREFIX_ROUTED_EXCHANGE:
            return self._prefix_routed_exchange_errors()
        if self.exchange == family_exchange():
            return self._family_exchange_errors()
        if self.exchange == "robinhood":
            return self._broker_exchange_errors()
        return []

    def _prefix_routed_exchange_errors(self) -> List[str]:
        """The prefix-routed sentinel is backtest-only over prefix-routable instruments."""

        errors: List[str] = []
        is_backtest = self.mode == ExecutionMode.BACKTEST
        # The prefix-routed sentinel is backtest-only and legitimate ONLY
        # when every instrument is served by the source-backed router;
        # paper/live need a real execution venue. Fail loud rather than
        # silently accept.
        if not is_backtest:
            errors.append(
                f"exchange '{PREFIX_ROUTED_EXCHANGE}' is a backtest-only sentinel; "
                f"mode {closed_set_text(self.mode, VALID_MODES)} requires a real execution "
                "venue"
            )
        elif self.instruments and not all_instruments_prefix_routable(self.instruments):
            errors.append(
                f"exchange '{PREFIX_ROUTED_EXCHANGE}' requires every instrument to be "
                "prefix-routable (A-share / US-equity / crypto families); "
                f"got: {ids_text(self.instruments, known_instrument_prefixes())}"
            )
        return errors

    def _family_exchange_errors(self) -> List[str]:
        """The Polymarket family exchange is derived for an all-Polymarket universe."""

        errors: List[str] = []
        is_backtest = self.mode == ExecutionMode.BACKTEST
        # Derived for an all-Polymarket universe; inert at runtime. Reject any other instrument
        # rather than let the label lie.

        # Data-only reference instruments may belong to the declared reference venue.
        reference_only = (
            set(self.reference_instrument_ids()) | set(self.benchmark_only_instrument_ids())
        ) - set(self.instruments)
        non_family = [
            inst
            for inst in self.all_data_instruments()
            if not is_family_instrument(inst)
            and not (
                inst in reference_only
                and require_venue_descriptors().venue_for_prefix(inst.split(":", 1)[0])
                == self.reference_exchange
            )
        ]
        if non_family:
            errors.append(
                f"exchange '{family_exchange()}' requires every data instrument "
                "(instruments and reference instruments) to be a Polymarket "
                "id; got non-Polymarket instrument(s): "
                f"{ids_text(non_family, known_instrument_prefixes())}"
            )
        # Schedule-driven consumers on the registry are not built:
        # a sport-specific id under 'polymarket' would arm no per-game wiring in
        # paper/live, so it stays backtest-only until then.
        sport_ids = [
            inst
            for inst in self.all_data_instruments()
            if is_family_instrument(inst) and not inst.startswith("polymarket:")
        ]
        if sport_ids and not is_backtest:
            errors.append(
                f"exchange '{family_exchange()}' with sport-specific ids "
                f"{ids_text(sport_ids, known_instrument_prefixes())} "
                f"is backtest-only; mode {closed_set_text(self.mode, VALID_MODES)} has no "
                "schedule-driven "
                "wiring for this sport yet"
            )
        return errors

    def _broker_exchange_errors(self) -> List[str]:
        """Robinhood trades US equities in paper or live only."""
        errors: List[str] = []
        is_realtime = ExecutionMode.is_realtime_value(self.mode)
        # Robinhood has no backtest data path of its own --
        # backtests over a US-equity universe use the prefix-routed
        # sentinel above, never exchange="robinhood". And Robinhood can
        # only trade US equities: check the narrower
        # us_equity_instrument_prefixes() set, not
        # all_instruments_prefix_routable (which also accepts A-share /
        # crypto prefixes Robinhood cannot execute).
        if not is_realtime:
            errors.append(
                "exchange 'robinhood' has no backtest data path; mode must be "
                f"'paper' or 'live', got: {closed_set_text(self.mode, VALID_MODES)}"
            )
        elif self.instruments:
            non_equity = [
                inst
                for inst in self.instruments
                if inst.partition(":")[0] not in us_equity_instrument_prefixes()
                and inst.partition(":")[0] != "us_equity"
            ]
            if non_equity:
                errors.append(
                    "exchange 'robinhood' requires every instrument to be "
                    "US-equity prefix-routable; got non-equity instrument(s): "
                    f"{ids_text(non_equity, known_instrument_prefixes())}"
                )

        return errors

    def _fill_model_errors(self) -> List[str]:
        """Stop fill model, fill volume basis, market-rule policy and partial-remainder policy."""
        errors: List[str] = []
        is_realtime = ExecutionMode.is_realtime_value(self.mode)
        # Stop fill model. from_dict coerces; a direct construction can pass anything.
        if not isinstance(self.stop_fill_model, StopFillModel):  # direct-construction guard
            errors.append(
                f"stop_fill_model must be one of {[m.value for m in StopFillModel]}, "
                f"got: {closed_set_text(self.stop_fill_model, [m.value for m in StopFillModel])}"
            )
        elif self.stop_fill_model is not StopFillModel.LEGACY_STOP_LIMIT and is_realtime:
            errors.append(
                f"stop_fill_model {self.stop_fill_model.value!r} is a backtest-only setting "
                f"and cannot be honoured in mode {self.mode!r}: paper/live do not read it."
            )

        # Fill volume basis. from_dict coerces; a direct construction can pass anything.
        if not isinstance(self.fill_volume_basis, FillVolumeBasis):  # direct-construction guard
            errors.append(
                f"fill_volume_basis must be one of {[m.value for m in FillVolumeBasis]}, "
                "got: "
                f"{closed_set_text(self.fill_volume_basis, [m.value for m in FillVolumeBasis])}"
            )
        elif self.fill_volume_basis is not FillVolumeBasis.TOTAL and is_realtime:
            errors.append(
                f"fill_volume_basis {self.fill_volume_basis.value!r} is a backtest-only setting "
                f"and cannot be honoured in mode {self.mode!r}: paper/live do not read it."
            )

        if type(self.limit_fill_policy) is not LimitFillPolicy:  # direct-construction guard
            errors.append(
                f"limit_fill_policy must be one of {[m.value for m in LimitFillPolicy]}, "
                "got: "
                f"{closed_set_text(self.limit_fill_policy, [m.value for m in LimitFillPolicy])}"
            )
        elif self.limit_fill_policy is not LimitFillPolicy.TOUCH and (
            ExecutionMode.routes_to_venue_value(self.mode)
        ):
            errors.append(
                f"limit_fill_policy {self.limit_fill_policy.value!r} applies to simulated fills "
                f"only and cannot be honoured in mode {self.mode!r}: live/confirm venues decide "
                "their own book matching."
            )

        # Market-rule policy: an unknown name is refused here, at config time, not
        # minutes later inside EngineConfig; the worker's source stamp is a closed set too.

        if self.market_rule_policy not in VALID_MARKET_RULE_POLICIES:
            errors.append(
                "market_rule_policy must be one of "
                f"{closed_list_text(VALID_MARKET_RULE_POLICIES, VALID_MARKET_RULE_POLICIES)}, got: "
                f"{closed_set_text(self.market_rule_policy, list(VALID_MARKET_RULE_POLICIES))}"
            )
        if (
            self.market_rule_policy_source is not None
            and self.market_rule_policy_source not in STAMPED_SOURCES
        ):
            errors.append(
                "market_rule_policy_source must be one of "
                f"{closed_list_text(STAMPED_SOURCES, STAMPED_SOURCES)} or unset, "
                f"got: {closed_set_text(self.market_rule_policy_source, list(STAMPED_SOURCES))}"
            )

        if type(self.order_sizing_mark) is not OrderSizingMark:  # direct-construction guard
            errors.append(
                f"order_sizing_mark must be one of {[m.value for m in OrderSizingMark]}, got: "
                f"{closed_set_text(self.order_sizing_mark, [m.value for m in OrderSizingMark])}"
            )

        # Partial-remainder policy. REST is backtest-only: a resting remainder's bookkeeping (which
        # orders are closes, capped to the position) is checkpointed by the queue now, but REST
        # stays backtest-only until paper wiring (state_manager restore end to end, WAL replay) is
        # tested; in live and confirm the venue decides what a remainder does.
        if self.partial_remainder_policy is PartialRemainderPolicy.REST and (
            ExecutionMode.is_realtime_value(self.mode)
        ):
            errors.append(
                "partial_remainder_policy 'rest' is a backtest-only setting and cannot be "
                "honoured in paper, live or confirm: use 'drop' there."
            )
        return errors

    def _participation_and_policy_errors(self) -> List[str]:
        """Thin-bar fill modelling, participation rate and limit_retreat-only knobs."""
        errors: List[str] = []
        is_realtime = ExecutionMode.is_realtime_value(self.mode)
        # Thin-bar fill modelling: range-checked once by validate_participation_rate;
        # declared in backtest only.
        if self.max_participation_rate is not None:
            try:
                validate_participation_rate(self.max_participation_rate)
            except ValueError as exc:
                errors.append(f"max_participation_rate is invalid: {withheld_text(exc)}")
        if self.thin_bar_min_volume is not None and not self.thin_bar_min_volume >= 0:
            errors.append(
                f"thin_bar_min_volume must be >= 0, got {redact(self.thin_bar_min_volume)}"
            )
        if is_realtime and self.thin_bar_min_volume is not None:
            errors.append(
                f"thin_bar_min_volume cannot be declared in mode {self.mode!r}: declared values "
                "are refused in paper/live; paper uses the exchange defaults."
            )
        # The rate is the strategy's own declaration (default 1, no exchange cap): paper simulates
        # fills so it may carry it; venue-routed modes (live, confirm) never do.
        venue_rate_refusal = venue_routed_participation_refusal(
            self.mode, self.max_participation_rate
        )
        if venue_rate_refusal is not None:
            errors.append(venue_rate_refusal)
        if self.max_participation_rate_by_prefix is not None:
            try:
                normalize_max_participation_rate_by_prefix(self.max_participation_rate_by_prefix)
            except ValueError as exc:
                errors.append(f"max_participation_rate_by_prefix is invalid: {withheld_text(exc)}")
            if ExecutionMode.routes_to_venue_value(self.mode):
                errors.append(
                    f"max_participation_rate_by_prefix cannot be declared in mode "
                    f"{ExecutionMode(str(self.mode)).value!r}: venue fills are not simulated, "
                    "so per-prefix participation caps apply to backtest and paper only."
                )

        # limit_retreat-only knobs: a non-default value under any other execution policy
        # is read by nothing, so refuse it instead of echoing an inert setting.
        if self.execution_policy != "limit_retreat":
            inactive = sorted(
                name
                for name in LIMIT_RETREAT_ONLY_FIELDS
                if getattr(self, name) != self.__dataclass_fields__[name].default
            )
            if inactive:
                valid_policies = EXECUTION_POLICIES
                errors.append(
                    f"{', '.join(inactive)} only take effect when execution_policy is "
                    "'limit_retreat', got execution_policy="
                    f"{closed_set_text(self.execution_policy, valid_policies)}"
                    ": remove them or switch the policy."
                )
        return errors

    def _prediction_data_source_errors(self) -> List[str]:
        """The Polymarket bar data source, and the CLOB baseline's research-only restriction."""
        errors: List[str] = []
        routes_to_venue = ExecutionMode.routes_to_venue_value(self.mode)

        if self.prediction_data_source not in VALID_BAR_DATA_SOURCES:
            errors.append(
                "polymarket_data_source must be one of "
                f"{VALID_BAR_DATA_SOURCES}, got: "
                f"{closed_set_text(self.prediction_data_source, VALID_BAR_DATA_SOURCES)}"
            )
        # The CLOB baseline emits deliberately degenerate (flat OHLC, zero-volume) approximate
        # bars — valid for backtest/paper research only, NEVER for a real-money live run, never
        # valid input for strategy evaluation or promotion decisions. Enforce that in code rather
        # than trusting operator discipline, since a config copy-paste into a live run would
        # otherwise silently seed indicators with fake bars.
        elif self.prediction_data_source == BAR_DATA_SOURCE_CLOB_BASELINE and routes_to_venue:
            errors.append(
                "polymarket_data_source 'clob_baseline' is an approximate research "
                "baseline (degenerate flat/zero-volume bars) and must not be used with "
                "mode 'live'; use 'live' or 'rivus' for real trading"
            )
        return errors

    def _prediction_universe_errors(self) -> List[str]:
        """NBA schedule-driven and game_market prediction-universe declarations."""
        errors: List[str] = []
        # Instruments — allowed to be empty when:
        #   1. prediction_universes is populated (runner resolves universe at backtest start), OR
        #   2. an nba prediction universe in paper/live: the NBA feed is schedule-driven and
        #      discovers
        #      the configured game types each cycle at runtime; instruments are resolved
        #      dynamically, not baked into the config. NOT allowed for backtest — a backtest
        #      needs explicit instruments and must fail loudly rather than run zero-signal.
        #   3. prediction_universe_preresolved: a trusted parent already resolved the
        #      universe and cleared prediction_universes (independent-batch child).
        #      An empty instrument list is a 0-trade skipped window, not invalid input.
        #   4. a paper run declaring ``positions_wallets``: the universe is the wallets' current
        #      positions, registered at runtime on first sight of a snapshot.
        _nba_schedule_driven = is_schedule_driven(self.mode, self.prediction_universes)
        # A schedule-driven NBA run must name the game types it trades. The feed discovers
        # the day's games itself, so ``nba_feed_game_types`` is the only statement of that
        # selection, and it has NO default: the old silent "playoff" made a regular-season
        # engine look idle instead of misconfigured.
        if _nba_schedule_driven:
            try:
                nba_feed_game_types_from_params(self.strategy_params)
            except NbaFeedGameTypesError as exc:
                errors.append(str(exc))
        errors.extend(self._game_market_universe_errors())
        return errors

    def _game_market_universe_errors(self) -> List[str]:
        """Validation of ``asset_class='game_market'`` universe filters and feed boundaries."""
        errors: List[str] = []
        # A game_market run discovers its games from a feed. One engine carries one game feed,
        # so mixing game_market with any other prediction universe, static instruments, or a
        # reference feed is refused; line markets (spreads/totals) stay backtest-only.
        _game_market_feed = declares_game_market(self.mode, self.prediction_universes)
        if _game_market_feed:
            if ExecutionMode.requires_order_approval_value(self.mode):
                errors.append(
                    "game_market prediction universes do not support mode 'confirm': "
                    "Polymarket has no order-approval confirm execution path"
                )
            if self.exchange and self.exchange != family_exchange():
                errors.append(
                    "a game_market prediction universe requires exchange "
                    f"{family_exchange()!r}, got "
                    f"{closed_set_text(self.exchange, valid_exchanges())}"
                )
            if not all(
                declared_kind(filt) is PredictionUniverseKind.GAME_MARKET
                for filt in self.prediction_universes
            ):
                errors.append(
                    "a game_market prediction universe cannot share one engine with another "
                    "prediction universe: the engine's feed would serve only the game markets"
                )
            if self.instruments:
                errors.append(
                    "a game_market prediction universe cannot share one engine with static "
                    "instruments: the engine's feed serves only the discovered game markets"
                )
            if self.reference_instruments:
                errors.append(
                    "a game_market prediction universe cannot declare reference_instruments: "
                    "the engine's feed serves only the discovered game markets"
                )
            if self.reference_exchange:
                errors.append(
                    "a game_market prediction universe cannot declare reference_exchange: "
                    "the engine's feed serves only the discovered game markets"
                )
        for filt in self.prediction_universes:
            if declared_kind(filt) is not PredictionUniverseKind.GAME_MARKET:
                continue
            try:
                parse_game_market_league(filt.get("league"))
            except ValueError as exc:
                errors.append(str(exc))
            try:
                market_types = parse_game_market_types(filt.get("market_types"))
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if _game_market_feed and any(mt is not GameMarketType.MONEYLINE for mt in market_types):
                errors.append(
                    "game_market line markets (spreads/totals) are backtest-only: "
                    "paper/live feeds track moneyline markets only"
                )
        return errors

    def _instrument_errors(self) -> List[str]:
        """The instrument list: empty unless a universe supplies it, and its id format."""
        errors: List[str] = []
        _nba_schedule_driven = is_schedule_driven(self.mode, self.prediction_universes)
        _preresolved_empty_universe = bool(self.prediction_universe_preresolved)
        live = ExecutionMode.routes_to_venue_value(self.mode)
        untradable = require_venue_descriptors().data_only_prefixes() if live else frozenset()

        if (
            not self.instruments
            and not self.prediction_universes
            and not _nba_schedule_driven
            and not _preresolved_empty_universe
            and not follows_positions_universe(self.mode, self.instruments, self.strategy_params)
        ):
            errors.append("instruments list must not be empty")
        else:
            for inst in self.instruments:
                if not isinstance(inst, str) or ":" not in inst:
                    errors.append(
                        "instrument must be in 'exchange:PAIR' format, got: "
                        f"{id_text(inst, known_instrument_prefixes())}"
                    )
                    continue
                if inst.partition(":")[0] in untradable:
                    errors.append(
                        f"{id_text(inst, known_instrument_prefixes())} names price data only, not "
                        "something a live bot can trade; a swap is okx_perp:<contract>"
                    )
                if live and _is_sized_in_dollars(inst):
                    errors.append(
                        "This bot cannot trade "
                        f"{id_text(inst, known_instrument_prefixes())}, because its size is in "
                        "dollars. Use the contract in USDT, like BTC-USDT-SWAP."
                    )
                if self.exchange == "binance":
                    prefix, feedcode = inst.split(":", 1)
                    valid_prefixes = {"binance_spot", "binance_um", "binance_perp"}
                    if prefix not in valid_prefixes:
                        errors.append(
                            "binance instruments must use one of "
                            f"{sorted(valid_prefixes)}, got: "
                            f"{id_text(inst, known_instrument_prefixes())}"
                        )
                    if not feedcode or "-" in feedcode or "/" in feedcode:
                        errors.append(
                            "binance instruments must use native symbols without "
                            "separators, e.g. binance_spot:BTCUSDT, got: "
                            f"{id_text(inst, known_instrument_prefixes())}"
                        )
        if self.mode != ExecutionMode.BACKTEST:
            line_ids = [
                inst
                for inst in self.all_data_instruments()
                if is_game_state_instrument(inst) and is_line_market_slug(game_slug(inst))
            ]
            if line_ids:
                errors.append(
                    "polymarket_sports line markets (spreads/totals) are backtest-only: "
                    f"{ids_text(line_ids, known_instrument_prefixes())} cannot be declared in "
                    f"mode {closed_set_text(self.mode, VALID_MODES)}"
                )
        return errors

    def _reference_instrument_errors(self) -> List[str]:
        """Each reference instrument entry's shape, id and frequencies."""
        errors: List[str] = []
        for idx, ref in enumerate(self.reference_instruments):
            entry = _parse_reference_entry(ref, self.bar_frequencies)
            if entry is None:
                errors.append(
                    "reference_instruments entries must be strings or objects, "
                    f"got entry {idx}: {type(ref).__name__}"
                )
                continue
            if not is_bool(entry.optional_flag):
                errors.append("reference_instruments optional flags must be booleans")
            if not is_bool(entry.hedge_flag):
                errors.append("reference_instruments hedge flags must be booleans")
            elif entry.hedge_flag is True and self.mode != ExecutionMode.BACKTEST:
                errors.append(
                    "reference_instruments hedge=true is backtest-only: cannot be "
                    f"declared in mode {closed_set_text(self.mode, VALID_MODES)}"
                )
            if not is_str(entry.instrument_id) or ":" not in entry.instrument_id:
                errors.append(
                    "reference_instruments entries must name an instrument in "
                    f"'exchange:PAIR' format, got entry {idx}: "
                    f"{id_text(entry.instrument_id, known_instrument_prefixes())}"
                )
            if not is_list(entry.raw_frequencies) or not entry.raw_frequencies:
                errors.append(
                    "reference_instruments entries must have a non-empty list of "
                    f"frequencies, got entry {idx}: {redact(entry.raw_frequencies)}"
                )
                continue
            for freq in entry.raw_frequencies:
                if freq not in VALID_FREQUENCIES:
                    errors.append(
                        f"reference_instruments entry {idx} frequency "
                        f"{bar_frequency_text(freq, VALID_FREQUENCIES)} is "
                        f"not valid. Valid: {VALID_FREQUENCIES}"
                    )
        return errors

    def _benchmark_instrument_errors(self) -> List[str]:
        """Validate optional ``benchmark_instrument`` id shape; allowed in every mode."""
        if self.benchmark_instrument is None:
            return []
        if self.benchmark_instrument_id() is None:
            return [
                "benchmark_instrument must be in 'exchange:PAIR' format, got: "
                f"{id_text(self.benchmark_instrument, known_instrument_prefixes())}"
            ]
        return []

    def _identity_errors(self) -> List[str]:
        """Strategy name, alpha worldview, capital, bar frequencies and log level."""
        errors: List[str] = []
        # Strategy
        if not self.strategy_name:
            errors.append("strategy_name is required")

        if self.alpha_definition is not None and not self.worldview_id:
            errors.append("worldview_id is required when alpha_definition is configured")

        # Monthly contribution and initial capital
        if self.monthly_contribution is not None and (
            not self.monthly_contribution.is_finite() or self.monthly_contribution <= 0
        ):
            errors.append(
                f"monthly_contribution must be positive, got: {redact(self.monthly_contribution)}"
            )
        if self.monthly_contribution is not None:
            if not self.initial_capital.is_finite() or self.initial_capital < 0:
                errors.append(
                    f"initial_capital must be non-negative with monthly_contribution, "
                    f"got: {redact(self.initial_capital)}"
                )
        elif not self.initial_capital.is_finite() or self.initial_capital <= 0:
            errors.append(f"initial_capital must be positive, got: {redact(self.initial_capital)}")

        # Bar frequencies
        if not self.bar_frequencies:
            errors.append("bar_frequencies must not be empty")
        else:
            for freq in self.bar_frequencies:
                if freq not in VALID_FREQUENCIES:
                    named = bar_frequency_text(freq, VALID_FREQUENCIES)
                    errors.append(f"bar frequency {named} is not valid. Valid: {VALID_FREQUENCIES}")

        # Log level
        valid_log_levels = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
        if self.log_level.upper() not in valid_log_levels:
            errors.append(
                f"log_level must be one of {valid_log_levels}, got: "
                f"{closed_set_text(self.log_level, valid_log_levels)}"
            )
        return errors

    def _fee_and_slippage_errors(self) -> List[str]:
        """Fees, slippage and feed delays."""
        errors: List[str] = []
        # Fees and slippage. These are required execution params for every mode
        # (paper/live/backtest). A ``None`` here means a launcher persisted a
        # config missing the param (historically ``config_params.get("slippage_bps")``
        # returning null) — fail loud naming the field rather than raising a bare
        # ``TypeError`` on the ``None < 0`` comparison that would surface as an
        # opaque engine crash ~2s after launch. fees_bps/slippage_bps are the ONLY
        # fields with an explicit ``is None`` branch in validate(); every other
        # required numeric treats ``None`` as a caller bug, not a tolerated value.
        if self.fees_bps is None:
            errors.append("fees_bps is required but was null (no execution cost model)")
        elif self.fees_bps < 0:
            errors.append(f"fees_bps must be non-negative, got: {self.fees_bps}")
        if self.slippage_bps is None:
            errors.append("slippage_bps is required but was null (no execution cost model)")
        elif self.slippage_bps < 0:
            errors.append(f"slippage_bps must be non-negative, got: {self.slippage_bps}")
        if self.fee_model_by_prefix is not None:
            try:
                normalize_fee_model_by_prefix(self.fee_model_by_prefix)
            except ValueError as exc:
                errors.append(f"fee_model_by_prefix is invalid: {withheld_text(exc)}")
        if self.slippage_bps_by_prefix is not None:
            try:
                normalize_slippage_bps_by_prefix(self.slippage_bps_by_prefix)
            except ValueError as exc:
                errors.append(f"slippage_bps_by_prefix is invalid: {withheld_text(exc)}")
        for feed, delay_seconds in self.feed_delay_seconds.items():
            try:
                check_feed_delay_seconds(feed, delay_seconds)
            except ValueError as exc:
                errors.append(f"feed_delay_seconds: {exc}")
        if self.mode != ExecutionMode.BACKTEST and any(self.feed_delay_seconds.values()):
            errors.append("feed_delay_seconds models a backtest; paper and live see the real feed")
        return errors

    def _venue_fee_rate_errors(self) -> List[str]:
        """min/assumed venue fee rates: type, range, schedule model and mode."""
        errors: List[str] = []
        is_realtime = ExecutionMode.is_realtime_value(self.mode)
        if self.min_venue_fee_rate is not None:
            if self.fee_model is None or self.fee_model.kind is not FeeModelKind.VENUE_SCHEDULE:
                errors.append("min_venue_fee_rate requires fee_model.kind venue_schedule")
            if isinstance(self.min_venue_fee_rate, bool) or not isinstance(
                self.min_venue_fee_rate, (int, float)
            ):
                errors.append(
                    f"min_venue_fee_rate must be a number, got: {redact(self.min_venue_fee_rate)}"
                )
            elif not 0 <= self.min_venue_fee_rate < 1:
                errors.append(
                    f"min_venue_fee_rate must be in [0, 1), got: {self.min_venue_fee_rate}"
                )
        if self.assumed_venue_fee_rate is not None:
            if self.fee_model is None or self.fee_model.kind is not FeeModelKind.VENUE_SCHEDULE:
                errors.append("assumed_venue_fee_rate requires fee_model.kind venue_schedule")
            if isinstance(self.assumed_venue_fee_rate, bool) or not isinstance(
                self.assumed_venue_fee_rate, (int, float)
            ):
                errors.append(
                    "assumed_venue_fee_rate must be a number, got: "
                    f"{redact(self.assumed_venue_fee_rate)}"
                )
            elif not 0 <= self.assumed_venue_fee_rate < 1:
                errors.append(
                    f"assumed_venue_fee_rate must be in [0, 1), got: {self.assumed_venue_fee_rate}"
                )
        if self.assumed_venue_fee_rate is not None and is_realtime:
            errors.append(
                "assumed_venue_fee_rate is backtest-only (a counterfactual cost basis); "
                f"mode {closed_set_text(self.mode, VALID_MODES)} prices from captured schedules"
            )
        return errors

    def _perp_funding_errors(self) -> List[str]:
        """charge_perp_funding is a backtest-only boolean over funding-supported perps."""
        errors: List[str] = []
        is_backtest = self.mode == ExecutionMode.BACKTEST
        if not isinstance(self.charge_perp_funding, bool):
            errors.append(
                f"charge_perp_funding must be a boolean, got: {redact(self.charge_perp_funding)}"
            )
        elif self.charge_perp_funding:
            if not is_backtest:
                errors.append(
                    "charge_perp_funding applies to backtests only; mode "
                    f"{closed_set_text(self.mode, VALID_MODES)} "
                    "would ignore it"
                )
            unsupported = [i for i in self.instruments if is_unsupported_funding_perp(i)]
            if unsupported:
                errors.append(
                    "charge_perp_funding has no funding history for "
                    f"{ids_text(unsupported, known_instrument_prefixes())} (OKX perps only); "
                    "refusing to charge them zero"
                )
        return errors

    def _watchdog_errors(self) -> List[str]:
        """Maker fee, live-gap alert, feed-silence thresholds and the NBA coverage share."""
        errors: List[str] = []
        # fees_maker_bps: optional -- None means the venue has no separate
        # maker rate and resolves to fees_bps (see resolved_maker_fees_bps).
        # Only validate the range when it is actually set.
        if self.fees_maker_bps is not None and self.fees_maker_bps < 0:
            errors.append(f"fees_maker_bps must be non-negative, got: {self.fees_maker_bps}")
        if self.live_gap_alert_minutes is not None and self.live_gap_alert_minutes <= 0:
            errors.append(
                "live_gap_alert_minutes must be null or positive, "
                f"got: {self.live_gap_alert_minutes}"
            )
        if (
            self.feed_silence_threshold_seconds is not None
            and self.feed_silence_threshold_seconds <= 0
        ):
            errors.append(
                "feed_silence_threshold_seconds must be null or positive, "
                f"got: {self.feed_silence_threshold_seconds}"
            )
        elif (
            self.feed_silence_threshold_seconds is not None
            and self.feed_silence_threshold_seconds < DEFAULT_MARKET_FRAME_WATCHDOG_SECONDS
        ):
            errors.append(
                f"feed_silence_threshold_seconds ({self.feed_silence_threshold_seconds}s) must be "
                f">= the market-frame watchdog ({DEFAULT_MARKET_FRAME_WATCHDOG_SECONDS}s)"
            )
        if (
            self.feed_silence_poll_interval_seconds is not None
            and self.feed_silence_poll_interval_seconds <= 0
        ):
            errors.append(
                "feed_silence_poll_interval_seconds must be null or positive, "
                f"got: {self.feed_silence_poll_interval_seconds}"
            )
        share = self.nba_venue_coverage_min_share
        share_ok = (
            not isinstance(share, bool)
            and isinstance(share, (int, float))
            and 0 < float(share) <= 1
        )
        if not share_ok:
            errors.append("nba_venue_coverage_min_share must be a number in (0, 1]")
        return errors

    def _backtest_required_errors(self) -> List[str]:
        """Fields a backtest must declare."""
        errors: List[str] = []
        is_backtest = self.mode == ExecutionMode.BACKTEST
        # Backtest mode requires explicit config
        if is_backtest:
            if not self.backtest_start:
                errors.append("backtest_start is required for backtest mode")
            if not self.backtest_end:
                errors.append("backtest_end is required for backtest mode")
            if not self.primary_frequency:
                errors.append("primary_frequency is required for backtest mode")
            if self.max_historical_bars <= 0:
                errors.append(
                    "max_historical_bars must be positive for backtest mode, "
                    f"got: {self.max_historical_bars}"
                )
            if self.limit_order_ttl_bars <= 0:
                errors.append(
                    "limit_order_ttl_bars must be positive for backtest mode, "
                    f"got: {self.limit_order_ttl_bars}"
                )
            if self.max_position_pct is not None and (
                self.max_position_pct <= 0 or self.max_position_pct > 1
            ):
                errors.append(
                    "max_position_pct must be null or in (0, 1], got: "
                    f"{redact(self.max_position_pct)}"
                )
        return errors

    def _results_subdir_errors(self) -> List[str]:
        """The job-scoped result subdir cannot escape the backtest_results prefix."""
        errors: List[str] = []
        # Job-scoped result subdir — accepted from user-supplied JSON config, so
        # reject path traversal / empty segments that could escape the
        # backtest_results prefix (e.g. "../../secrets" or "a//b").
        if self.backtest_results_subdir is not None:
            segments = self.backtest_results_subdir.split("/")
            if any(seg in ("", ".", "..") for seg in segments):
                errors.append(
                    "backtest_results_subdir must not contain empty, '.', or '..' "
                    f"path segments, got: {redact(self.backtest_results_subdir)}"
                )
        return errors

    def _declared_closure_errors(self) -> List[str]:
        """Declared-data-closure bounds of a backtest."""
        errors: List[str] = []
        is_backtest = self.mode == ExecutionMode.BACKTEST
        # declared-data-closure bounds. Scoped to backtest mode —
        # this is the single validation path for BOTH the user-backtest and
        # user-tune dispatch routes (rivus.application.compute.workers.runner._run_backtest_direct /
        # _run_tune_direct both call RivusConfig.validate() BEFORE any prewarm).
        # Paper/live engine jobs are a different surface (no
        # historical-closure prewarm) and are intentionally out of scope here.
        if is_backtest:
            data_instruments = self.all_data_instruments()
            pairs = sum(len(self.frequencies_for_instrument(i)) for i in data_instruments)
            date_range: Optional[tuple[str, str]] = None
            if self.backtest_start and self.backtest_end:
                date_range = (self.backtest_start, self.backtest_end)
            errors.extend(
                declared_closure_errors(
                    "backtest job",
                    DeclaredClosure(
                        n_instruments=len(data_instruments),
                        bar_frequencies=self.bar_frequencies,
                        instrument_frequency_pairs=pairs,
                        date_range=date_range,
                        prediction_universes=self.prediction_universes,
                        resolved_from_prediction_universe=self.prediction_universe_preresolved,
                    ),
                )
            )
        return errors

    @property
    def resolved_maker_fees_bps(self) -> float:
        """Maker fee rate, falling back to the taker/flat rate when unset.

        This is the single resolution point that makes venues with no
        configured maker/taker split behave exactly as before this feature.
        """
        return self.fees_maker_bps if self.fees_maker_bps is not None else self.fees_bps

    def to_dict(self) -> JsonObject:
        """
        Serialize config to a dictionary suitable for JSON output.

        Returns:
            Dictionary representation of the config.
        """
        result = {
            "mode": self.mode,
            "exchange": self.exchange,
            "reference_exchange": self.reference_exchange,
            "instruments": self.instruments,
            "strategy_name": self.strategy_name,
            "strategy_params": self.strategy_params,
            "initial_capital": str(self.initial_capital),
            "bar_frequencies": self.bar_frequencies,
            "primary_frequency": self.primary_frequency,
            "state_dir": self.state_dir,
            "venue_order_rules": self.venue_order_rules.to_dict(),
            "limits": self.limits.to_dict(),
            "log_level": self.log_level,
            "fees_bps": self.fees_bps,
            "fees_maker_bps": self.fees_maker_bps,
            "fee_model": self.fee_model.to_dict() if self.fee_model is not None else None,
            "price_domain": self.price_domain.to_dict() if self.price_domain is not None else None,
            "slippage_bps": self.slippage_bps,
            "feed_delay_seconds": feed_delays_to_dict(self.feed_delay_seconds),
            "reconciliation_interval_seconds": self.reconciliation_interval_seconds,
            "health_port": self.health_port,
            "fill_timeout_seconds": self.fill_timeout_seconds,
            "live_gap_alert_minutes": self.live_gap_alert_minutes,
            "feed_silence_threshold_seconds": self.feed_silence_threshold_seconds,
            "feed_silence_poll_interval_seconds": self.feed_silence_poll_interval_seconds,
            "nba_venue_coverage_min_share": self.nba_venue_coverage_min_share,
            "backtest_start": self.backtest_start,
            "backtest_end": self.backtest_end,
            "start_trading_date": self.start_trading_date,
            "limit_order_ttl_bars": self.limit_order_ttl_bars,
            "max_historical_bars": self.max_historical_bars,
            "record_timeline": self.record_timeline,
            "backtest_batch_flat_at_boundary_required": (
                self.backtest_batch_flat_at_boundary_required
            ),
            "max_position_pct": (
                str(self.max_position_pct) if self.max_position_pct is not None else None
            ),
            "execution_policy": self.execution_policy,
            "limit_timeout_bars": self.limit_timeout_bars,
            "limit_chase_max_bars": self.limit_chase_max_bars,
            "market_rule_policy": self.market_rule_policy,
            "charge_perp_funding": self.charge_perp_funding,
            "theo_std_bps": self.theo_std_bps,
            "max_position_usd": self.max_position_usd,
            "base_edge_bps": self.base_edge_bps,
            "diming_levels": self.diming_levels,
            "diming_protection_bps": self.diming_protection_bps,
            "tick_size": self.tick_size,
            "spread_fraction": self.spread_fraction,
            "prod_sim_record_dir": self.prod_sim_record_dir,
            "nba_prices_parquet_path": self.nba_prices_parquet_path,
            "polymarket_dense_bars": self.prediction_dense_bars,
            "polymarket_data_source": self.prediction_data_source,
            **self.extension_settings,
            "bar_source": self.bar_source.value,
            "stop_fill_model": self.stop_fill_model.value,
            "prediction_universes": self.prediction_universes,
            "resolved_contract_specs": self.resolved_contract_specs,
            "resolved_nba_game_specs": self.resolved_nba_game_specs,
            "excluded_nba_games": self.excluded_nba_games,
            "prediction_universe_preresolved": self.prediction_universe_preresolved,
            "skipped_scoreboard_units": self.skipped_scoreboard_units,
            "resolved_warmup_windows": self.resolved_warmup_windows,
            "reference_instruments": self.reference_instruments,
            "basket_etf_instrument_ids": self.basket_etf_instrument_ids,
            "required_fields": self.required_fields,
            "backtest_results_subdir": self.backtest_results_subdir,
            "user_id": self.user_id,
        }
        # Emitted only when set, so every existing config dict (and any hash of it) is unchanged.
        if self.monthly_contribution is not None:
            result["monthly_contribution"] = str(self.monthly_contribution)
        result.update(self._venue_and_fee_extras())
        result.update(self._checkpoint_and_strategy_extras())
        result.update(self._provenance_extras())
        return result

    def _venue_and_fee_extras(self) -> Dict[str, Any]:
        extras: Dict[str, Any] = {}
        if self.fill_volume_basis is not FillVolumeBasis.TOTAL:
            extras["fill_volume_basis"] = self.fill_volume_basis.value
        if self.limit_fill_policy is not LimitFillPolicy.TOUCH:
            extras["limit_fill_policy"] = self.limit_fill_policy.value
        if self.market_rule_policy_source is not None:
            extras["market_rule_policy_source"] = self.market_rule_policy_source
        if self.partial_remainder_policy is not PartialRemainderPolicy.DROP:
            extras["partial_remainder_policy"] = self.partial_remainder_policy.value
        if self.order_sizing_mark is not OrderSizingMark.BAR_CLOSE:
            extras["order_sizing_mark"] = self.order_sizing_mark.value
        if self.min_venue_fee_rate is not None:
            extras["min_venue_fee_rate"] = self.min_venue_fee_rate
        if self.assumed_venue_fee_rate is not None:
            extras["assumed_venue_fee_rate"] = self.assumed_venue_fee_rate
        if self.max_participation_rate is not None:
            extras["max_participation_rate"] = str(self.max_participation_rate)
        if self.thin_bar_min_volume is not None:
            extras["thin_bar_min_volume"] = str(self.thin_bar_min_volume)
        extras.update(self._per_prefix_extras())
        for name in _VENUE_DECLARATION_FIELDS:
            if getattr(self, name) is not None:
                extras[name] = getattr(self, name)
        return extras

    def _per_prefix_extras(self) -> dict[str, object]:
        extras: dict[str, object] = {}
        if self.fee_model_by_prefix is not None:
            extras["fee_model_by_prefix"] = {
                prefix: model.to_dict() for prefix, model in self.fee_model_by_prefix.items()
            }
        if self.slippage_bps_by_prefix is not None:
            extras["slippage_bps_by_prefix"] = dict(self.slippage_bps_by_prefix)
        if self.max_participation_rate_by_prefix is not None:
            extras["max_participation_rate_by_prefix"] = {
                prefix: str(rate) for prefix, rate in self.max_participation_rate_by_prefix.items()
            }
        return extras

    def _checkpoint_and_strategy_extras(self) -> Dict[str, Any]:
        extras: Dict[str, Any] = {}
        for name in ("strategy_module_path", "perp_funding_root"):
            if getattr(self, name) is not None:
                extras[name] = getattr(self, name)
        if self.backtest_checkpoint_identity is not None:
            for name in _CHECKPOINT_FIELDS:
                extras[name] = getattr(self, name)
        for name in _STRATEGY_IDENTITY_FIELDS:
            if getattr(self, name) is not None:
                extras[name] = getattr(self, name)
        return extras

    def _provenance_extras(self) -> Dict[str, Any]:
        """Emitted ONLY when set, so every non-worker config serializes exactly as it did before
        these fields existed (serialized configs are hashed and compared in the batch-identity
        path and stored in StrategyConfigStore)."""
        extras: Dict[str, Any] = {}
        if self.backtest_result_metadata is not None:
            extras["backtest_result_metadata"] = self.backtest_result_metadata.to_dict()
        if self.universe_membership is not None:
            extras["universe_membership"] = self.universe_membership.to_config()
        if self.bar_versions_read_digest is not None:
            extras["bar_versions_read_count"] = self.bar_versions_read_count
            extras["bar_versions_read_digest"] = self.bar_versions_read_digest
        if self.benchmark_instrument is not None:
            extras["benchmark_instrument"] = self.benchmark_instrument
        if self.record_order_tables:
            extras["record_order_tables"] = True
        return extras


def require_primary_frequency(config: RivusConfig) -> str:
    """The run's primary frequency. ``__post_init__`` always sets it; ``None`` is only an input."""
    if config.primary_frequency is None:
        raise ConfigValidationError("primary_frequency must be a non-empty string")
    return config.primary_frequency

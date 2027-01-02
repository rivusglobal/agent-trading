"""Rolling prediction-universe resolution — shared entry point, market-specific backends.

* ``"nba"`` — :mod:`nba_universe_filter` (games, playoffs/regular, teams, bars)
* ``"described_events"`` / legacy ``"ai_events"`` — :mod:`ai_events_filter`
  (Claude API contract scoring)
* omitted, null or ``"polymarket_crypto"`` — Polymarket crypto PM specs
  (:mod:`prediction_universe_filter`)
* anything else raises ``ValueError``
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from typing import Dict, List, Mapping, Optional, Sequence

from rivus.adapters.polymarket.discovery.ai_events_filter import AiEventsFilter
from rivus.adapters.polymarket.discovery.nba_universe_filter import (
    NbaResolveWindow,
    resolve_nba_instruments_and_skips,
)
from rivus.adapters.polymarket.game_markets.bounded_json_get import bounded_json_get
from rivus.adapters.polymarket.game_markets.errors import (
    EmptyGameUniverseError,
    GameMarketFrequencyError,
)
from rivus.adapters.polymarket.game_markets.game_join_types import ExclusionReason
from rivus.adapters.polymarket.game_markets.resolve_game_market_filter import (
    resolve_game_market_filter,
)
from rivus.core.contracts.rivus_constant import MAX_SPAN_COVERAGE_CONTRACTS
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.infra.storage.range_reads.file import read_from_current_version
from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
    PredictionContractSpec,
    contract_life_end,
)
from rivus.core.prediction_markets.contracts.types import PredictionContractSubtype
from rivus.core.prediction_markets.discovery.catalog_refresh import (
    CatalogRefreshMode,
    CatalogRefreshRequest,
    CatalogSources,
)
from rivus.core.prediction_markets.discovery.constant import (
    EMPTY_PREDICTION_UNIVERSE_INSTRUMENT_ID as EMPTY_PREDICTION_UNIVERSE_INSTRUMENT_ID,
)
from rivus.core.prediction_markets.discovery.constant import (
    VENUE_CRYPTO_ASSET_CLASS as VENUE_CRYPTO_ASSET_CLASS,
)
from rivus.core.prediction_markets.discovery.historical_spec_catalog import (
    CatalogPredicate,
    HistoricalSpecCatalog,
)
from rivus.core.prediction_markets.discovery.prediction_universe_filter import (
    PredictionUniverseFilter,
    apply_filter,
)
from rivus.core.prediction_markets.discovery.types import UniverseResolveBatchResult
from rivus.core.prediction_markets.discovery.universe_filter_kind import (
    PredictionUniverseKind,
)
from rivus.core.prediction_markets.discovery.universe_filter_kind import (
    asset_class_for_filter as asset_class_for_filter,
)
from rivus.core.prediction_markets.discovery.universe_filter_kind import (
    is_ai_events_filter as is_ai_events_filter,
)
from rivus.core.prediction_markets.discovery.universe_filter_kind import (
    is_fixed_cadence_rolling_direction_filter as is_fixed_cadence_rolling_direction_filter,
)
from rivus.core.prediction_markets.discovery.universe_filter_kind import (
    is_game_market_filter as is_game_market_filter,
)
from rivus.core.prediction_markets.discovery.universe_resolve_context import (
    UniverseResolveContext as UniverseResolveContext,
)
from rivus.core.prediction_markets.game_market.constant import (
    COVERAGE_REASON_MAX_CHARS,
    GAME_MARKET_INSTRUMENT_PREFIX,
    RESOLVE_TIME_EXCLUSION_REASON_NAMES,
)
from rivus.core.prediction_markets.game_market.filter import GameMarketFilter
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.skipped_unit_types import SkippedScoreboardUnit
from rivus.core.prediction_markets.game_market.types import CoverageStep
from rivus.core.prediction_markets.game_market.unit_coverage import UnitCoverage, describe_dropped

logger = logging.getLogger(__name__)

# Sparse-coverage diagnostic threshold: warning-only, not a gate. A resolved rolling-contract
# universe covering less than this fraction of the requested backtest window gets logged, so
# sparse spec-catalog coverage is visible in job logs instead of silently "succeeding". The value
# is a starting point, not empirically validated. Zero behavior impact either way.
_SPARSE_COVERAGE_WARNING_FRACTION: float = 0.25

# Interval-union coverage threshold for skipping the Gamma catalog refresh for
# NON-CADENCE crypto filters (threshold_above / threshold_below / ath) whose
# contracts have long, individually meaningful lives. When the S3 catalog
# resolves such a filter to a contract set whose ``[market_start, expiry)``
# intervals union to at least this fraction of the window, the catalog is
# authoritative and the unconditional full-history Gamma enumeration
# (``PolymarketSpecDiscovery.load_catalog`` -> ``_try_load_from_api``, a
# multi-minute paged sweep of every closed BTC/ETH market ever) is skipped.
#
# Set just BELOW 1.0 to tolerate sub-second interval boundary artifacts from
# float/timestamp rounding. 0.999 of a 14-day window is ~20 minutes of slack —
# far larger than any seam artifact, far smaller than a missing contract.
#
# NOT used for fixed-cadence rolling intraday-direction strips: interval-union is
# BLIND to a single missing bucket there. Real Gamma direction specs list ~24h
# before they resolve (``market_start`` ~= ``expiry`` - 24h), so a present
# neighbour's 24h listing-life interval fully spans the 15-min hole a missing
# bucket leaves and union coverage still measures ~1.0. Those filters are gated
# on EXPECTED-BUCKET-COUNT instead (see ``_rolling_bucket_coverage``), which
# requires every cadence bucket to be present (a ratio of 1.0, not 0.999: for a
# 14-day 15-min strip one missing bucket is 1344/1345 ~= 0.99926, which a 0.999
# fractional gate would wrongly admit).
_FULL_COVERAGE_SKIP_FRACTION: float = 0.999


class UnsupportedPredictionFilterError(ValueError):
    """A filter or window whose contracts one stored-catalog read cannot list."""


def resolve_stored_crypto_contract_ids(
    backend: "StorageBackend",
    filters: Sequence[Mapping[str, JsonValue]],
    window_start: datetime,
    window_end: datetime,
) -> List[List[str]]:
    """Per filter, the contract ids it resolves over the window from the stored spec catalog.

    Read-only: no Gamma call, nothing written, so a contract the store has not discovered yet is
    absent (the eval's own resolution would backfill it).
    """
    foreign = [f for f in filters if asset_class_for_filter(dict(f)) != VENUE_CRYPTO_ASSET_CLASS]
    if foreign:
        raise UnsupportedPredictionFilterError(
            f"only {VENUE_CRYPTO_ASSET_CLASS} filters resolve from the stored catalog, "
            f"got {foreign}"
        )
    catalog = HistoricalSpecCatalog(storage_backend=backend)
    return read_from_current_version(
        lambda: _stored_contract_ids(catalog, filters, window_start, window_end)
    )


_DEFAULT_HISTORY_START = date(1990, 1, 1)


def _catalog_filter_hints(
    filters: Sequence[Mapping[str, JsonValue]],
) -> CatalogPredicate:
    parsed = [PredictionUniverseFilter.from_dict(dict(f)) for f in filters]
    if not parsed:
        return CatalogPredicate()
    underlyings = (
        frozenset(f.underlying for f in parsed if f.underlying is not None)
        if all(f.underlying is not None for f in parsed)
        else None
    )
    subtypes = (
        frozenset(f.contract_subtype for f in parsed if f.contract_subtype is not None)
        if all(f.contract_subtype is not None for f in parsed)
        else None
    )
    min_dur = (
        min(f.min_duration_minutes for f in parsed if f.min_duration_minutes is not None)
        if all(f.min_duration_minutes is not None for f in parsed)
        else None
    )
    max_dur = (
        max(f.max_duration_minutes for f in parsed if f.max_duration_minutes is not None)
        if all(f.max_duration_minutes is not None for f in parsed)
        else None
    )
    return CatalogPredicate(underlyings, subtypes, min_dur, max_dur)


def _resolve_batch_specs(
    filt_dict: Mapping[str, JsonValue],
    candidates: Sequence[PredictionContractSpec],
    window_start: datetime,
    window_end: datetime,
) -> Dict[str, PredictionContractSpec]:
    """Match ``candidates`` against ``filt_dict`` without applying per-batch ``max_contracts``."""
    raw_filt = dict(filt_dict)
    filt = PredictionUniverseFilter.from_dict(raw_filt)
    matched = apply_filter(
        list(candidates),
        filt,
        window_start,
        backtest_end=window_end,
        enforce_max_contracts=False,
    )
    if is_fixed_cadence_rolling_direction_filter(raw_filt):
        duration_minutes = filt.max_duration_minutes
        assert duration_minutes is not None
        max_expiry = window_end + timedelta(minutes=duration_minutes)
        matched = [s for s in matched if s.expiry <= max_expiry]
    return {s.instrument_id: s for s in matched}


def _filter_cap(filt_dict: Mapping[str, JsonValue]) -> int | None:
    raw_filt = dict(filt_dict)
    if is_fixed_cadence_rolling_direction_filter(raw_filt):
        return None
    return PredictionUniverseFilter.from_dict(raw_filt).max_contracts


def _apply_global_caps(
    kept: Sequence[Mapping[str, PredictionContractSpec]],
    filters: Sequence[Mapping[str, JsonValue]],
) -> List[List[PredictionContractSpec]]:
    capped: List[List[PredictionContractSpec]] = []
    for matched, filt in zip(kept, filters, strict=True):
        ordered = sorted(matched.values(), key=lambda s: s.expiry)
        cap = _filter_cap(filt)
        if cap is not None:
            ordered = ordered[:cap]
        capped.append(ordered)
    return capped


def _stored_contract_ids(
    catalog: HistoricalSpecCatalog,
    filters: Sequence[Mapping[str, JsonValue]],
    window_start: datetime,
    window_end: datetime,
) -> List[List[str]]:
    """Match batch by batch with global ``max_contracts`` and stop at the one-read cap."""
    kept: List[Dict[str, PredictionContractSpec]] = [{} for _ in filters]
    caps = [_filter_cap(f) for f in filters]
    predicate = _catalog_filter_hints(filters)
    for batch in catalog.iter_near_window(
        window_start, window_end, predicate=predicate, filter_only=True
    ):
        windowed = window_overlapping_specs(batch, window_start, window_end)
        if not windowed:
            continue
        for filt, cap, matched in zip(filters, caps, kept, strict=True):
            matched.update(_resolve_batch_specs(filt, windowed, window_start, window_end))
            if cap is not None and len(matched) > cap:
                # Top-k by ascending expiry is associative across batches.
                top_k = sorted(matched.values(), key=lambda s: s.expiry)[:cap]
                matched.clear()
                matched.update({s.instrument_id: s for s in top_k})
        if len({iid for matched in kept for iid in matched}) > MAX_SPAN_COVERAGE_CONTRACTS:
            raise UnsupportedPredictionFilterError(
                f"the window resolves more than the {MAX_SPAN_COVERAGE_CONTRACTS} contracts one "
                "read lists; ask for a shorter window"
            )
    capped = _apply_global_caps(kept, filters)
    return [[s.instrument_id for s in specs] for specs in capped]


def resolve_stored_crypto_window(
    backend: "StorageBackend",
    filters: Sequence[Mapping[str, JsonValue]],
    end_date: date,
    window_end: datetime,
    *,
    start_date: Optional[date] = None,
) -> tuple[date, List[List[str]]]:
    """Resolve ``(window_start_date, per_filter_contract_ids)`` in one stored-catalog read.

    When ``start_date`` is ``None``, streams the catalog once from ``_DEFAULT_HISTORY_START``
    and halves the lookback in memory whenever matched contracts exceed
    ``MAX_SPAN_COVERAGE_CONTRACTS``, matching the iterative window choice without repeating the
    Parquet scan.
    """
    if start_date is not None and start_date != _DEFAULT_HISTORY_START:
        since = datetime.combine(start_date, time(), tzinfo=timezone.utc)
        return start_date, resolve_stored_crypto_contract_ids(backend, filters, since, window_end)
    foreign = [f for f in filters if asset_class_for_filter(dict(f)) != VENUE_CRYPTO_ASSET_CLASS]
    if foreign:
        raise UnsupportedPredictionFilterError(
            f"only {VENUE_CRYPTO_ASSET_CLASS} filters resolve from the stored catalog, "
            f"got {foreign}"
        )
    catalog = HistoricalSpecCatalog(storage_backend=backend, newest_first=True)
    return read_from_current_version(
        lambda: _resolve_window_single_pass(
            catalog, filters, end_date, window_end, _DEFAULT_HISTORY_START
        )
    )


def _resolve_window_single_pass(
    catalog: HistoricalSpecCatalog,
    filters: Sequence[Mapping[str, JsonValue]],
    end_date: date,
    window_end: datetime,
    history_start: date,
) -> tuple[date, List[List[str]]]:
    days = max((end_date - history_start).days, 0)
    current_start = history_start
    since_ref = [datetime.combine(current_start, time(), tzinfo=timezone.utc)]
    parsed_filters = [PredictionUniverseFilter.from_dict(dict(f)) for f in filters]
    kept: List[Dict[str, PredictionContractSpec]] = [{} for _ in filters]
    predicate = _catalog_filter_hints(filters)
    for batch in catalog.iter_near_window(
        since_ref[0],
        window_end,
        predicate=predicate,
        min_window_start=lambda: since_ref[0],
        filter_only=True,
    ):
        since = since_ref[0]
        windowed = window_overlapping_specs(batch, since, window_end)
        if not windowed:
            continue
        for filt, matched in zip(filters, kept, strict=True):
            matched.update(_resolve_batch_specs(filt, windowed, since, window_end))
        while (
            len({s.instrument_id for specs in _apply_global_caps(kept, filters) for s in specs})
            > MAX_SPAN_COVERAGE_CONTRACTS
        ):
            if days == 0:
                raise UnsupportedPredictionFilterError(
                    f"the window resolves more than the {MAX_SPAN_COVERAGE_CONTRACTS} contracts "
                    "one read lists; ask for a shorter window"
                )
            days //= 2
            current_start = end_date - timedelta(days=days)
            since = datetime.combine(current_start, time(), tzinfo=timezone.utc)
            since_ref[0] = since
            kept = [
                {
                    iid: spec
                    for iid, spec in matched.items()
                    if contract_life_end(spec) > since and parsed.matches(spec, since)
                }
                for parsed, matched in zip(parsed_filters, kept, strict=True)
            ]
    capped = _apply_global_caps(kept, filters)
    return current_start, [[s.instrument_id for s in specs] for specs in capped]


def resolve_polymarket_crypto_filter(
    filt_dict: Dict[str, JsonValue],
    catalog_specs: Sequence[PredictionContractSpec],
    window_start: datetime,
    window_end: datetime,
) -> tuple[List[str], Dict[str, PredictionContractSpec]]:
    """Resolve one crypto PM filter against a pre-loaded spec catalog."""
    filt = PredictionUniverseFilter.from_dict(filt_dict)
    is_rolling_intraday_direction = is_fixed_cadence_rolling_direction_filter(filt_dict)
    matched = apply_filter(
        list(catalog_specs),
        filt,
        window_start,
        backtest_end=window_end,
        enforce_max_contracts=not is_rolling_intraday_direction,
    )
    if is_rolling_intraday_direction:
        # Historical rolling replays need every contract active during the
        # backtest window, but not the whole pre-listed future strip. A
        # 15-minute window ending at 13:30 can still trade the 13:45 expiry,
        # so allow one contract duration beyond the requested end.
        duration_minutes = filt.max_duration_minutes
        assert duration_minutes is not None  # narrowing: implied by is_rolling_intraday_direction
        max_expiry = window_end + timedelta(minutes=duration_minutes)
        matched = [s for s in matched if s.expiry <= max_expiry]
    specs = {s.instrument_id: s for s in matched}
    return list(specs.keys()), specs


def resolve_nba_filter_and_skips(
    filt_dict: Dict[str, JsonValue],
    ctx: UniverseResolveContext,
) -> tuple[List[str], List[SkippedScoreboardUnit]]:
    """Resolve one NBA filter dict into ``polymarket_nba:<game_id>`` IDs plus skipped scoreboard
    units."""
    return resolve_nba_instruments_and_skips(
        filt_dict,
        NbaResolveWindow(
            backtest_start=ctx.backtest_start,
            backtest_end=ctx.backtest_end,
            nba_prices_parquet_path=ctx.nba_prices_parquet_path,
            bar_frequency=ctx.bar_frequency,
        ),
        ensure_step=ctx.stored_coverage_ensure,
    )


def resolve_ai_events_filter(
    filt_dict: Dict[str, JsonValue],
    catalog_specs: Sequence[PredictionContractSpec],
    ctx: UniverseResolveContext,
) -> tuple[List[str], Dict[str, PredictionContractSpec]]:
    """Resolve one user-described events filter via Claude API scoring."""
    ids = AiEventsFilter.from_dict(filt_dict).score_contracts(
        catalog_specs, ctx.backtest_start_dt, ctx.scoring_token_budget, user_id=ctx.user_id
    )
    specs_by_id = {s.instrument_id: s for s in catalog_specs}
    return ids, {iid: specs_by_id[iid] for iid in ids if iid in specs_by_id}


def _render_filter(filt_dict: Dict[str, JsonValue]) -> str:
    return json.dumps(filt_dict, sort_keys=True, default=str)


def _empty_filter_message(
    filt_dict: Dict[str, JsonValue],
    ctx: UniverseResolveContext,
    coverage_note: Optional[str] = None,
) -> str:
    message = (
        "prediction_universes filter resolved 0 instruments "
        f"(backtest window {ctx.backtest_start} -> {ctx.backtest_end}): "
        f"{_render_filter(filt_dict)}."
    )
    if coverage_note is not None:
        return f"{message} {coverage_note}"
    return message


def _skip_empty_filter(
    filt_dict: Dict[str, JsonValue],
    ctx: UniverseResolveContext,
    coverage_note: Optional[str] = None,
) -> None:
    """Log an empty filter as a 0-trade slice; the window continues."""
    logger.warning(
        "prediction_universes filter resolved 0 instruments; treating as an "
        "empty slice (0 trades), not a failed universe: %s",
        _empty_filter_message(filt_dict, ctx, coverage_note),
        extra={
            "asset_class": filt_dict.get("asset_class"),
            "underlying": filt_dict.get("underlying"),
            "contract_subtype": filt_dict.get("contract_subtype"),
            "min_duration_minutes": filt_dict.get("min_duration_minutes"),
            "max_duration_minutes": filt_dict.get("max_duration_minutes"),
            "backtest_start": ctx.backtest_start,
            "backtest_end": ctx.backtest_end,
        },
    )


def _empty_game_filter_description(
    filt_dict: Dict[str, JsonValue], dropped_by_slug: Dict[str, str], reasons: Counter[str]
) -> str:
    by_reason = ", ".join(f"{reason}={count}" for reason, count in sorted(reasons.items()))
    # Non-game events (props, futures) are noise next to a game that was lost: list them last.
    actionable_first = dict(
        sorted(dropped_by_slug.items(), key=lambda kv: kv[1] == ExclusionReason.NOT_GAME_SLUG.value)
    )
    return (
        f"game_market filter {_render_filter(filt_dict)} resolved 0 usable games: "
        f"{len(dropped_by_slug)} excluded ({by_reason}): "
        f"{describe_dropped(actionable_first, COVERAGE_REASON_MAX_CHARS)}"
    )


def _polymarket_crypto_coverage_note(
    filt_dict: Dict[str, JsonValue],
    raw_catalog_specs: Sequence[PredictionContractSpec],
) -> str:
    filt = PredictionUniverseFilter.from_dict(filt_dict)
    coverage = [
        s
        for s in raw_catalog_specs
        if (filt.underlying is None or s.underlying == filt.underlying)
        and (filt.contract_subtype is None or s.contract_subtype == filt.contract_subtype)
    ]
    if not coverage:
        return (
            f"Catalog coverage ignoring window for underlying={filt.underlying!r} "
            f"contract_subtype={filt.contract_subtype!r}: 0 spec(s) - no catalog "
            "specs match this underlying/contract_subtype at all."
        )
    earliest_market_start = min(s.market_start for s in coverage)
    latest_expiry = max(contract_life_end(s) for s in coverage)
    return (
        f"Catalog coverage ignoring window for underlying={filt.underlying!r} "
        f"contract_subtype={filt.contract_subtype!r}: {len(coverage)} spec(s), "
        f"covering {earliest_market_start.isoformat()} -> {latest_expiry.isoformat()}."
    )


def _resolved_window_coverage_fraction(
    resolved_specs: Dict[str, PredictionContractSpec],
    ctx: UniverseResolveContext,
) -> Optional[float]:
    """Fraction of ``[ctx.backtest_start_dt, ctx.backtest_end_dt]`` spanned by the
    union of resolved contract ``[market_start, expiry]`` intervals, clipped to
    the window.

    Covers only the crypto-PM and described-events contracts in ``resolved_specs`` (NBA ids never
    enter it).

    Returns ``None`` when there is nothing to measure (no specs, e.g. an
    NBA-only filter set, or a zero-duration window) rather than ``0.0`` — the
    caller must not warn in that case.
    """
    if not resolved_specs:
        return None
    window_start, window_end = ctx.backtest_start_dt, ctx.backtest_end_dt
    window_seconds = (window_end - window_start).total_seconds()
    if window_seconds <= 0:
        return None
    intervals = sorted(
        (max(spec.market_start, window_start), min(contract_life_end(spec), window_end))
        for spec in resolved_specs.values()
    )
    merged: list[tuple[datetime, datetime]] = []
    for start, end in intervals:
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    covered_seconds = sum((end - start).total_seconds() for start, end in merged)
    return covered_seconds / window_seconds


def window_overlapping_specs(
    raw_catalog_specs: Sequence[PredictionContractSpec],
    window_start: datetime,
    window_end: datetime,
) -> List[PredictionContractSpec]:
    """Pre-filter a raw catalog to contracts that overlap the backtest window.

    STRICT bounds, matching ``contract_fetch_window``'s half-open overlap: a contract is tradeable
    on ``[market_start, expiry)``, the window is ``[start, end)``, and they overlap iff ``life_end >
    start AND market_start < end``. Inclusive bounds would admit a contract expiring exactly AT
    backtest start, which ``contract_fetch_window`` rejects as an empty fetch window.
    ``apply_filter`` re-checks ``market_start`` for crypto filters; the redundancy is intentional.
    """
    return [
        s
        for s in raw_catalog_specs
        if contract_life_end(s) > window_start and s.market_start < window_end
    ]


@dataclass(frozen=True)
class _CatalogCoverageDecision:
    """Outcome of the S3-catalog coverage test that gates the Gamma refresh."""

    should_refresh: bool
    coverage_fraction: Optional[float]
    reason: str
    resolved_spec_count: int
    # Which coverage predicate decided the crypto filters: "expected_bucket_count"
    # (fixed-cadence rolling strips), "interval_union" (long-lived threshold/ath),
    # "mixed" (both kinds present), or "none" (no crypto filter, e.g. described
    # events only).
    predicate: str
    # Aggregate over fixed-cadence rolling filters only (else 0/0). Logged so an
    # operator can see exactly how many buckets were expected vs found.
    expected_bucket_count: int
    actual_bucket_count: int
    # Scope of the refresh the caller must run. ``None`` exactly when
    # ``should_refresh`` is False (nothing to refresh). ``ROLLING_WINDOW`` when
    # the gap is confined to fixed-cadence rolling direction strips (a targeted,
    # window-bounded backfill suffices); ``FULL_HISTORY`` when any long-lived
    # threshold/ath filter or a described-events filter is short (no windowed
    # primitive exists for those families).
    refresh_mode: Optional[CatalogRefreshMode]


def _rolling_cadence_minutes(filt: PredictionUniverseFilter) -> Optional[int]:
    """Return the fixed cadence in minutes for a rolling intraday-direction filter."""
    if (
        filt.contract_subtype == PredictionContractSubtype.DIRECTION
        and filt.min_duration_minutes is not None
        and filt.max_duration_minutes is not None
        and filt.min_duration_minutes == filt.max_duration_minutes
    ):
        return filt.min_duration_minutes
    return None


def _rolling_bucket_coverage(
    resolved_specs: Dict[str, PredictionContractSpec],
    ctx: UniverseResolveContext,
    cadence_minutes: int,
) -> tuple[int, int]:
    """Return ``(expected_bucket_count, actual_bucket_count)`` for a rolling strip.

    Contracts are counted because interval-union coverage cannot see one missing bucket: specs
    list ~24h before expiry, so a neighbour's listing life spans the hole.

    ``resolve_polymarket_crypto_filter`` admits cadence-aligned expiries in
    ``(backtest_start, backtest_end + cadence]``, so ``expected = ceil(window / cadence) + 1``
    (the ``+ 1`` is the trailing allowance contract, also in ``actual``). ``ceil`` can only cause
    a safe extra refresh, never a false skip. Full coverage is ``actual >= expected``.
    """
    cadence_seconds = cadence_minutes * 60
    window_seconds = (ctx.backtest_end_dt - ctx.backtest_start_dt).total_seconds()
    if window_seconds <= 0:
        return 0, len(resolved_specs)
    expected = math.ceil(window_seconds / cadence_seconds) + 1
    return expected, len(resolved_specs)


def _coverage_predicate_name(used_cadence: bool, used_union: bool) -> str:
    if used_cadence and used_union:
        return "mixed"
    if used_cadence:
        return "expected_bucket_count"
    if used_union:
        return "interval_union"
    return "none"


def _evaluate_catalog_coverage(
    filters: Sequence[Dict[str, JsonValue]],
    ctx: UniverseResolveContext,
    store_specs: Sequence[PredictionContractSpec],
) -> _CatalogCoverageDecision:
    """Decide whether the Gamma catalog refresh is needed given the S3 catalog.

    * Any described-events filter present -> refresh (the catalog is not the
      authoritative source; contracts are Claude-scored, not window-covered).
    * Otherwise every non-NBA filter is polymarket_crypto. Each is resolved
      against the S3 catalog (windowed, via the exact same pure filter logic the
      main loop uses) and its coverage is tested with the predicate that fits its
      family:
        - fixed-cadence rolling intraday-direction -> EXPECTED-BUCKET-COUNT:
          every cadence bucket must be present (``_rolling_bucket_coverage``),
          because interval-union is blind to a single missing bucket for 24h-life
          specs.
        - everything else (threshold_above/below, ath) -> interval-union
          coverage >= ``_FULL_COVERAGE_SKIP_FRACTION``.
      All filters covered -> skip the refresh; any short -> refresh.

    Caller invariant: at least one non-NBA filter is present (NBA-only sets never
    load the catalog at all).
    """
    non_nba = [
        f
        for f in filters
        if asset_class_for_filter(f) is not PredictionUniverseKind.NBA
        and not is_game_market_filter(f)
    ]
    has_described_events = any(is_ai_events_filter(f) for f in non_nba)
    crypto_filters = [f for f in non_nba if not is_ai_events_filter(f)]

    windowed = window_overlapping_specs(store_specs, ctx.backtest_start_dt, ctx.backtest_end_dt)
    resolved: Dict[str, PredictionContractSpec] = {}
    used_cadence = False
    used_union = False
    # Track WHICH family is short, not just whether any is: a gap confined to
    # fixed-cadence rolling strips can be healed by the targeted window backfill,
    # whereas a threshold/ath (union) gap needs the full-history sweep.
    cadence_gap = False
    union_gap = False
    expected_buckets_total = 0
    actual_buckets_total = 0
    for filt_dict in crypto_filters:
        filt = PredictionUniverseFilter.from_dict(filt_dict)
        _ids, specs = resolve_polymarket_crypto_filter(
            filt_dict, windowed, ctx.backtest_start_dt, ctx.backtest_end_dt
        )
        cadence_minutes = _rolling_cadence_minutes(filt)
        if cadence_minutes is not None:
            used_cadence = True
            expected, actual = _rolling_bucket_coverage(specs, ctx, cadence_minutes)
            expected_buckets_total += expected
            actual_buckets_total += actual
            if actual < expected:
                cadence_gap = True
        else:
            used_union = True
            fraction = _resolved_window_coverage_fraction(specs, ctx)
            if fraction is None or fraction < _FULL_COVERAGE_SKIP_FRACTION:
                union_gap = True
        resolved.update(specs)

    predicate = _coverage_predicate_name(used_cadence, used_union)

    coverage_fraction = _resolved_window_coverage_fraction(resolved, ctx)

    # Refresh scope, in precedence order:
    #   * described-events present -> FULL_HISTORY (Claude-scored, catalog is not
    #     the authoritative window source; no windowed primitive).
    #   * any union-family (threshold/ath) gap -> FULL_HISTORY (no windowed
    #     primitive for those families).
    #   * only fixed-cadence rolling strips short -> ROLLING_WINDOW (the exact
    #     slug-walk backfill enumerates every aligned bucket in the window).
    # crypto_filters is non-empty here (caller invariant: non_nba is non-empty
    # and none of its entries are described-events when has_described_events is
    # False), so a False on all gap flags means the catalog covers the window.
    refresh_mode: Optional[CatalogRefreshMode]
    if has_described_events:
        reason, refresh_mode = "described_events_filter_present", CatalogRefreshMode.FULL_HISTORY
    elif union_gap:
        reason, refresh_mode = "coverage_gap", CatalogRefreshMode.FULL_HISTORY
    elif cadence_gap:
        reason, refresh_mode = "coverage_gap", CatalogRefreshMode.ROLLING_WINDOW
    else:
        reason, refresh_mode = "catalog_covers_window", None
    return _CatalogCoverageDecision(
        should_refresh=refresh_mode is not None,
        coverage_fraction=coverage_fraction,
        reason=reason,
        resolved_spec_count=len(resolved),
        predicate=predicate,
        expected_bucket_count=expected_buckets_total,
        actual_bucket_count=actual_buckets_total,
        refresh_mode=refresh_mode,
    )


def _resolve_catalog_specs(
    filters: Sequence[Dict[str, JsonValue]],
    ctx: UniverseResolveContext,
    catalogs: CatalogSources,
) -> List[PredictionContractSpec]:
    """Return the raw catalog for resolution, refreshing from Gamma only on a gap."""
    store_specs = catalogs.load_from_store()
    decision = _evaluate_catalog_coverage(filters, ctx, store_specs)
    gap_fraction = None if decision.coverage_fraction is None else 1.0 - decision.coverage_fraction
    if decision.should_refresh:
        # Non-None whenever should_refresh is True (see _evaluate_catalog_coverage).
        assert decision.refresh_mode is not None
        request = CatalogRefreshRequest(
            mode=decision.refresh_mode,
            backtest_start_dt=ctx.backtest_start_dt,
            backtest_end_dt=ctx.backtest_end_dt,
        )
        logger.info(
            "prediction_universes catalog refresh: reason=%s predicate=%s mode=%s "
            "coverage=%s gap=%s buckets=%d/%d store_specs=%d "
            "(running %s Gamma discovery)",
            decision.reason,
            decision.predicate,
            decision.refresh_mode.value,
            decision.coverage_fraction,
            gap_fraction,
            decision.actual_bucket_count,
            decision.expected_bucket_count,
            len(store_specs),
            decision.refresh_mode.value,
            extra={
                "catalog_refresh_decision": "refresh",
                "reason": decision.reason,
                "predicate": decision.predicate,
                "refresh_mode": decision.refresh_mode.value,
                "coverage_fraction": decision.coverage_fraction,
                "gap_fraction": gap_fraction,
                "expected_bucket_count": decision.expected_bucket_count,
                "actual_bucket_count": decision.actual_bucket_count,
                "store_spec_count": len(store_specs),
                "backtest_start": ctx.backtest_start,
                "backtest_end": ctx.backtest_end,
            },
        )
        return catalogs.refresh_from_venue(request)
    logger.info(
        "prediction_universes catalog refresh skipped: predicate=%s coverage=%s "
        "buckets=%d/%d store_specs=%d resolved=%d "
        "(S3 catalog already covers the window)",
        decision.predicate,
        decision.coverage_fraction,
        decision.actual_bucket_count,
        decision.expected_bucket_count,
        len(store_specs),
        decision.resolved_spec_count,
        extra={
            "catalog_refresh_decision": "skipped",
            "reason": decision.reason,
            "predicate": decision.predicate,
            "coverage_fraction": decision.coverage_fraction,
            "expected_bucket_count": decision.expected_bucket_count,
            "actual_bucket_count": decision.actual_bucket_count,
            "store_spec_count": len(store_specs),
            "resolved_spec_count": decision.resolved_spec_count,
            "backtest_start": ctx.backtest_start,
            "backtest_end": ctx.backtest_end,
        },
    )
    return store_specs


@dataclass
class _ResolveAccumulator:
    """Per-filter resolution output collected across one ``resolve_prediction_universe_filters``."""

    nba_ids: List[str] = field(default_factory=list)
    skipped_units: List[SkippedScoreboardUnit] = field(default_factory=list)
    excluded_games: List[tuple[str, str]] = field(default_factory=list)
    dropped_games: Dict[str, str] = field(default_factory=dict)
    empty_game_filters: List[str] = field(default_factory=list)
    game_market_ids: List[str] = field(default_factory=list)
    ai_event_ids: List[str] = field(default_factory=list)
    resolved_specs: Dict[str, PredictionContractSpec] = field(default_factory=dict)


def _accumulate_game_market_filter(
    filter_spec: Mapping[str, JsonValue],
    get_json: JsonGet,
    ctx: UniverseResolveContext,
    acc: _ResolveAccumulator,
) -> None:
    filt_dict = dict(filter_spec)
    declared = GameMarketFilter.from_dict(filt_dict)
    native = declared.league.bar_frequency.value
    if not declared.league.supports_frequency(ctx.bar_frequency):
        supported = ", ".join(freq.value for freq in declared.league.supported_bar_frequencies)
        if declared.league.read_only_bar_frequencies:
            raise GameMarketFrequencyError(
                f"game_market {declared.league.code} bars are produced at {native} "
                f"(supported: {supported}), but the run asks for {ctx.bar_frequency!r}; "
                f"set the run's bar_frequency to {native}"
            )
        raise GameMarketFrequencyError(
            f"game_market {declared.league.code} bars are produced at {native} only, but the run "
            f"asks for {ctx.bar_frequency!r}; set the run's bar_frequency to {native}"
        )
    # A game dated before the day ahead of the window ended before it began, and one dated on or
    # after the (exclusive) end starts after it ends: neither has a bar in the window, so
    # requesting it only reported it as skipped no_bars and stamped the result "partial universe".
    window_first = ctx.backtest_start_dt.date() - timedelta(days=1)
    window_last = (ctx.backtest_end_dt - timedelta(microseconds=1)).date()
    first_day = (
        max(declared.first_day, window_first) if declared.first_day is not None else window_first
    )
    last_day = min(declared.last_day, window_last) if declared.last_day is not None else window_last
    if first_day > last_day:
        acc.empty_game_filters.append(_empty_game_filter_description(filt_dict, {}, Counter()))
        return
    resolution = resolve_game_market_filter(
        dataclasses.replace(
            declared, first_day=first_day, last_day=last_day, bar_frequency=ctx.bar_frequency
        ),
        get_json,
        ctx.stored_coverage_ensure,
    )
    logger.info(
        "game_market filter resolved",
        extra={
            "league": filt_dict.get("league"),
            "resolved_count": len(resolution.instrument_ids),
            "excluded_count": len(resolution.excluded),
            "excluded_reasons": sorted({g.reason.value for g in resolution.excluded}),
        },
    )
    acc.excluded_games.extend(
        (f"{GAME_MARKET_INSTRUMENT_PREFIX}{g.slug}", g.reason.name)
        for g in resolution.excluded
        if g.reason.name in RESOLVE_TIME_EXCLUSION_REASON_NAMES
    )
    # Every game the resolve lost counts against coverage; non-game events do not.
    acc.dropped_games.update(
        (f"{GAME_MARKET_INSTRUMENT_PREFIX}{g.slug}", g.reason.value)
        for g in resolution.excluded
        if g.reason is not ExclusionReason.NOT_GAME_SLUG
    )
    if not resolution.instrument_ids:
        reasons = Counter(g.reason.value for g in resolution.excluded)
        description = _empty_game_filter_description(
            filt_dict, {g.slug: g.reason.value for g in resolution.excluded}, reasons
        )
        acc.empty_game_filters.append(description)
        logger.warning(
            "game_market_filter_empty",
            extra={
                "filter": _render_filter(filt_dict),
                "excluded_count": len(resolution.excluded),
                "excluded_reasons": dict(sorted(reasons.items())),
            },
        )
        return
    acc.game_market_ids.extend(resolution.instrument_ids)


def _accumulate_nba_filter(
    filter_spec: Mapping[str, JsonValue], ctx: UniverseResolveContext, acc: _ResolveAccumulator
) -> None:
    filt_dict = dict(filter_spec)
    filter_nba_ids, filter_skips = resolve_nba_filter_and_skips(filt_dict, ctx)
    acc.skipped_units.extend(filter_skips)
    if not filter_nba_ids:
        _skip_empty_filter(filt_dict, ctx)
        return
    acc.nba_ids.extend(filter_nba_ids)


def _accumulate_catalog_filter(
    filter_spec: Mapping[str, JsonValue],
    ctx: UniverseResolveContext,
    catalog: tuple[List[PredictionContractSpec], List[PredictionContractSpec]],
    acc: _ResolveAccumulator,
) -> None:
    """Resolve one described-events or polymarket_crypto filter; ``catalog`` is (raw, windowed)."""
    filt_dict = dict(filter_spec)
    raw_catalog_specs, catalog_specs = catalog
    if is_ai_events_filter(filt_dict):
        ids, specs = resolve_ai_events_filter(filt_dict, catalog_specs, ctx)
        if not ids:
            _skip_empty_filter(filt_dict, ctx)
            return
        acc.ai_event_ids.extend(ids)
        for iid in ids:
            if iid in specs:
                acc.resolved_specs[iid] = specs[iid]
        return
    ids, specs = resolve_polymarket_crypto_filter(
        filt_dict, catalog_specs, ctx.backtest_start_dt, ctx.backtest_end_dt
    )
    if not ids:
        _skip_empty_filter(
            filt_dict, ctx, _polymarket_crypto_coverage_note(filt_dict, raw_catalog_specs)
        )
        return
    for iid in ids:
        acc.resolved_specs[iid] = specs[iid]


def resolve_prediction_universe_filters(
    filters: Sequence[Dict[str, JsonValue]],
    ctx: UniverseResolveContext,
    *,
    catalogs: CatalogSources,
    static_instruments: Sequence[str],
    game_market_get_json: JsonGet = bounded_json_get,
) -> UniverseResolveBatchResult:
    """Expand all ``prediction_universes`` entries into instruments + PM specs.

    Args:
        filters: Filter dicts from config or worldview.
        ctx: Backtest window and NBA data paths.
        catalogs: ``load_from_store`` is the cheap S3 read of the persisted historical spec
            catalog (no API). Called at most once when any crypto PM or
            described-events filter is present, to test window coverage.
            ``refresh_from_venue`` is the Gamma-API catalog refresh. Called only when the
            S3 catalog does NOT already cover the window for every crypto filter
            (or a described-events filter is present). Receives a
            :class:`CatalogRefreshRequest` whose ``mode`` selects the refresh
            scope: ``ROLLING_WINDOW`` (a window-bounded backfill of fixed-cadence
            rolling strips) or ``FULL_HISTORY`` (the full-history discovery sweep
            required by threshold/ath and described-events gaps). The request
            carries the exact backtest window a rolling backfill must cover.
        static_instruments: The instruments the config already lists (e.g. a wallet-follow
            book). Required, with no default: a caller that omits them makes a wallet look
            like an empty universe. They count as usable, so a run whose game-market filters
            drop every game still has something to run and only warns. Pass ``()`` only when
            the config lists no instruments.

    Raises:
        EmptyGameUniverseError: A game-market filter resolved no usable game and no instrument
            at all is usable (no other filter's, no static one). Standing order 13 fails only
            at zero usable; every other loss is a reported warning.

    Returns:
        Deduped instrument IDs (order: NBA batch, then described events, then crypto)
        and crypto contract specs for engine wiring.
    """
    acc = _ResolveAccumulator()
    catalog: Optional[tuple[List[PredictionContractSpec], List[PredictionContractSpec]]] = None

    for filt_dict in filters:
        if is_game_market_filter(filt_dict):
            _accumulate_game_market_filter(filt_dict, game_market_get_json, ctx, acc)
            continue
        if asset_class_for_filter(filt_dict) is PredictionUniverseKind.NBA:
            _accumulate_nba_filter(filt_dict, ctx, acc)
            continue
        if catalog is None:
            raw_catalog_specs = _resolve_catalog_specs(filters, ctx, catalogs)
            catalog = (
                raw_catalog_specs,
                window_overlapping_specs(
                    raw_catalog_specs, ctx.backtest_start_dt, ctx.backtest_end_dt
                ),
            )
        _accumulate_catalog_filter(filt_dict, ctx, catalog, acc)

    nba_ids = acc.nba_ids
    game_market_ids = acc.game_market_ids
    ai_event_ids = acc.ai_event_ids
    resolved_specs = acc.resolved_specs
    skipped_units = acc.skipped_units
    excluded_games = acc.excluded_games
    dropped_games = acc.dropped_games
    empty_game_filters = acc.empty_game_filters
    nba_ids = list(dict.fromkeys(nba_ids))
    ai_event_ids = list(dict.fromkeys(ai_event_ids))
    non_nba_ids = list(resolved_specs.keys())
    instrument_ids = list(dict.fromkeys([*nba_ids, *game_market_ids, *ai_event_ids, *non_nba_ids]))

    game_ids = set(game_market_ids)
    dropped = {iid: reason for iid, reason in dropped_games.items() if iid not in game_ids}
    coverage = UnitCoverage(
        step=CoverageStep.RESOLVE,
        requested_games=len(game_ids) + len(dropped),
        dropped=dropped,
        other_usable=len(set(instrument_ids) - game_ids) + len(set(static_instruments)),
    )
    if empty_game_filters and not coverage.has_usable:
        raise EmptyGameUniverseError(
            "the universe resolved no usable instrument: " + " | ".join(empty_game_filters)
        )
    coverage.report(logger)

    coverage_fraction = _resolved_window_coverage_fraction(resolved_specs, ctx)
    if coverage_fraction is not None and coverage_fraction < _SPARSE_COVERAGE_WARNING_FRACTION:
        logger.warning(
            "prediction_universes resolution covers only %.1f%% of the requested "
            "backtest window (%s -> %s) with %d resolved contract(s)",
            coverage_fraction * 100,
            ctx.backtest_start,
            ctx.backtest_end,
            len(resolved_specs),
            extra={
                "coverage_fraction": coverage_fraction,
                "resolved_contract_count": len(resolved_specs),
                "backtest_start": ctx.backtest_start,
                "backtest_end": ctx.backtest_end,
            },
        )

    return UniverseResolveBatchResult(
        instrument_ids=instrument_ids,
        contract_specs=resolved_specs,
        skipped_units=skipped_units,
        # a game another filter still includes is in the universe, not excluded from it
        excluded_games=[
            pair for pair in dict.fromkeys(excluded_games) if pair[0] not in set(instrument_ids)
        ],
    )

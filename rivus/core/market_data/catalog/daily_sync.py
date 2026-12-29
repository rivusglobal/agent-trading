"""Pure-domain planner for automated daily catalog synchronization.

Zero I/O, vendor-agnostic domain logic that computes a deterministic
:class:`CatalogSyncPlan` (additions, retirements, structured anomalies, and
circuit-breaker status) across US equities, crypto venues (OKX, Hyperliquid,
Gate, Lighter), and China A-shares.

Safety invariants enforced here:
- Existing ``delisting_date`` values are NEVER auto-cleared (monotonic guard).
  When a previously delisted US ticker reappears as actively trading at both
  primary listing authorities, a ``catalog_reused_ticker_detected`` anomaly is
  emitted for explicit human review.
- US equity retirements follow the exchange-directory rule in
  :func:`rivus.core.market_data.catalog.delisting_refresh.evaluate_us_equity_delisting`.
- US equity additions require 2-authority confirmation (exchange directory +
  active reference authority), strictly reject debt notes, preferred/depositary
  shares, warrants, units, and rights, admit 2-authority primary-exchange ETFs
  by default (optionally narrowed by ``allowlisted_etfs``), and apply ``-EQ``
  suffixes on crypto symbol collisions.
- Crypto retirements require 2-signal confirmation; new crypto USDT-SWAP listings
  are auto-added ONLY when present in ``wired_crypto_swap_symbols`` (contract-size
  and volume-unit cutover tables) so daily bar ingestion can never crash on an
  unwired contract size. Unwired swaps are reported as ``unwired_crypto_swap``
  anomalies.
- A-share retirements require exchange delisting corroborated by a halted or
  zero-volume quote; exited CSI 300 constituents remain active for
  survivorship-safe backtesting.
- Circuit breakers trip when any enabled authority returns zero rows or when
  planned daily counts exceed configured thresholds.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from rivus.core.market_data.catalog.canonical import (
    _US_EQUITY_CRYPTO_COLLISION_ALIASES,
    CanonicalInstrument,
    us_equity_ticker_from_canonical,
)
from rivus.core.market_data.catalog.delisting_refresh import (
    DelistingDecisionStatus,
    DelistingEvidence,
    evaluate_us_equity_delisting,
    normalize_us_ticker,
)
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.catalog.seed_data import USEquitySeedEntry

# Primary US listing MIC codes accepted for new US equity additions, mapped to
# the single-character Tiingo/seed exchange codes used by us_equity_seed.csv.
US_PRIMARY_MIC_TO_EXCHANGE_CODE: Mapping[str, str] = {
    "XNAS": "Q",
    "XNYS": "N",
    "ARCX": "P",
    "XASE": "A",
    "BATS": "Z",
}
ALLOWED_US_EQUITY_SECURITY_TYPES: frozenset[str] = frozenset({"CS", "ADRC"})
_US_ETF_SECURITY_TYPE = "ETF"

# Patterns identifying non-common-stock securities (warrants, units, rights,
# preferred/depositary shares, debt notes/debentures) that must never be
# auto-added as US common equities.
_US_JUNK_TICKER_RE = re.compile(
    r"(?:^[^A-Z0-9])|(?:[.-](?:W|WS|WT|U|UN|R|RT|P|PR[A-Z]?)$)|(?:p[A-Z]?$)|(?:\^)"
)
_US_FIVE_LETTER_JUNK_SUFFIX = frozenset({"W", "U", "R"})
_US_JUNK_NAME_RE = re.compile(
    r"(?:"
    r"\bWARRANT(?:S)?\b"
    r"|\bRIGHT(?:S)?\b"
    r"|\bUNIT(?:S)?\b"
    r"|\bPREFERRED\b"
    r"|\bPREFERENCE\b"
    r"|\bDEPOSITARY\s+SHARES?\b"
    r"|\bNOTES?\s+DUE\b"
    r"|\bSENIOR\s+NOTES?\b"
    r"|\bSUBORDINATED\s+NOTES?\b"
    r"|\bDEBENTURE(?:S)?\b"
    r"|\bTRUST\s+PREFERRED\b"
    r"|\bBABY\s+BOND\b"
    r"|\bFIXED[- ]TO[- ]FLOATING\b"
    r"|\bPERPETUAL\s+SUBORDINATED\b"
    r"|\d+(?:\.\d+)?%\s*(?:NOTES?|SENIOR|SUBORDINATED|PREFERRED|CUMULATIVE|SERIES)"
    r")",
    re.IGNORECASE,
)


class CatalogSyncAnomalyKind(StrEnum):
    """Structured warning/anomaly categories emitted by the daily sync planner."""

    REUSED_TICKER_DETECTED = "catalog_reused_ticker_detected"
    UNWIRED_CRYPTO_SWAP = "unwired_crypto_swap"
    UNCORROBORATED_DELISTING = "uncorroborated_delisting"
    EMPTY_AUTHORITY = "empty_authority"
    UNAVAILABLE_AUTHORITY = "unavailable_authority"
    CIRCUIT_BREAKER_TRIPPED = "circuit_breaker_tripped"
    SYMBOL_CONFLICT = "symbol_conflict"
    MISSING_LISTING_DATE = "missing_listing_date"


@dataclass(frozen=True)
class CircuitBreakerThresholds:
    """Maximum safe daily catalog mutation counts before tripping the breaker."""

    max_us_retirements: int = 50
    max_us_additions: int = 200
    max_crypto_retirements: int = 20
    max_ashare_retirements: int = 10
    max_ashare_additions: int = 200


DEFAULT_CIRCUIT_BREAKER_THRESHOLDS = CircuitBreakerThresholds()


@dataclass(frozen=True)
class CatalogSyncOptions:
    """Configuration options for one daily catalog sync planning run."""

    thresholds: CircuitBreakerThresholds = DEFAULT_CIRCUIT_BREAKER_THRESHOLDS
    allowlisted_etfs: frozenset[str] | None = None
    wired_crypto_swap_symbols: frozenset[str] = frozenset()
    crypto_canonical_resolver: Callable[[str], str] | None = None
    excluded_crypto_swap_symbols: frozenset[str] = frozenset()


DEFAULT_CATALOG_SYNC_OPTIONS = CatalogSyncOptions()


@dataclass(frozen=True)
class CatalogAddition:
    """One newly listed instrument planned for additive catalog insertion."""

    instrument_id: str
    fetch_symbol: str
    asset_class: AssetClass
    name: str
    exchange: str
    listing_date: dt.date
    reason: str


@dataclass(frozen=True)
class CatalogRetirement:
    """One corroborated delisted instrument planned for monotonic retirement."""

    instrument_id: str
    asset_class: AssetClass
    delisting_date: dt.date
    reason: str


@dataclass(frozen=True)
class CatalogHaltUpdate:
    """One exchange trading-halt state update (set on open halt, ``None`` on resumption)."""

    instrument_id: str
    asset_class: AssetClass
    halted_since: dt.date | None
    reason: str


@dataclass(frozen=True)
class CatalogSyncAnomaly:
    """One non-mutating anomaly, warning, or circuit-breaker finding."""

    kind: CatalogSyncAnomalyKind
    asset_class: AssetClass | None
    symbol: str
    detail: str


@dataclass(frozen=True)
class CatalogSyncPlan:
    """Deterministic daily catalog sync plan produced with zero I/O."""

    as_of: dt.date
    additions: tuple[CatalogAddition, ...]
    retirements: tuple[CatalogRetirement, ...]
    anomalies: tuple[CatalogSyncAnomaly, ...]
    circuit_breaker_tripped: bool
    circuit_breaker_reasons: tuple[str, ...] = ()
    halt_updates: tuple[CatalogHaltUpdate, ...] = ()
    addition_backlog_classes: frozenset[AssetClass] = frozenset()
    safety_breaker_tripped: bool = False


@dataclass(frozen=True)
class USEquityDirectoryEntry:
    """One live listing row from Nasdaq Trader (nasdaqlisted/otherlisted)."""

    ticker: str
    name: str
    exchange: str
    is_etf: bool
    is_test_issue: bool


@dataclass(frozen=True)
class USEquityReferenceTicker:
    """One active reference record from Polygon /v3/reference/tickers."""

    ticker: str
    name: str
    primary_exchange: str
    security_type: str
    active: bool
    listing_date: dt.date | None
    delisted_date: dt.date | None = None
    # Cataloged ticker this one replaced; ``listing_date`` is then the day of the change.
    renamed_from: str | None = None


@dataclass(frozen=True)
class USEquityAuthoritySnapshot:
    """All US equity listing/delisting authority inputs for one sync run."""

    directory: Mapping[str, USEquityDirectoryEntry]
    active_reference: Mapping[str, USEquityReferenceTicker]
    delisting_evidence: Mapping[str, DelistingEvidence]
    # Ticker -> halt start date for open exchange trading halts (empty resumption date).
    # ``None`` when the halt feed was unavailable: no halt state is mutated or cleared.
    open_halts: Mapping[str, dt.date] | None = None


@dataclass(frozen=True)
class CryptoRetirementEvidence:
    """Two-signal retirement evidence for one active cataloged crypto instrument."""

    instrument_id: str
    venue: str
    asset_class: AssetClass
    venue_primary_delisted: bool
    venue_secondary_confirmed: bool
    delisting_date: dt.date | None
    detail: str


@dataclass(frozen=True)
class CryptoNewSwapCandidate:
    """One live USDT-margined perpetual swap contract discovered from a venue."""

    coin: str
    inst_id: str
    venue: str
    listing_date: dt.date
    ct_val: float
    asset_class: AssetClass = AssetClass.CRYPTO_PERP


@dataclass(frozen=True)
class CryptoAuthoritySnapshot:
    """All crypto venue authority inputs for one sync run."""

    authority_row_counts: Mapping[str, int]
    retirement_evidence: tuple[CryptoRetirementEvidence, ...]
    live_crypto_swaps: tuple[CryptoNewSwapCandidate, ...]


@dataclass(frozen=True)
class AShareDelistingEvidence:
    """Two-signal delisting evidence for one active cataloged A-share."""

    symbol: str
    in_exchange_delisted_list: bool
    halted_or_zero_vol_quote: bool
    delisting_date: dt.date | None
    detail: str


@dataclass(frozen=True)
class AShareCsiConstituent:
    """One live CSI 300 constituent with its official exchange listing date."""

    symbol: str
    fetch_symbol: str
    name: str
    exchange: str
    listing_date: dt.date | None


@dataclass(frozen=True)
class AShareAuthoritySnapshot:
    """All A-share exchange and CSI 300 authority inputs for one sync run."""

    csi300_constituents: tuple[AShareCsiConstituent, ...]
    delisting_evidence: tuple[AShareDelistingEvidence, ...]
    exchange_directory_count: int
    sse_directory_count: int | None = None
    szse_directory_count: int | None = None
    exchange_listings: tuple[AShareCsiConstituent, ...] = ()


@dataclass(frozen=True)
class DailySyncInputs:
    """Top-level authority bundle handed to :func:`plan_daily_catalog_sync`."""

    us_equity: USEquityAuthoritySnapshot | None = None
    crypto: CryptoAuthoritySnapshot | None = None
    a_share: AShareAuthoritySnapshot | None = None


def apply_monotonic_delisting_guard(
    existing: CanonicalInstrument | None,
    incoming: CanonicalInstrument,
    *,
    allow_clear_delisting: bool = False,
) -> CanonicalInstrument:
    """Never clear an existing ``delisting_date`` or live-synced ``halted_since`` unless
    explicitly overridden.

    Shared by both the daily ``catalog_refresh`` job and ``migrate_to_canonical``
    so a stale static seed migration cannot clobber a live-synced retirement or halt state.
    """
    if allow_clear_delisting or existing is None:
        return incoming
    updates: dict[str, dt.date] = {}
    if existing.delisting_date is not None and incoming.delisting_date is None:
        updates["delisting_date"] = existing.delisting_date
    if existing.halted_since is not None and incoming.halted_since is None:
        updates["halted_since"] = existing.halted_since
    if updates:
        return incoming.model_copy(update=updates)
    return incoming


def is_clean_us_equity_addition(
    directory_entry: USEquityDirectoryEntry,
    ref_entry: USEquityReferenceTicker,
    *,
    allowlisted_etfs: frozenset[str] | None = None,
) -> bool:
    """Return True iff a 2-authority US listing is a clean common stock/ADRC or primary ETF."""
    if directory_entry.is_test_issue or not ref_entry.active:
        return False
    if ref_entry.primary_exchange not in US_PRIMARY_MIC_TO_EXCHANGE_CODE:
        return False

    ticker = normalize_us_ticker(ref_entry.ticker)
    sec_type = ref_entry.security_type.strip().upper()
    if sec_type == _US_ETF_SECURITY_TYPE or directory_entry.is_etf:
        if sec_type != _US_ETF_SECURITY_TYPE or not directory_entry.is_etf:
            return False
        if _US_JUNK_TICKER_RE.search(ref_entry.ticker.strip()):
            return False
        if allowlisted_etfs is not None:
            return ticker in allowlisted_etfs
        return True
    if sec_type not in ALLOWED_US_EQUITY_SECURITY_TYPES:
        return False

    if _US_JUNK_TICKER_RE.search(ref_entry.ticker.strip()):
        return False
    if len(ticker) == 5 and ticker[-1] in _US_FIVE_LETTER_JUNK_SUFFIX:
        combined_name = f"{directory_entry.name} {ref_entry.name}"
        if _US_JUNK_NAME_RE.search(combined_name):
            return False
    if _US_JUNK_NAME_RE.search(directory_entry.name) or _US_JUNK_NAME_RE.search(ref_entry.name):
        return False
    return True


def _resolve_us_canonical_id(
    ticker: str,
    existing_by_id: Mapping[str, CanonicalInstrument],
) -> tuple[str, bool]:
    """Return ``(canonical_id, has_conflict)`` using only registered ``-EQ`` aliases.

    Unregistered non-equity collisions return ``(ticker, True)`` so the planner
    emits a report-only ``SYMBOL_CONFLICT`` anomaly instead of minting an
    unregistered ``<TICKER>-EQ`` id that downstream ticker resolution rejects.
    """
    aliased = _US_EQUITY_CRYPTO_COLLISION_ALIASES.get(ticker)
    if aliased is not None:
        held = existing_by_id.get(aliased)
        if held is not None and held.asset_class is not AssetClass.US_EQUITY:
            return aliased, True
        return aliased, False

    held_bare = existing_by_id.get(ticker)
    if held_bare is not None and held_bare.asset_class is not AssetClass.US_EQUITY:
        return ticker, True
    return ticker, False


def _plan_us_equity_retirements(
    existing_by_id: Mapping[str, CanonicalInstrument],
    snapshot: USEquityAuthoritySnapshot,
    *,
    as_of: dt.date,
) -> tuple[list[CatalogRetirement], list[CatalogSyncAnomaly]]:
    retirements: list[CatalogRetirement] = []
    anomalies: list[CatalogSyncAnomaly] = []

    for inst in sorted(existing_by_id.values(), key=lambda item: item.instrument_id):
        if inst.asset_class is not AssetClass.US_EQUITY:
            continue
        fetch_ticker = normalize_us_ticker(us_equity_ticker_from_canonical(inst.instrument_id))
        if inst.delisting_date is not None:
            ref = snapshot.active_reference.get(fetch_ticker)
            if fetch_ticker in snapshot.directory and ref is not None and ref.active:
                anomalies.append(
                    CatalogSyncAnomaly(
                        kind=CatalogSyncAnomalyKind.REUSED_TICKER_DETECTED,
                        asset_class=AssetClass.US_EQUITY,
                        symbol=inst.instrument_id,
                        detail=(
                            f"existing delisting_date={inst.delisting_date.isoformat()} preserved; "
                            f"ticker {fetch_ticker} is active in exchange directory and reference "
                            f"authority (name={ref.name!r})"
                        ),
                    )
                )
            continue

        evidence = snapshot.delisting_evidence.get(
            inst.instrument_id
        ) or snapshot.delisting_evidence.get(fetch_ticker)
        if evidence is None:
            continue

        seed_entry = USEquitySeedEntry(
            symbol=inst.instrument_id,
            fetch_symbol=fetch_ticker,
            name=inst.name,
            exchange=inst.exchange or "",
            listing_date=inst.listing_date.isoformat() if inst.listing_date is not None else None,
            delisting_date=None,
        )
        decision = evaluate_us_equity_delisting(seed_entry, evidence, as_of=as_of)
        if (
            decision.status is DelistingDecisionStatus.CONFIRMED_DELISTED
            and decision.delisting_date is not None
        ):
            retirements.append(
                CatalogRetirement(
                    instrument_id=inst.instrument_id,
                    asset_class=AssetClass.US_EQUITY,
                    delisting_date=decision.delisting_date,
                    reason=decision.reason,
                )
            )
        elif decision.status is DelistingDecisionStatus.INVALID_DATE:
            anomalies.append(
                CatalogSyncAnomaly(
                    kind=CatalogSyncAnomalyKind.UNCORROBORATED_DELISTING,
                    asset_class=AssetClass.US_EQUITY,
                    symbol=inst.instrument_id,
                    detail=f"{decision.status.value}: {decision.reason}",
                )
            )
    return retirements, anomalies


def _plan_us_equity_additions(
    existing_by_id: Mapping[str, CanonicalInstrument],
    snapshot: USEquityAuthoritySnapshot,
    *,
    allowlisted_etfs: frozenset[str] | None,
) -> tuple[list[CatalogAddition], list[CatalogSyncAnomaly]]:
    additions: list[CatalogAddition] = []
    anomalies: list[CatalogSyncAnomaly] = []

    existing_us_tickers = {
        normalize_us_ticker(us_equity_ticker_from_canonical(inst.instrument_id))
        for inst in existing_by_id.values()
        if inst.asset_class is AssetClass.US_EQUITY
    }
    normalized_allowlisted_etfs = (
        None
        if allowlisted_etfs is None
        else frozenset(normalize_us_ticker(t) for t in allowlisted_etfs)
    )

    for ticker in sorted(snapshot.directory):
        norm_ticker = normalize_us_ticker(ticker)
        if norm_ticker in existing_us_tickers:
            continue
        ref = snapshot.active_reference.get(norm_ticker)
        if ref is None:
            continue
        dir_entry = snapshot.directory[ticker]
        if not is_clean_us_equity_addition(
            dir_entry, ref, allowlisted_etfs=normalized_allowlisted_etfs
        ):
            continue

        canonical_id, has_conflict = _resolve_us_canonical_id(norm_ticker, existing_by_id)
        if has_conflict:
            anomalies.append(
                CatalogSyncAnomaly(
                    kind=CatalogSyncAnomalyKind.SYMBOL_CONFLICT,
                    asset_class=AssetClass.US_EQUITY,
                    symbol=canonical_id,
                    detail=(
                        f"cannot add US equity {norm_ticker}: {canonical_id!r} held by other class"
                    ),
                )
            )
            continue
        if canonical_id in existing_by_id:
            continue

        if ref.listing_date is None:
            anomalies.append(
                CatalogSyncAnomaly(
                    kind=CatalogSyncAnomalyKind.MISSING_LISTING_DATE,
                    asset_class=AssetClass.US_EQUITY,
                    symbol=canonical_id,
                    detail=f"2-authority US listing {norm_ticker} lacks reference listing_date",
                )
            )
            continue

        exchange_code = US_PRIMARY_MIC_TO_EXCHANGE_CODE[ref.primary_exchange]
        renamed = f", renamed from {ref.renamed_from}" if ref.renamed_from else ""
        additions.append(
            CatalogAddition(
                instrument_id=canonical_id,
                fetch_symbol=norm_ticker,
                asset_class=AssetClass.US_EQUITY,
                name=(ref.name or dir_entry.name).strip(),
                exchange=exchange_code,
                listing_date=ref.listing_date,
                reason=(
                    f"2-authority live listing ({ref.security_type}, "
                    f"mic={ref.primary_exchange}{renamed})"
                ),
            )
        )
    return additions, anomalies


def _plan_us_equity_halts(
    existing_by_id: Mapping[str, CanonicalInstrument],
    open_halts: Mapping[str, dt.date] | None,
    *,
    retiring_ids: frozenset[str],
    as_of: dt.date,
) -> list[CatalogHaltUpdate]:
    """Plan open trading-halt updates for active US equities (no-op when feed is absent)."""
    if open_halts is None:
        return []
    updates: list[CatalogHaltUpdate] = []
    for inst in sorted(existing_by_id.values(), key=lambda item: item.instrument_id):
        if (
            inst.asset_class is not AssetClass.US_EQUITY
            or inst.delisting_date is not None
            or inst.instrument_id in retiring_ids
        ):
            continue
        fetch_ticker = normalize_us_ticker(us_equity_ticker_from_canonical(inst.instrument_id))
        live_halt = open_halts.get(fetch_ticker)
        if live_halt is not None and live_halt <= as_of:
            if inst.halted_since != live_halt:
                updates.append(
                    CatalogHaltUpdate(
                        instrument_id=inst.instrument_id,
                        asset_class=AssetClass.US_EQUITY,
                        halted_since=live_halt,
                        reason=f"open exchange trading halt since {live_halt.isoformat()}",
                    )
                )
        elif live_halt is None and inst.halted_since is not None:
            updates.append(
                CatalogHaltUpdate(
                    instrument_id=inst.instrument_id,
                    asset_class=AssetClass.US_EQUITY,
                    halted_since=None,
                    reason="trading resumed (absent from open exchange trade halts)",
                )
            )
    return updates


def _plan_us_equity(
    existing_by_id: Mapping[str, CanonicalInstrument],
    snapshot: USEquityAuthoritySnapshot,
    *,
    as_of: dt.date,
    allowlisted_etfs: frozenset[str] | None,
) -> tuple[
    list[CatalogAddition],
    list[CatalogRetirement],
    list[CatalogHaltUpdate],
    list[CatalogSyncAnomaly],
    list[str],
]:
    anomalies: list[CatalogSyncAnomaly] = []
    breaker_reasons: list[str] = []

    if not snapshot.directory:
        detail = "us_equity primary exchange directory returned 0 rows"
        anomalies.append(
            CatalogSyncAnomaly(
                kind=CatalogSyncAnomalyKind.EMPTY_AUTHORITY,
                asset_class=AssetClass.US_EQUITY,
                symbol="US_EXCHANGE_DIRECTORY",
                detail=detail,
            )
        )
        breaker_reasons.append(detail)
    if not snapshot.active_reference:
        detail = "us_equity reference ticker authority returned 0 active rows"
        anomalies.append(
            CatalogSyncAnomaly(
                kind=CatalogSyncAnomalyKind.EMPTY_AUTHORITY,
                asset_class=AssetClass.US_EQUITY,
                symbol="US_REFERENCE_TICKERS",
                detail=detail,
            )
        )
        breaker_reasons.append(detail)
    if snapshot.open_halts is None:
        anomalies.append(
            CatalogSyncAnomaly(
                kind=CatalogSyncAnomalyKind.UNAVAILABLE_AUTHORITY,
                asset_class=AssetClass.US_EQUITY,
                symbol="US_TRADE_HALTS",
                detail="us_equity trade halt feed unavailable: halt state left unchanged",
            )
        )

    retirements, ret_anomalies = _plan_us_equity_retirements(existing_by_id, snapshot, as_of=as_of)
    additions, add_anomalies = _plan_us_equity_additions(
        existing_by_id, snapshot, allowlisted_etfs=allowlisted_etfs
    )
    retiring_ids = frozenset(r.instrument_id for r in retirements)
    halt_updates = _plan_us_equity_halts(
        existing_by_id, snapshot.open_halts, retiring_ids=retiring_ids, as_of=as_of
    )
    anomalies.extend(ret_anomalies)
    anomalies.extend(add_anomalies)
    return additions, retirements, halt_updates, anomalies, breaker_reasons


def _plan_crypto_retirements(
    existing_by_id: Mapping[str, CanonicalInstrument],
    evidence_rows: Sequence[CryptoRetirementEvidence],
    *,
    as_of: dt.date,
) -> tuple[list[CatalogRetirement], list[CatalogSyncAnomaly]]:
    retirements: list[CatalogRetirement] = []
    anomalies: list[CatalogSyncAnomaly] = []
    for ev in sorted(evidence_rows, key=lambda item: item.instrument_id):
        existing = existing_by_id.get(ev.instrument_id)
        if existing is None or existing.delisting_date is not None:
            continue
        if ev.venue_primary_delisted and ev.venue_secondary_confirmed:
            delist_date = ev.delisting_date or as_of
            if delist_date > as_of or (
                existing.listing_date is not None and delist_date < existing.listing_date
            ):
                anomalies.append(
                    CatalogSyncAnomaly(
                        kind=CatalogSyncAnomalyKind.UNCORROBORATED_DELISTING,
                        asset_class=existing.asset_class,
                        symbol=ev.instrument_id,
                        detail=(
                            f"invalid crypto delisting_date={delist_date.isoformat()} "
                            f"for {ev.venue}: {ev.detail}"
                        ),
                    )
                )
                continue
            retirements.append(
                CatalogRetirement(
                    instrument_id=ev.instrument_id,
                    asset_class=existing.asset_class,
                    delisting_date=delist_date,
                    reason=f"{ev.venue} 2-signal retirement: {ev.detail}",
                )
            )
        elif ev.venue_primary_delisted or ev.venue_secondary_confirmed:
            anomalies.append(
                CatalogSyncAnomaly(
                    kind=CatalogSyncAnomalyKind.UNCORROBORATED_DELISTING,
                    asset_class=existing.asset_class,
                    symbol=ev.instrument_id,
                    detail=f"{ev.venue} single-signal retirement skipped: {ev.detail}",
                )
            )
    return retirements, anomalies


def _plan_crypto_additions(
    existing_by_id: Mapping[str, CanonicalInstrument],
    live_crypto_swaps: Sequence[CryptoNewSwapCandidate],
    *,
    options: CatalogSyncOptions,
) -> tuple[list[CatalogAddition], list[CatalogSyncAnomaly]]:
    additions: list[CatalogAddition] = []
    anomalies: list[CatalogSyncAnomaly] = []
    excluded = frozenset(
        symbol.strip().upper() for symbol in options.excluded_crypto_swap_symbols if symbol.strip()
    )
    resolver = options.crypto_canonical_resolver
    for cand in sorted(live_crypto_swaps, key=lambda item: item.coin):
        if cand.asset_class is not AssetClass.CRYPTO_PERP:
            continue
        coin = cand.coin.strip().upper()
        canonical_id = resolver(coin) if resolver is not None else coin
        if coin in excluded or canonical_id.strip().upper() in excluded:
            continue
        existing = existing_by_id.get(canonical_id)
        if existing is not None:
            is_delisted_perp = (
                existing.asset_class is AssetClass.CRYPTO_PERP
                and existing.delisting_date is not None
            )
            if is_delisted_perp and existing.delisting_date is not None:
                anomalies.append(
                    CatalogSyncAnomaly(
                        kind=CatalogSyncAnomalyKind.REUSED_TICKER_DETECTED,
                        asset_class=AssetClass.CRYPTO_PERP,
                        symbol=canonical_id,
                        detail=(
                            f"delisted {cand.venue} swap {canonical_id} "
                            f"(delisting_date={existing.delisting_date.isoformat()}) "
                            f"reappeared live as {cand.inst_id}; preserved"
                        ),
                    )
                )
            continue

        if coin not in options.wired_crypto_swap_symbols:
            anomalies.append(
                CatalogSyncAnomaly(
                    kind=CatalogSyncAnomalyKind.UNWIRED_CRYPTO_SWAP,
                    asset_class=AssetClass.CRYPTO_PERP,
                    symbol=coin,
                    detail=(
                        f"live {cand.venue} swap {cand.inst_id} (ctVal={cand.ct_val}, "
                        f"listed={cand.listing_date.isoformat()}) is absent from "
                        "contract-size / volume-unit cutover tables; report-only"
                    ),
                )
            )
            continue

        additions.append(
            CatalogAddition(
                instrument_id=canonical_id,
                fetch_symbol=cand.inst_id,
                asset_class=AssetClass.CRYPTO_PERP,
                name=f"{coin}/USDT perpetual swap",
                exchange=cand.venue,
                listing_date=cand.listing_date,
                reason=f"wired {cand.venue} USDT-SWAP live listing (ctVal={cand.ct_val})",
            )
        )
    return additions, anomalies


def _plan_crypto(
    existing_by_id: Mapping[str, CanonicalInstrument],
    snapshot: CryptoAuthoritySnapshot,
    *,
    as_of: dt.date,
    options: CatalogSyncOptions,
) -> tuple[
    list[CatalogAddition],
    list[CatalogRetirement],
    list[CatalogSyncAnomaly],
    list[str],
]:
    anomalies: list[CatalogSyncAnomaly] = []
    breaker_reasons: list[str] = []

    if not snapshot.authority_row_counts:
        detail = "crypto authority returned no venue row counts"
        anomalies.append(
            CatalogSyncAnomaly(
                kind=CatalogSyncAnomalyKind.EMPTY_AUTHORITY,
                asset_class=AssetClass.CRYPTO_PERP,
                symbol="CRYPTO_VENUES",
                detail=detail,
            )
        )
        breaker_reasons.append(detail)
    else:
        for venue, row_count in sorted(snapshot.authority_row_counts.items()):
            if row_count <= 0:
                detail = f"crypto venue {venue} authority returned 0 rows"
                anomalies.append(
                    CatalogSyncAnomaly(
                        kind=CatalogSyncAnomalyKind.EMPTY_AUTHORITY,
                        asset_class=AssetClass.CRYPTO_PERP,
                        symbol=venue,
                        detail=detail,
                    )
                )
                breaker_reasons.append(detail)

    retirements, ret_anomalies = _plan_crypto_retirements(
        existing_by_id, snapshot.retirement_evidence, as_of=as_of
    )
    additions, add_anomalies = _plan_crypto_additions(
        existing_by_id,
        snapshot.live_crypto_swaps,
        options=options,
    )
    anomalies.extend(ret_anomalies)
    anomalies.extend(add_anomalies)
    return additions, retirements, anomalies, breaker_reasons


def _check_a_share_authorities(
    snapshot: AShareAuthoritySnapshot,
) -> tuple[list[CatalogSyncAnomaly], list[str]]:
    anomalies: list[CatalogSyncAnomaly] = []
    breaker_reasons: list[str] = []

    if not snapshot.csi300_constituents:
        detail = "a_share CSI 300 constituent authority returned 0 rows"
        anomalies.append(
            CatalogSyncAnomaly(
                kind=CatalogSyncAnomalyKind.EMPTY_AUTHORITY,
                asset_class=AssetClass.A_SHARE,
                symbol="CSI300",
                detail=detail,
            )
        )
        breaker_reasons.append(detail)

    if snapshot.exchange_directory_count <= 0:
        detail = "a_share SSE/SZSE exchange directory returned 0 rows"
        anomalies.append(
            CatalogSyncAnomaly(
                kind=CatalogSyncAnomalyKind.EMPTY_AUTHORITY,
                asset_class=AssetClass.A_SHARE,
                symbol="SSE_SZSE_DIRECTORY",
                detail=detail,
            )
        )
        breaker_reasons.append(detail)
        return anomalies, breaker_reasons

    for exchange_symbol, count in (
        ("SSE_DIRECTORY", snapshot.sse_directory_count),
        ("SZSE_DIRECTORY", snapshot.szse_directory_count),
    ):
        if count is not None and count <= 0:
            detail = f"a_share {exchange_symbol} returned 0 rows"
            anomalies.append(
                CatalogSyncAnomaly(
                    kind=CatalogSyncAnomalyKind.EMPTY_AUTHORITY,
                    asset_class=AssetClass.A_SHARE,
                    symbol=exchange_symbol,
                    detail=detail,
                )
            )
            breaker_reasons.append(detail)
    return anomalies, breaker_reasons


def _merge_a_share_addition_candidates(
    snapshot: AShareAuthoritySnapshot,
) -> dict[str, tuple[AShareCsiConstituent, str]]:
    candidates: dict[str, tuple[AShareCsiConstituent, str]] = {}
    for entry in snapshot.exchange_listings:
        candidates[entry.symbol] = (
            entry,
            f"live {entry.exchange.strip()} exchange listing with official listing date",
        )
    for constituent in snapshot.csi300_constituents:
        prior = candidates.get(constituent.symbol)
        if prior is None:
            candidates[constituent.symbol] = (
                constituent,
                "live CSI 300 constituent with official exchange listing date",
            )
            continue
        prior_entry, _ = prior
        candidates[constituent.symbol] = (
            AShareCsiConstituent(
                symbol=constituent.symbol,
                fetch_symbol=constituent.fetch_symbol,
                name=constituent.name.strip() or prior_entry.name.strip(),
                exchange=constituent.exchange.strip() or prior_entry.exchange.strip(),
                listing_date=constituent.listing_date or prior_entry.listing_date,
            ),
            "live CSI 300 constituent with official exchange listing date",
        )
    return candidates


def _plan_a_share(
    existing_by_id: Mapping[str, CanonicalInstrument],
    snapshot: AShareAuthoritySnapshot,
    *,
    as_of: dt.date,
) -> tuple[
    list[CatalogAddition],
    list[CatalogRetirement],
    list[CatalogSyncAnomaly],
    list[str],
]:
    additions: list[CatalogAddition] = []
    retirements: list[CatalogRetirement] = []
    anomalies, breaker_reasons = _check_a_share_authorities(snapshot)

    # 1. Retirements: SSE/SZSE delisted list corroborated by halted/0-vol quote.
    #    Exited CSI 300 constituents NOT on the delisted list remain active.
    for ev in sorted(snapshot.delisting_evidence, key=lambda item: item.symbol):
        existing = existing_by_id.get(ev.symbol)
        if (
            existing is None
            or existing.asset_class is not AssetClass.A_SHARE
            or existing.delisting_date is not None
        ):
            continue
        if ev.in_exchange_delisted_list and ev.halted_or_zero_vol_quote:
            delist_date = ev.delisting_date or as_of
            if delist_date > as_of or (
                existing.listing_date is not None and delist_date < existing.listing_date
            ):
                anomalies.append(
                    CatalogSyncAnomaly(
                        kind=CatalogSyncAnomalyKind.UNCORROBORATED_DELISTING,
                        asset_class=AssetClass.A_SHARE,
                        symbol=ev.symbol,
                        detail=(
                            f"invalid A-share delisting_date={delist_date.isoformat()}: {ev.detail}"
                        ),
                    )
                )
                continue
            retirements.append(
                CatalogRetirement(
                    instrument_id=ev.symbol,
                    asset_class=AssetClass.A_SHARE,
                    delisting_date=delist_date,
                    reason=f"SSE/SZSE delisted + halted/0-vol corroborated: {ev.detail}",
                )
            )
        elif ev.in_exchange_delisted_list or ev.halted_or_zero_vol_quote:
            anomalies.append(
                CatalogSyncAnomaly(
                    kind=CatalogSyncAnomalyKind.UNCORROBORATED_DELISTING,
                    asset_class=AssetClass.A_SHARE,
                    symbol=ev.symbol,
                    detail=f"A-share single-signal retirement skipped: {ev.detail}",
                )
            )

    # 2. Additions: live SSE/SZSE exchange listings and CSI 300 constituents with official dates.
    candidates_by_symbol = _merge_a_share_addition_candidates(snapshot)

    for symbol in sorted(candidates_by_symbol):
        constituent, add_reason = candidates_by_symbol[symbol]
        existing = existing_by_id.get(constituent.symbol)
        if existing is not None:
            if existing.asset_class is not AssetClass.A_SHARE:
                anomalies.append(
                    CatalogSyncAnomaly(
                        kind=CatalogSyncAnomalyKind.SYMBOL_CONFLICT,
                        asset_class=AssetClass.A_SHARE,
                        symbol=constituent.symbol,
                        detail=(
                            f"A-share listing {constituent.symbol} collides with "
                            f"{existing.asset_class.value}"
                        ),
                    )
                )
            elif existing.delisting_date is not None:
                anomalies.append(
                    CatalogSyncAnomaly(
                        kind=CatalogSyncAnomalyKind.REUSED_TICKER_DETECTED,
                        asset_class=AssetClass.A_SHARE,
                        symbol=constituent.symbol,
                        detail=(
                            f"delisted A-share {constituent.symbol} "
                            f"(delisting_date={existing.delisting_date.isoformat()}) "
                            "appeared in live exchange/CSI 300 listings; preserved"
                        ),
                    )
                )
            continue

        if constituent.listing_date is None:
            anomalies.append(
                CatalogSyncAnomaly(
                    kind=CatalogSyncAnomalyKind.MISSING_LISTING_DATE,
                    asset_class=AssetClass.A_SHARE,
                    symbol=constituent.symbol,
                    detail=(
                        f"A-share listing {constituent.fetch_symbol} lacks official "
                        "exchange listing_date"
                    ),
                )
            )
            continue

        additions.append(
            CatalogAddition(
                instrument_id=constituent.symbol,
                fetch_symbol=constituent.fetch_symbol,
                asset_class=AssetClass.A_SHARE,
                name=constituent.name.strip(),
                exchange=constituent.exchange.strip(),
                listing_date=constituent.listing_date,
                reason=add_reason,
            )
        )

    return additions, retirements, anomalies, breaker_reasons


def plan_daily_catalog_sync(
    existing_instruments: Sequence[CanonicalInstrument],
    inputs: DailySyncInputs,
    *,
    as_of: dt.date,
    options: CatalogSyncOptions = DEFAULT_CATALOG_SYNC_OPTIONS,
) -> CatalogSyncPlan:
    """Compute a deterministic daily catalog sync plan across all enabled asset classes."""
    existing_by_id = {inst.instrument_id: inst for inst in existing_instruments}

    additions: list[CatalogAddition] = []
    retirements: list[CatalogRetirement] = []
    halt_updates: list[CatalogHaltUpdate] = []
    anomalies: list[CatalogSyncAnomaly] = []
    breaker_reasons: list[str] = []

    if inputs.us_equity is not None:
        us_add, us_ret, us_halts, us_anom, us_breaks = _plan_us_equity(
            existing_by_id,
            inputs.us_equity,
            as_of=as_of,
            allowlisted_etfs=options.allowlisted_etfs,
        )
        additions.extend(us_add)
        retirements.extend(us_ret)
        halt_updates.extend(us_halts)
        anomalies.extend(us_anom)
        breaker_reasons.extend(us_breaks)

    if inputs.crypto is not None:
        cr_add, cr_ret, cr_anom, cr_breaks = _plan_crypto(
            existing_by_id,
            inputs.crypto,
            as_of=as_of,
            options=options,
        )
        additions.extend(cr_add)
        retirements.extend(cr_ret)
        anomalies.extend(cr_anom)
        breaker_reasons.extend(cr_breaks)

    if inputs.a_share is not None:
        as_add, as_ret, as_anom, as_breaks = _plan_a_share(
            existing_by_id,
            inputs.a_share,
            as_of=as_of,
        )
        additions.extend(as_add)
        retirements.extend(as_ret)
        anomalies.extend(as_anom)
        breaker_reasons.extend(as_breaks)

    thresholds = options.thresholds

    us_ret_count = sum(1 for r in retirements if r.asset_class is AssetClass.US_EQUITY)
    us_add_count = sum(1 for a in additions if a.asset_class is AssetClass.US_EQUITY)
    crypto_ret_count = sum(
        1
        for r in retirements
        if r.asset_class
        in (
            AssetClass.CRYPTO_PERP,
            AssetClass.CRYPTO_SPOT,
            AssetClass.TOKENIZED_EQUITY,
            AssetClass.COMMODITY_PERP,
        )
    )
    ashare_ret_count = sum(1 for r in retirements if r.asset_class is AssetClass.A_SHARE)
    ashare_add_count = sum(1 for a in additions if a.asset_class is AssetClass.A_SHARE)

    safety_breaker_tripped = bool(breaker_reasons)
    addition_backlog_classes: set[AssetClass] = set()
    threshold_checks = (
        (
            us_ret_count > thresholds.max_us_retirements,
            AssetClass.US_EQUITY,
            True,
            f"us_equity retirements {us_ret_count} > max {thresholds.max_us_retirements}",
        ),
        (
            us_add_count > thresholds.max_us_additions,
            AssetClass.US_EQUITY,
            False,
            f"us_equity additions {us_add_count} > max {thresholds.max_us_additions}",
        ),
        (
            crypto_ret_count > thresholds.max_crypto_retirements,
            AssetClass.CRYPTO_PERP,
            True,
            f"crypto retirements {crypto_ret_count} > max {thresholds.max_crypto_retirements}",
        ),
        (
            ashare_ret_count > thresholds.max_ashare_retirements,
            AssetClass.A_SHARE,
            True,
            f"a_share retirements {ashare_ret_count} > max {thresholds.max_ashare_retirements}",
        ),
        (
            ashare_add_count > thresholds.max_ashare_additions,
            AssetClass.A_SHARE,
            False,
            f"a_share additions {ashare_add_count} > max {thresholds.max_ashare_additions}",
        ),
    )
    for exceeded, asset_class, is_safety_breaker, message in threshold_checks:
        if exceeded:
            breaker_reasons.append(message)
            if is_safety_breaker:
                safety_breaker_tripped = True
            else:
                addition_backlog_classes.add(asset_class)
            anomalies.append(
                CatalogSyncAnomaly(
                    kind=CatalogSyncAnomalyKind.CIRCUIT_BREAKER_TRIPPED,
                    asset_class=asset_class,
                    symbol=asset_class.value,
                    detail=message,
                )
            )

    return CatalogSyncPlan(
        as_of=as_of,
        additions=tuple(additions),
        retirements=tuple(retirements),
        anomalies=tuple(anomalies),
        circuit_breaker_tripped=bool(breaker_reasons),
        circuit_breaker_reasons=tuple(breaker_reasons),
        halt_updates=tuple(halt_updates),
        addition_backlog_classes=frozenset(addition_backlog_classes),
        safety_breaker_tripped=safety_breaker_tripped,
    )

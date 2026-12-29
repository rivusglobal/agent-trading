"""Ingestion-updated single-object CAS manifests for per-game sports and NBA bar keys."""

from __future__ import annotations

import contextvars
import json
import logging
import threading
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from types import MappingProxyType

from rivus.core.infra.process.state import ProcessCache
from rivus.core.infra.storage.base import (
    ABSENT_VERSION,
    StorageBackend,
    StorageWriteConflictError,
)
from rivus.core.infra.storage.versioned_manifest import (
    UnsupportedManifestVersionError,
    VersionedManifestCache,
    higher_manifest_version,
    parse_manifest_version,
    post_write_version_token,
    read_versioned_manifest,
    write_versioned_manifest,
)
from rivus.core.prediction_markets.discovery.constant import SPORTS_GAME_BAR_KEY_PREFIX
from rivus.core.prediction_markets.game_market.game_slug_league import (
    slug_date,
    slug_market_type,
    validated_sports_league_code,
)
from rivus.core.prediction_markets.game_market.nba_bar_file_span import (
    NbaBarSpan,
    sports_game_spans,
    sports_game_spans_by_frequency,
)
from rivus.core.prediction_markets.game_market.types import GameMarketType

logger = logging.getLogger(__name__)

_NBA_GAME_BAR_KEY_PREFIX = "bar/polymarket_nba_"
_MANIFEST_PREFIX = "bar/shard_index/v1/"
_MANIFEST_VERSION = 1
_SPORTS_GAMESTATE_SUFFIX = "_sg_gamestate.parquet"
_NBA_GAMESTATE_SUFFIX = "_gamestate.parquet"
_DEFAULT_BATCH_CHUNK_SIZE = 50


class GameBarManifestKind(StrEnum):
    """Supported per-game bar key manifests."""

    SPORTS = "sports"
    NBA = "nba"


@dataclass(frozen=True)
class _ManifestSpec:
    manifest_key: str
    bar_prefix: str
    gamestate_suffix: str


_SPECS: dict[GameBarManifestKind, _ManifestSpec] = {
    GameBarManifestKind.SPORTS: _ManifestSpec(
        manifest_key=f"{_MANIFEST_PREFIX}_sports_bar_spans.json",
        bar_prefix=SPORTS_GAME_BAR_KEY_PREFIX,
        gamestate_suffix=_SPORTS_GAMESTATE_SUFFIX,
    ),
    GameBarManifestKind.NBA: _ManifestSpec(
        manifest_key=f"{_MANIFEST_PREFIX}_nba_bar_spans.json",
        bar_prefix=_NBA_GAME_BAR_KEY_PREFIX,
        gamestate_suffix=_NBA_GAMESTATE_SUFFIX,
    ),
}


@dataclass(frozen=True)
class SportsGameSpanEntry:
    """Pre-validated sports game-market manifest entry indexed by ``(frequency, league_code)``."""

    slug: str
    day: date
    market_type: GameMarketType
    span: NbaBarSpan


@dataclass(frozen=True)
class _SportsSpanIndex:
    by_freq: Mapping[str, Mapping[str, NbaBarSpan]]
    by_freq_league: Mapping[str, Mapping[str, Mapping[str, NbaBarSpan]]]
    league_entries: dict[tuple[str, str], tuple[SportsGameSpanEntry, ...]] = field(
        default_factory=dict
    )


_EMPTY_SPANS: Mapping[str, NbaBarSpan] = MappingProxyType({})


def _build_league_entries(
    league_code: str, spans: Mapping[str, NbaBarSpan]
) -> tuple[SportsGameSpanEntry, ...]:
    entries: list[SportsGameSpanEntry] = []
    for slug, span in spans.items():
        if validated_sports_league_code(slug) != league_code:
            continue
        day = slug_date(slug)
        if day is None:
            continue
        entries.append(
            SportsGameSpanEntry(
                slug=slug,
                day=day,
                market_type=slug_market_type(slug),
                span=span,
            )
        )
    entries.sort(key=lambda item: (item.day, item.slug))
    return tuple(entries)


@dataclass(frozen=True)
class _GameBarManifestState:
    keys: tuple[str, ...]
    exists: bool
    unsupported_version: int | None = None
    sports_index_holder: list[_SportsSpanIndex] = field(
        default_factory=list, compare=False, repr=False
    )
    index_lock: threading.Lock = field(default_factory=threading.Lock, compare=False, repr=False)

    def sports_index(self) -> _SportsSpanIndex:
        if self.sports_index_holder:
            return self.sports_index_holder[0]
        with self.index_lock:
            if self.sports_index_holder:
                return self.sports_index_holder[0]
            by_freq_raw = sports_game_spans_by_frequency(self.keys)
            by_freq_league_raw: dict[str, dict[str, dict[str, NbaBarSpan]]] = {}
            for freq, spans in by_freq_raw.items():
                per_league: dict[str, dict[str, NbaBarSpan]] = {}
                for slug, span in spans.items():
                    league_code, sep, _ = slug.partition("-")
                    if not sep:
                        continue
                    per_league.setdefault(league_code, {})[slug] = span
                by_freq_league_raw[freq] = per_league
            by_freq = MappingProxyType(
                {freq: MappingProxyType(spans) for freq, spans in by_freq_raw.items()}
            )
            by_freq_league = MappingProxyType(
                {
                    freq: MappingProxyType(
                        {league: MappingProxyType(lspans) for league, lspans in per_league.items()}
                    )
                    for freq, per_league in by_freq_league_raw.items()
                }
            )
            built = _SportsSpanIndex(by_freq=by_freq, by_freq_league=by_freq_league)
            self.sports_index_holder.append(built)
            return built

    def sports_league_entries(
        self, frequency: str, league_code: str
    ) -> tuple[SportsGameSpanEntry, ...]:
        index = self.sports_index()
        cache_key = (frequency, league_code)
        cached = index.league_entries.get(cache_key)
        if cached is not None:
            return cached
        with self.index_lock:
            cached = index.league_entries.get(cache_key)
            if cached is not None:
                return cached
            built = _build_league_entries(
                league_code, index.by_freq_league.get(frequency, {}).get(league_code, {})
            )
            index.league_entries[cache_key] = built
            return built


_ABSENT_STATE = _GameBarManifestState(keys=(), exists=False)
_manifest_cache: ProcessCache[tuple[str, str, str], tuple[str | None, _GameBarManifestState]] = (
    ProcessCache("rivus.core.prediction_markets.game_market.bar_manifest._manifest_cache")
)
_manifest_lock = threading.Lock()
_manifest_store = VersionedManifestCache(_manifest_cache, _manifest_lock)


@dataclass
class _BatchBuffer:
    depth: int
    chunk_size: int
    additions: set[str]
    removals: set[str]
    lock: threading.Lock = field(default_factory=threading.Lock)


_ACTIVE_BATCHES: contextvars.ContextVar[
    dict[tuple[str, str, GameBarManifestKind], _BatchBuffer] | None
] = contextvars.ContextVar("rivus_game_bar_manifest_batches", default=None)


def manifest_key_for(kind: GameBarManifestKind) -> str:
    """Storage key of the single-object manifest for ``kind``."""
    return _SPECS[kind].manifest_key


def _is_bar_object_key(spec: _ManifestSpec, key: str) -> bool:
    if not (
        key.startswith(spec.bar_prefix)
        and key.endswith(".parquet")
        and not key.endswith(spec.gamestate_suffix)
    ):
        return False
    tail = key[len(spec.bar_prefix) :]
    return "/" not in tail and ".." not in tail


def _decode_manifest(raw: bytes, spec: _ManifestSpec) -> _GameBarManifestState:
    try:
        payload = json.loads(raw.decode("utf-8"))
        raw_version = payload.get("version")
        version = parse_manifest_version(raw_version)
        newer_version = higher_manifest_version(version, _MANIFEST_VERSION)
        if newer_version is not None:
            logger.warning(
                "game_bar_manifest_unsupported_version",
                extra={
                    "key": spec.manifest_key,
                    "version": newer_version,
                    "max_supported_version": _MANIFEST_VERSION,
                },
            )
            return _GameBarManifestState(keys=(), exists=False, unsupported_version=newer_version)
        if version != _MANIFEST_VERSION:
            return _ABSENT_STATE
        raw_keys = payload.get("keys")
        if not isinstance(raw_keys, list):
            return _ABSENT_STATE
        keys = tuple(sorted({str(k) for k in raw_keys if _is_bar_object_key(spec, str(k))}))
    except (UnicodeDecodeError, json.JSONDecodeError, AttributeError, KeyError, TypeError):
        logger.warning("game_bar_manifest_decode_failed", extra={"key": spec.manifest_key})
        return _ABSENT_STATE
    return _GameBarManifestState(keys=keys, exists=True)


def _encode_manifest(keys: Iterable[str]) -> bytes:
    ordered = sorted(set(keys))
    return json.dumps(
        {"version": _MANIFEST_VERSION, "complete": True, "keys": ordered},
        separators=(",", ":"),
    ).encode("utf-8")


def invalidate_game_bar_manifest_cache(
    backend: StorageBackend | None = None, kind: GameBarManifestKind | None = None
) -> None:
    """Clear process-local cached game-bar manifests."""
    with _manifest_lock:
        if backend is None:
            _manifest_cache.clear()
            return
        backend_name = type(backend).__name__
        locator = backend.locator
        if kind is not None:
            _manifest_cache.pop((backend_name, locator, _SPECS[kind].manifest_key), None)
            return
        for key in list(_manifest_cache):
            if key[0] == backend_name and key[1] == locator:
                _manifest_cache.pop(key, None)


def _seed_keys_from_storage(backend: StorageBackend, spec: _ManifestSpec) -> set[str]:
    return {key for key in backend.list_keys(spec.bar_prefix) if _is_bar_object_key(spec, key)}


def _read_game_bar_state(
    backend: StorageBackend, kind: GameBarManifestKind
) -> _GameBarManifestState:
    spec = _SPECS[kind]
    state = read_versioned_manifest(
        backend,
        spec.manifest_key,
        _manifest_store,
        lambda raw: _decode_manifest(raw, spec),
        absent=lambda: _ABSENT_STATE,
    )
    if state.exists:
        return state
    listed = tuple(sorted(_seed_keys_from_storage(backend, spec)))
    if state.unsupported_version is not None:
        return _GameBarManifestState(
            keys=listed,
            exists=False,
            unsupported_version=state.unsupported_version,
        )
    payload = _encode_manifest(listed)
    cas = backend.cas_writer()
    if cas is not None:
        try:
            cas_version = cas.write_bytes_if_match(spec.manifest_key, payload, ABSENT_VERSION)
        except StorageWriteConflictError:
            winner = read_versioned_manifest(
                backend,
                spec.manifest_key,
                _manifest_store,
                lambda raw: _decode_manifest(raw, spec),
                absent=lambda: _ABSENT_STATE,
            )
            return (
                winner
                if winner.exists
                else _GameBarManifestState(
                    keys=listed, exists=False, unsupported_version=winner.unsupported_version
                )
            )
        except PermissionError:
            logger.debug("game_bar_manifest_bootstrap_readonly", extra={"key": spec.manifest_key})
            return _GameBarManifestState(keys=listed, exists=False)
        token = post_write_version_token(backend, spec.manifest_key, cas_version)
        created = _GameBarManifestState(keys=listed, exists=True)
        cache_key = (type(backend).__name__, backend.locator, spec.manifest_key)
        with _manifest_lock:
            if token is not None:
                _manifest_cache[cache_key] = (token, created)
            else:
                _manifest_cache.pop(cache_key, None)
        return created

    def _create_if_absent(raw: bytes | None) -> tuple[bytes, _GameBarManifestState]:
        if raw is not None:
            decoded = _decode_manifest(raw, spec)
            if decoded.unsupported_version is not None:
                raise UnsupportedManifestVersionError(
                    spec.manifest_key, decoded.unsupported_version, _MANIFEST_VERSION
                )
            if decoded.exists:
                return raw, decoded
        return payload, _GameBarManifestState(keys=listed, exists=True)

    try:
        committed = write_versioned_manifest(
            backend,
            spec.manifest_key,
            _manifest_store,
            _create_if_absent,
        )
    except UnsupportedManifestVersionError as exc:
        logger.warning(
            "game_bar_manifest_write_refused_newer_version",
            extra={
                "key": spec.manifest_key,
                "version": exc.found_version,
                "max_supported_version": exc.max_supported_version,
            },
        )
        return _GameBarManifestState(
            keys=listed, exists=False, unsupported_version=exc.found_version
        )
    except PermissionError:
        logger.debug("game_bar_manifest_bootstrap_readonly", extra={"key": spec.manifest_key})
        return _GameBarManifestState(keys=listed, exists=False)
    return committed if committed is not None else _GameBarManifestState(keys=listed, exists=False)


def read_game_bar_keys(backend: StorageBackend, kind: GameBarManifestKind) -> tuple[str, ...]:
    """Return all stored bar object keys for ``kind`` with zero listings once seeded.

    On cold start (when the manifest blob does not exist yet), performs one bounded bootstrap
    listing and CAS-persists the complete manifest so every subsequent request does zero listings.
    When storage holds a newer unsupported manifest version, falls back read-only without writing.
    """
    return _read_game_bar_state(backend, kind).keys


def read_sports_game_spans(backend: StorageBackend, frequency: str) -> Mapping[str, NbaBarSpan]:
    """Return ``{slug: (first_day, last_day)}`` for sports bars at ``frequency`` from ETag-cached
    pre-indexed manifest spans (zero per-request key rescans when warm)."""
    state = _read_game_bar_state(backend, GameBarManifestKind.SPORTS)
    if state.exists:
        return state.sports_index().by_freq.get(frequency, _EMPTY_SPANS)
    return sports_game_spans(state.keys, frequency)


def read_sports_game_spans_by_league(
    backend: StorageBackend, frequency: str, league_code: str
) -> Mapping[str, NbaBarSpan]:
    """Return ``{slug: (first_day, last_day)}`` for ``league_code`` at ``frequency`` from
    ETag-cached pre-indexed manifest spans (O(1) lookup per request when warm)."""
    state = _read_game_bar_state(backend, GameBarManifestKind.SPORTS)
    if state.exists:
        return state.sports_index().by_freq_league.get(frequency, {}).get(league_code, _EMPTY_SPANS)
    prefix = f"{league_code}-"
    return {
        slug: span
        for slug, span in sports_game_spans(state.keys, frequency).items()
        if slug.startswith(prefix)
    }


def read_sports_game_entries_by_league(
    backend: StorageBackend, frequency: str, league_code: str
) -> tuple[SportsGameSpanEntry, ...]:
    """Return pre-validated, day-sorted :class:`SportsGameSpanEntry` rows for ``league_code`` at
    ``frequency``, cached per manifest ETag so warm requests do zero slug regex work."""
    state = _read_game_bar_state(backend, GameBarManifestKind.SPORTS)
    if state.exists:
        return state.sports_league_entries(frequency, league_code)
    prefix = f"{league_code}-"
    raw_spans = {
        slug: span
        for slug, span in sports_game_spans(state.keys, frequency).items()
        if slug.startswith(prefix)
    }
    return _build_league_entries(league_code, raw_spans)


def _apply_manifest_delta(
    backend: StorageBackend,
    kind: GameBarManifestKind,
    additions: Iterable[str],
    removals: Iterable[str],
) -> None:
    spec = _SPECS[kind]
    add_set = {k for k in additions if _is_bar_object_key(spec, k)}
    rem_set = {k for k in removals if _is_bar_object_key(spec, k)}
    if not add_set and not rem_set:
        return
    seeded_on_absent: set[str] | None = None

    def _merge(raw: bytes | None) -> tuple[bytes, _GameBarManifestState]:
        nonlocal seeded_on_absent
        if raw is None:
            if seeded_on_absent is None:
                seeded_on_absent = _seed_keys_from_storage(backend, spec)
            base = set(seeded_on_absent)
        else:
            decoded = _decode_manifest(raw, spec)
            if decoded.unsupported_version is not None:
                raise UnsupportedManifestVersionError(
                    spec.manifest_key, decoded.unsupported_version, _MANIFEST_VERSION
                )
            if decoded.exists:
                base = set(decoded.keys)
            else:
                if seeded_on_absent is None:
                    seeded_on_absent = _seed_keys_from_storage(backend, spec)
                base = set(seeded_on_absent)
        base.difference_update(rem_set)
        base.update(add_set)
        merged = tuple(sorted(base))
        return _encode_manifest(merged), _GameBarManifestState(keys=merged, exists=True)

    try:
        committed = write_versioned_manifest(
            backend,
            spec.manifest_key,
            _manifest_store,
            _merge,
        )
    except UnsupportedManifestVersionError as exc:
        logger.warning(
            "game_bar_manifest_write_refused_newer_version",
            extra={
                "key": spec.manifest_key,
                "version": exc.found_version,
                "max_supported_version": exc.max_supported_version,
            },
        )
        return
    if committed is None:
        raise RuntimeError(f"CAS retries exhausted updating game-bar manifest {spec.manifest_key}")


def record_game_bar_keys(
    backend: StorageBackend, kind: GameBarManifestKind, keys: Iterable[str]
) -> None:
    """Record newly written game bar keys into the manifest (or active context batch buffer)."""
    spec = _SPECS[kind]
    valid = [k for k in keys if _is_bar_object_key(spec, k)]
    if not valid:
        return
    flush_add: list[str] = []
    flush_rem: list[str] = []
    active = _ACTIVE_BATCHES.get()
    buf = None if active is None else active.get((type(backend).__name__, backend.locator, kind))
    if buf is not None:
        with buf.lock:
            buf.additions.update(valid)
            buf.removals.difference_update(valid)
            if len(buf.additions) + len(buf.removals) >= buf.chunk_size:
                flush_add = list(buf.additions)
                flush_rem = list(buf.removals)
                buf.additions.clear()
                buf.removals.clear()
            else:
                return
    if flush_add or flush_rem:
        _apply_manifest_delta(backend, kind, flush_add, flush_rem)
    else:
        _apply_manifest_delta(backend, kind, valid, ())


def remove_game_bar_keys(
    backend: StorageBackend, kind: GameBarManifestKind, keys: Iterable[str]
) -> None:
    """Remove deleted game bar keys from the manifest (or active context batch buffer)."""
    spec = _SPECS[kind]
    valid = [k for k in keys if _is_bar_object_key(spec, k)]
    if not valid:
        return
    flush_add: list[str] = []
    flush_rem: list[str] = []
    active = _ACTIVE_BATCHES.get()
    buf = None if active is None else active.get((type(backend).__name__, backend.locator, kind))
    if buf is not None:
        with buf.lock:
            buf.removals.update(valid)
            buf.additions.difference_update(valid)
            if len(buf.additions) + len(buf.removals) >= buf.chunk_size:
                flush_add = list(buf.additions)
                flush_rem = list(buf.removals)
                buf.additions.clear()
                buf.removals.clear()
            else:
                return
    if flush_add or flush_rem:
        _apply_manifest_delta(backend, kind, flush_add, flush_rem)
    else:
        _apply_manifest_delta(backend, kind, (), valid)


@contextmanager
def batch_game_bar_manifest_updates(
    backend: StorageBackend,
    kind: GameBarManifestKind,
    *,
    chunk_size: int = _DEFAULT_BATCH_CHUNK_SIZE,
) -> Iterator[None]:
    """Coalesce multi-game writes/deletes in this context into bounded CAS commits."""
    batch_key = (type(backend).__name__, backend.locator, kind)
    current = _ACTIVE_BATCHES.get()
    existing = None if current is None else current.get(batch_key)
    token: contextvars.Token[dict[tuple[str, str, GameBarManifestKind], _BatchBuffer] | None] | None
    if existing is None:
        buf = _BatchBuffer(depth=1, chunk_size=max(chunk_size, 1), additions=set(), removals=set())
        updated = {} if current is None else dict(current)
        updated[batch_key] = buf
        token = _ACTIVE_BATCHES.set(updated)
    else:
        with existing.lock:
            existing.depth += 1
        buf = existing
        token = None
    try:
        yield
    finally:
        flush_add: list[str] = []
        flush_rem: list[str] = []
        with buf.lock:
            buf.depth -= 1
            if buf.depth == 0:
                flush_add = list(buf.additions)
                flush_rem = list(buf.removals)
                buf.additions.clear()
                buf.removals.clear()
        if token is not None:
            _ACTIVE_BATCHES.reset(token)
        if flush_add or flush_rem:
            _apply_manifest_delta(backend, kind, flush_add, flush_rem)


def seed_game_bar_manifest(
    backend: StorageBackend, kind: GameBarManifestKind, *, dry_run: bool = False
) -> tuple[str, ...]:
    """Reconcile the live storage listing for ``kind`` into its manifest."""
    spec = _SPECS[kind]
    if dry_run:
        return tuple(sorted(_seed_keys_from_storage(backend, spec)))
    prior_state = read_versioned_manifest(
        backend,
        spec.manifest_key,
        _manifest_store,
        lambda raw: _decode_manifest(raw, spec),
        absent=lambda: _ABSENT_STATE,
    )
    listed = _seed_keys_from_storage(backend, spec)
    if prior_state.unsupported_version is not None:
        logger.warning(
            "game_bar_manifest_seed_refused_newer_version",
            extra={
                "key": spec.manifest_key,
                "version": prior_state.unsupported_version,
                "max_supported_version": _MANIFEST_VERSION,
            },
        )
        return tuple(sorted(listed))
    before_keys = set(prior_state.keys)

    def _merge(raw: bytes | None) -> tuple[bytes, _GameBarManifestState]:
        if raw is not None:
            decoded = _decode_manifest(raw, spec)
            if decoded.unsupported_version is not None:
                raise UnsupportedManifestVersionError(
                    spec.manifest_key, decoded.unsupported_version, _MANIFEST_VERSION
                )
            current_keys = set(decoded.keys)
        else:
            current_keys = set()
        concurrent_additions = current_keys - before_keys
        merged = tuple(sorted(listed | concurrent_additions))
        return _encode_manifest(merged), _GameBarManifestState(keys=merged, exists=True)

    try:
        committed = write_versioned_manifest(
            backend,
            spec.manifest_key,
            _manifest_store,
            _merge,
        )
    except UnsupportedManifestVersionError as exc:
        logger.warning(
            "game_bar_manifest_seed_refused_newer_version",
            extra={
                "key": spec.manifest_key,
                "version": exc.found_version,
                "max_supported_version": exc.max_supported_version,
            },
        )
        return tuple(sorted(listed))
    if committed is None:
        raise RuntimeError(f"CAS retries exhausted seeding game-bar manifest {spec.manifest_key}")
    return committed.keys

"""THE mapper from a :class:`ClosureObjectRequirement` to where it lives.

The parent stages a declared object from the durable store into the child's staging
root; the child reads it back out. Both sides call the functions here, so the
filename shape and the staged path are spelled exactly once and cannot drift.

The staging root is the child's bar cache root, ``<scratch>/bar_cache`` -- never
``<scratch>/artifacts``, which is re-uploaded as job results.
"""

from __future__ import annotations

import contextvars
import io
import logging
import uuid
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from rivus.core.infra.process.env_hook import read_process_env
from rivus.core.market_data.bars.timestamp_convention import (
    ensure_data_convention,
    parquet_bytes_like,
)
from rivus.core.market_data.closure.absent_optional_references import (
    record_absent_optional_references,
)
from rivus.core.market_data.closure.constant import (
    BAR_CONVENTION_STALE_REASON,
    CLOSURE_DECLARATION_DIR,
    CLOSURE_DECLARATION_SUFFIX,
    CLOSURE_OBJECT_AMBIGUOUS_REASON,
    CLOSURE_OBJECT_ROOT_ENV,
    CLOSURE_OBJECT_SKIP_DETAIL_MAX_CHARS,
    CLOSURE_OBJECT_SKIP_REASON,
    CLOSURE_STAGE_MAX_WORKERS,
    DATE_TOKEN_LENGTH,
    NBA_BARS_SUFFIX,
    NBA_GAMESTATE_SUFFIX,
    NBA_OBJECT_SOURCE_PREFIX,
    SPORTS_BARS_INGESTION_SOURCE,
    SPORTS_BARS_SUFFIX,
    SPORTS_GAMESTATE_SUFFIX,
    STAGED_OBJECT_MODE,
)
from rivus.core.market_data.closure.nba_bar_coverage import (
    NbaBarCoverageError,
    bar_coverage_failure_text,
    reason_counts,
)
from rivus.core.market_data.closure.types import ClosureObjectKind, ClosureObjectRequirement
from rivus.core.market_data.closure.universe_skip import display_id
from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.market_data.paths import instrument_file_name
from rivus.core.prediction_markets.game_market.game_slug_league import (
    game_slug,
    is_line_market_slug,
    league_of_slug,
)
from rivus.core.prediction_markets.game_market.nba_bar_file_convention import (
    ensure_nba_data_marker,
    nba_backend_marker_is_current,
)
from rivus.core.prediction_markets.game_market.nba_bar_file_span import nba_frequency_tokens
from rivus.core.prediction_markets.game_market.types import CoverageStep
from rivus.core.prediction_markets.game_market.unit_coverage import UnitCoverage, describe_dropped

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig
    from rivus.core.infra.storage.base import StorageBackend


class MissingClosureObjectError(FileNotFoundError):
    """The parent could not stage a declared object: absent, or ambiguous in the store.

    Raised in the parent before the child starts, when no usable game remains. The message is
    the counted sentence ``bar coverage failed: total=… usable=0 skipped <reason>=<n> …``
    (it survives ``user_safe_error``). ``detail`` is the operator text: it names each object
    key, what was found and, for a kind with an ingestion source, the source to run. It is
    logged, never stored as the job error.
    """

    def __init__(self, requirement_key: str, message: str, *, detail: str | None = None) -> None:
        self.requirement_key = requirement_key
        self.detail = message if detail is None else detail
        super().__init__(message)


class UndeclaredClosureReadError(RuntimeError):
    """A child-side read of an object absent from the job's declared closure.

    The parent only stages what the closure declares, so an undeclared read can never
    succeed; failing here names the key instead of surfacing as an empty-store
    ``FileNotFoundError`` or a venue error far from the cause.
    """

    def __init__(self, key: str) -> None:
        super().__init__(
            f"closure object {key!r} was read but is not declared by the job's DataClosure; "
            "declare it (DataClosure.object_requirements) so the parent stages it"
        )
        self.key = key


logger = logging.getLogger(__name__)


def nba_object_requirements(
    instrument_id: str, frequency: str
) -> tuple[ClosureObjectRequirement, ...]:
    """The objects an NBA game bar requirement implies (bars + gamestate sidecar)."""
    return (
        ClosureObjectRequirement(ClosureObjectKind.NBA_GAME_BARS, instrument_id, frequency),
        ClosureObjectRequirement(ClosureObjectKind.NBA_GAME_GAMESTATE, instrument_id, frequency),
    )


def sports_object_requirements(
    instrument_id: str, frequency: str
) -> tuple[ClosureObjectRequirement, ...]:
    """The objects a sports game requirement implies: bars, plus scoreboard play rows for
    ESPN-joined leagues.

    The league must have a row in the league table (``UnknownLeagueError`` otherwise): the bars
    are produced at that row's frequency, which a missing object's error names. Venue-only leagues
    have no scoreboard feed, so they declare bars only.
    """
    league = league_of_slug(game_slug(instrument_id))
    bars = ClosureObjectRequirement(ClosureObjectKind.SPORTS_GAME_BARS, instrument_id, frequency)
    if not league.has_gamestate or is_line_market_slug(game_slug(instrument_id)):
        return (bars,)
    return (
        bars,
        ClosureObjectRequirement(ClosureObjectKind.SPORTS_GAME_GAMESTATE, instrument_id, frequency),
    )


def _filename_prefix(req: ClosureObjectRequirement) -> str:
    return f"{instrument_file_name(req.instrument_id)}_{req.frequency}_"


def _suffix(req: ClosureObjectRequirement) -> str:
    if req.kind == ClosureObjectKind.NBA_GAME_GAMESTATE:
        return NBA_GAMESTATE_SUFFIX
    if req.kind == ClosureObjectKind.NBA_GAME_BARS:
        return NBA_BARS_SUFFIX
    if req.kind == ClosureObjectKind.SPORTS_GAME_BARS:
        return SPORTS_BARS_SUFFIX
    if req.kind == ClosureObjectKind.SPORTS_GAME_GAMESTATE:
        return SPORTS_GAMESTATE_SUFFIX
    raise ValueError(f"no filename suffix for closure object kind {req.kind!r}")


def source_prefix(req: ClosureObjectRequirement) -> str:
    """Durable-store key prefix the object lives under."""
    return f"{NBA_OBJECT_SOURCE_PREFIX}{_filename_prefix(req)}"


def is_object_filename(req: ClosureObjectRequirement, filename: str) -> bool:
    """True when ``filename`` is the object ``req`` names: ``<prefix><8>_<8><suffix>``."""
    prefix = _filename_prefix(req)
    suffix = _suffix(req)
    if not filename.startswith(prefix) or not filename.endswith(suffix):
        return False
    dates = filename[len(prefix) : len(filename) - len(suffix)].split("_")
    return len(dates) == 2 and all(len(d) == DATE_TOKEN_LENGTH and d.isdigit() for d in dates)


_OBJECT_SUFFIXES_BY_LENGTH: tuple[str, ...] = tuple(
    sorted(
        {NBA_GAMESTATE_SUFFIX, NBA_BARS_SUFFIX, SPORTS_BARS_SUFFIX, SPORTS_GAMESTATE_SUFFIX},
        key=len,
        reverse=True,
    )
)
_DATE_SPAN_LENGTH = DATE_TOKEN_LENGTH * 2 + 1
_NBA_BULK_PREFIX = f"{NBA_OBJECT_SOURCE_PREFIX}polymarket_nba_"
_SPORTS_BULK_PREFIX = f"{NBA_OBJECT_SOURCE_PREFIX}polymarket_sports_"


def _bulk_list_prefix(req: ClosureObjectRequirement) -> str:
    """Narrowest league/NBA root prefix shared by sibling requirements in the same family."""
    prefix = source_prefix(req)
    if req.kind in _NBA_MARKER_KINDS:
        return _NBA_BULK_PREFIX if prefix.startswith(_NBA_BULK_PREFIX) else prefix
    if prefix.startswith(_SPORTS_BULK_PREFIX):
        league_code, sep, _rest = prefix[len(_SPORTS_BULK_PREFIX) :].partition("-")
        if sep and league_code:
            return f"{_SPORTS_BULK_PREFIX}{league_code}-"
    return prefix


def _index_object_keys(keys: Iterable[str]) -> dict[tuple[str, str], list[str]]:
    """Index stored object keys by ``(_filename_prefix(req), _suffix(req))`` in O(len(keys))."""
    indexed: dict[tuple[str, str], list[str]] = {}
    for key in keys:
        filename = key.rsplit("/", 1)[-1]
        for suffix in _OBJECT_SUFFIXES_BY_LENGTH:
            if not filename.endswith(suffix):
                continue
            stem = filename[: -len(suffix)]
            if len(stem) <= _DATE_SPAN_LENGTH:
                break
            span = stem[-_DATE_SPAN_LENGTH:]
            if (
                span[DATE_TOKEN_LENGTH] == "_"
                and span[:DATE_TOKEN_LENGTH].isdigit()
                and span[DATE_TOKEN_LENGTH + 1 :].isdigit()
            ):
                indexed.setdefault((stem[:-_DATE_SPAN_LENGTH], suffix), []).append(key)
            break
    return indexed


def stored_object_keys(backend: "StorageBackend", req: ClosureObjectRequirement) -> list[str]:
    """The stored keys of ``req``. An NBA game file may spell its frequency in seconds."""
    tokens = (
        nba_frequency_tokens(req.frequency) if req.kind in _NBA_MARKER_KINDS else (req.frequency,)
    )
    for token in tokens:
        spelled = replace(req, frequency=token)
        matches = [
            key
            for key in backend.list_keys(source_prefix(spelled))
            if is_object_filename(spelled, key.rsplit("/", 1)[-1])
        ]
        if matches:
            return matches
    return []


def stored_object_keys_from_listing(
    keys: Iterable[str],
    requirements: Iterable[ClosureObjectRequirement],
) -> dict[ClosureObjectRequirement, list[str]]:
    """Resolve stored keys for ``requirements`` from an already-fetched ``keys`` listing."""
    unique = list(dict.fromkeys(requirements))
    if not unique:
        return {}
    indexed = _index_object_keys(keys)
    result: dict[ClosureObjectRequirement, list[str]] = {}
    for req in unique:
        tokens = (
            nba_frequency_tokens(req.frequency)
            if req.kind in _NBA_MARKER_KINDS
            else (req.frequency,)
        )
        matched: list[str] = []
        for token in tokens:
            spelled = replace(req, frequency=token)
            found = indexed.get((_filename_prefix(spelled), _suffix(spelled)))
            if found:
                matched = list(found)
                break
        result[req] = matched
    return result


def stored_object_keys_by_requirement(
    backend: "StorageBackend",
    requirements: Iterable[ClosureObjectRequirement],
) -> dict[ClosureObjectRequirement, list[str]]:
    """Stored keys for each requirement, batching ``list_keys`` by league/NBA root prefix."""
    unique = list(dict.fromkeys(requirements))
    if not unique:
        return {}
    buckets: dict[str, list[ClosureObjectRequirement]] = {}
    for req in unique:
        buckets.setdefault(_bulk_list_prefix(req), []).append(req)
    result: dict[ClosureObjectRequirement, list[str]] = {}
    for bulk_prefix, group in buckets.items():
        distinct_prefixes = {source_prefix(req) for req in group}
        if len(distinct_prefixes) == 1:
            if group[0].kind in _NBA_MARKER_KINDS:
                for req in group:
                    result[req] = stored_object_keys(backend, req)
            else:
                indexed = _index_object_keys(backend.list_keys(next(iter(distinct_prefixes))))
                for req in group:
                    key = (_filename_prefix(req), _suffix(req))
                    result[req] = list(indexed[key]) if key in indexed else []
            continue
        result.update(stored_object_keys_from_listing(backend.list_keys(bulk_prefix), group))
    return result


def _missing_object_hint(req: ClosureObjectRequirement) -> str:
    """What to do about an absent object: the ingestion source to run, or that none exists."""
    if req.kind == ClosureObjectKind.SPORTS_GAME_BARS:
        league = league_of_slug(game_slug(req.instrument_id))
        return (
            f"no {req.frequency} bars are stored for this game; the league table produces "
            f"{league.code} bars at {league.bar_frequency.value}. Run ingestion source "
            f"{SPORTS_BARS_INGESTION_SOURCE!r} for the slug (dry run first, then --execute)"
        )
    if req.kind in (ClosureObjectKind.NBA_GAME_BARS, ClosureObjectKind.NBA_GAME_GAMESTATE):
        return "it is produced on demand by the ensure step once the game is final"
    if req.kind == ClosureObjectKind.SPORTS_GAME_GAMESTATE:
        return "it is produced on demand once the game is final"
    raise ValueError(f"no ingestion hint for closure object kind {req.kind!r}")


def staged_path(root: Path, filename: str) -> Path:
    """Where a staged object's file sits under the staging root."""
    return root / filename


def _declaration_path(root: Path, req: ClosureObjectRequirement) -> Path:
    stem = f"{req.kind.value}__{instrument_file_name(req.instrument_id)}__{req.frequency}"
    return root / CLOSURE_DECLARATION_DIR / f"{stem}{CLOSURE_DECLARATION_SUFFIX}"


def _make_declaration_dir(root: Path) -> None:
    """Create ``root``'s declaration directory (``make_parent_dir`` makes a path's parent)."""
    require_local_file_io().make_parent_dir(
        root / CLOSURE_DECLARATION_DIR / CLOSURE_DECLARATION_SUFFIX
    )


def closure_object_root() -> Path:
    """The child's staging root (its bar cache). Required: no fallback to the storage backend."""
    raw = (read_process_env(CLOSURE_OBJECT_ROOT_ENV) or "").strip()
    if not raw:
        raise RuntimeError(
            f"{CLOSURE_OBJECT_ROOT_ENV} is not set: declared closure objects are read from "
            "the staging root the parent materializer populated"
        )
    return Path(raw).expanduser()


def _object_failure(req: ClosureObjectRequirement, matches: list[str]) -> str:
    """The contractual sentence for a requirement the store cannot satisfy (key, found, hint)."""
    return (
        f"closure object {req.key!r}: expected exactly one stored object under "
        f"{source_prefix(req)!r}, found {sorted(matches)}; {_missing_object_hint(req)}"
    )


def _exclusion_reason(
    game: str, ambiguous: frozenset[str], typed_reasons: Mapping[str, str]
) -> str:
    """The fixed row reason: a typed override, else ambiguous source, else absent object."""
    named = typed_reasons.get(game)
    if named is not None:
        return named
    if game in ambiguous:
        return CLOSURE_OBJECT_AMBIGUOUS_REASON
    return CLOSURE_OBJECT_SKIP_REASON


def _record_skipped_games(
    skipped: dict[str, str],
    ambiguous: frozenset[str],
    n_games: int,
    config: "RivusConfig",
    typed_reasons: Mapping[str, str] | None = None,
) -> None:
    """Log each skipped game and a summary, and drop the games from ``config`` (SO-13).

    ``ambiguous`` are the skipped games with two matching objects: their row reason is
    ``AMBIGUOUS_SOURCE`` and they are counted in one ERROR log. ``typed_reasons`` overrides
    that name per game (a stale bar convention is ``bar_convention_stale``, not absent).
    """

    reasons = typed_reasons or {}
    for game, reason in skipped.items():
        logger.warning(
            "closure_object_unit_skipped",
            extra={"instrument_id": display_id(game), "reason": reason},
        )
    if ambiguous:
        logger.error(
            "closure_object_ambiguous_source",
            extra={"ambiguous_count": len(ambiguous), "requested_unit_count": n_games},
        )
    logger.warning(
        "closure_object_units_skipped",
        extra={"skipped_unit_count": len(skipped), "requested_unit_count": n_games},
    )
    config.instruments = [i for i in config.instruments if i not in skipped]
    config.excluded_nba_games = [
        *config.excluded_nba_games,
        *(
            {
                "instrument_id": game,
                "reason": _exclusion_reason(game, ambiguous, reasons),
                "detail": reason,
            }
            for game, reason in skipped.items()
        ),
    ]


_NBA_MARKER_KINDS = frozenset(
    {ClosureObjectKind.NBA_GAME_BARS, ClosureObjectKind.NBA_GAME_GAMESTATE}
)


def _stale_nba_games(
    backend: "StorageBackend",
    found: Mapping[ClosureObjectRequirement, str],
    already_skipped: Mapping[str, str],
) -> list[str]:
    """Games whose stored bar or gamestate file is present but on a stale convention.

    Games already skipped (an object is absent or the ensure step failed) are not re-judged:
    there is no complete file set to rebuild or to refuse by marker.
    """
    stale: list[str] = []
    for req, key in found.items():
        if req.instrument_id in already_skipped or req.kind not in _NBA_MARKER_KINDS:
            continue
        if not nba_backend_marker_is_current(backend, key) and req.instrument_id not in stale:
            stale.append(req.instrument_id)
    return stale


def _handle_reference_skips(
    games: Iterable[str],
    skipped: Mapping[str, str],
    config: "RivusConfig",
    first_missing_key_by_game: Mapping[str, str],
) -> frozenset[str]:
    """Fail on absent required references; record absent optional references; return
    declared reference-only game ids so traded-universe coverage excludes them.
    """
    if "reference_instruments" not in vars(config):
        return frozenset()
    traded_ids = frozenset(config.instruments)
    all_ref_ids = frozenset(config.reference_instrument_ids())
    optional_ref_ids = frozenset(config.optional_reference_instrument_ids())
    required_ref_ids = all_ref_ids - optional_ref_ids
    reference_only_games = frozenset(g for g in games if g in all_ref_ids and g not in traded_ids)
    absent_required_refs = {g: reason for g, reason in skipped.items() if g in required_ref_ids}
    if absent_required_refs:
        first_ref = next(iter(absent_required_refs))
        missing_key = first_missing_key_by_game.get(first_ref) or first_ref
        detail = (
            "required reference closure object absent: "
            f"{describe_dropped(absent_required_refs, CLOSURE_OBJECT_SKIP_DETAIL_MAX_CHARS)}"
        )
        logger.error(
            "closure_object_required_reference_missing",
            extra={
                "missing_reference_count": len(absent_required_refs),
                "first_missing_key": missing_key,
                "detail": detail,
            },
        )
        raise MissingClosureObjectError(missing_key, detail, detail=detail)
    absent_optional_refs = {g: reason for g, reason in skipped.items() if g in optional_ref_ids}
    if absent_optional_refs:
        record_absent_optional_references(config, absent_optional_refs)
    return reference_only_games


def stage_closure_objects(
    requirements: Iterable[ClosureObjectRequirement],
    backend: "StorageBackend",
    root: Path,
    *,
    config: "RivusConfig",
    ensure_failures: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Parent side: copy each declared object out of the durable store, read-only, and mark it
    declared.

    Standing order 13: a game (``instrument_id``) with an ABSENT declared object is skipped, not
    the job: it is staged by nothing, named with its reason in the returned ``{instrument_id:
    reason}`` map (empty when nothing was skipped), logged, and removed
    from ``config.instruments`` and recorded on ``config.excluded_nba_games`` (the rows the result
    stamp reports as excluded games). A game with TWO objects for one requirement is skipped the
    same way but under the reason ``AMBIGUOUS_SOURCE`` (not ``NO_STORED_OBJECT``) and an ERROR log:
    the source is untrustworthy, so the game is never staged. The job fails only when nothing usable
    remains (no game with all its objects and no other instrument in ``config``); a low usable
    share of absent objects is a reported warning.

    An NBA bar or gamestate file whose convention marker is stale is an ordinary counted skip.
    The game is skipped with reason ``bar_convention_stale`` and the sweep continues (no
    in-place rebuild: nothing in production could rewrite the files). The stage fails only when
    nothing usable
    remains. Then, whatever the skip reasons, the skip rows are recorded first and the error is
    ``bar coverage failed: total=… usable=0 skipped <reason>=<n> …`` (counts only, kept by
    ``user_safe_error``): ``NbaBarCoverageError`` when a stale convention is among the skips,
    else ``MissingClosureObjectError``. The per-object detail is logged. A sports file with no
    stamp marker stays loud.
    ``ensure_failures`` ({game: why the ensure step could not supply it}) prefixes the reason of
    a skipped game. Nothing is copied until the whole set has been judged.
    """
    _make_declaration_dir(root)
    unique = list(dict.fromkeys(requirements))
    games = list(dict.fromkeys(req.instrument_id for req in unique))
    stored_by_req = stored_object_keys_by_requirement(backend, unique)
    found: dict[ClosureObjectRequirement, str] = {}
    missing: dict[str, list[str]] = {}
    ambiguous: set[str] = set()
    first_missing_key_by_game: dict[str, str] = {}
    for req in unique:
        matches = stored_by_req[req]
        if len(matches) == 1:
            found[req] = matches[0]
            continue
        first_missing_key_by_game.setdefault(req.instrument_id, req.key)
        missing.setdefault(req.instrument_id, []).append(_object_failure(req, matches))
        if len(matches) > 1:
            ambiguous.add(req.instrument_id)
    skipped: dict[str, str] = {}
    for game, reasons in missing.items():
        ensure_cause = (
            []
            if ensure_failures is None or game not in ensure_failures
            else [ensure_failures[game]]
        )
        skipped[game] = "; ".join([*ensure_cause, *reasons])[:CLOSURE_OBJECT_SKIP_DETAIL_MAX_CHARS]
    # A game whose ensure FAILED is unverified even when its objects now exist by name (staging
    # judges presence by key and date alone); it is skipped, never staged. No usable game is lost by
    # this: an ensure request exists only for a game with an absent object, and its result failed
    # because the source could not supply it.
    for game, reason in (ensure_failures or {}).items():
        if game in games and game not in skipped:
            skipped[game] = reason[:CLOSURE_OBJECT_SKIP_DETAIL_MAX_CHARS]
    # Batch-mint read-only SAS URLs once for every present key before any NBA marker checks or
    # object downloads run (cuts 500..7000 per-object /blobs/url calls down to ceil(N / 200)).
    keys_to_read = [
        source_key for req, source_key in found.items() if req.instrument_id not in skipped
    ]
    if len(keys_to_read) > 1:
        backend.prefetch_read_keys(keys_to_read)
    # Judge every present NBA file before copying any of them. One stale marker used to abort
    # the parent on the first game (backtest 8c2bf003); the rest of the universe was never counted.
    stale_games = _stale_nba_games(backend, found, skipped)
    typed_reasons = {game: BAR_CONVENTION_STALE_REASON for game in stale_games}
    for game in stale_games:
        skipped[game] = BAR_CONVENTION_STALE_REASON
    reference_only_games = _handle_reference_skips(
        games, skipped, config, first_missing_key_by_game
    )
    traded_games = [g for g in games if g not in reference_only_games]
    traded_skipped = {g: reason for g, reason in skipped.items() if g not in reference_only_games}
    if traded_skipped:
        ambiguous_games = frozenset(ambiguous) - reference_only_games
        traded_stale_games = [g for g in stale_games if g not in reference_only_games]
        first_traded_missing_key = next(
            (
                first_missing_key_by_game[g]
                for g in traded_skipped
                if g in first_missing_key_by_game
            ),
            "",
        )
        coverage = UnitCoverage(
            step=CoverageStep.STAGE,
            requested_games=len(traded_games),
            dropped=traded_skipped,
            other_usable=len([i for i in config.instruments if i not in traded_games]),
        )
        # A stale convention is an ordinary skip. It does not impose a coverage fraction:
        # absent, ensure and ambiguous skips already fail only when nothing usable remains.
        # When nothing usable remains, whatever the skip reasons, the skip rows are recorded
        # first and the error is the counted sentence (it survives user_safe_error); the
        # per-object detail goes to the log, never to the stored job error.
        if not coverage.has_usable:
            coverage.report(logger)
            _record_skipped_games(
                traded_skipped, ambiguous_games, len(traded_games), config, typed_reasons
            )
            by_reason = reason_counts(
                _exclusion_reason(game, ambiguous_games, typed_reasons) for game in traded_skipped
            )
            text = bar_coverage_failure_text(
                coverage.requested_games,
                coverage.usable_games,
                by_reason,
            )
            detail = (
                f"no usable game remains (0 of {len(traded_games)}): "
                f"{describe_dropped(traded_skipped, CLOSURE_OBJECT_SKIP_DETAIL_MAX_CHARS)}"
            )
            logger.error(
                "closure_object_no_usable_game",
                extra={
                    "requested_unit_count": len(traded_games),
                    "first_missing_key": first_traded_missing_key,
                    "detail": detail,
                },
            )
            if traded_stale_games:
                raise NbaBarCoverageError(text)
            raise MissingClosureObjectError(first_traded_missing_key, text, detail=detail)
        coverage.report(logger)
        _record_skipped_games(
            traded_skipped, ambiguous_games, len(traded_games), config, typed_reasons
        )
    to_stage = [
        (req, source_key, _staged_delay_seconds(req, config))
        for req, source_key in found.items()
        if req.instrument_id not in skipped
    ]
    _stage_found_objects(to_stage, backend, root)
    return skipped


def _stage_found_objects(
    to_stage: list[tuple[ClosureObjectRequirement, str, int]],
    backend: "StorageBackend",
    root: Path,
) -> None:
    """Download and stage ``to_stage`` with bounded parallelism; log in input order."""
    if not to_stage:
        return
    if len(to_stage) == 1:
        req, source_key, delay_seconds = to_stage[0]
        staged_files = [_stage_one_object(req, source_key, backend, root, delay_seconds)]
    else:
        max_workers = min(CLOSURE_STAGE_MAX_WORKERS, len(to_stage))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(
                    contextvars.copy_context().run,
                    partial(_stage_one_object, req, source_key, backend, root, delay_seconds),
                )
                for req, source_key, delay_seconds in to_stage
            ]
            staged_files = [future.result() for future in futures]
    for (req, source_key, _delay), filename in zip(to_stage, staged_files, strict=True):
        logger.info(
            "closure_object_staged",
            extra={"closure_object": req.key, "source_key": source_key, "staged_file": filename},
        )


def _staged_delay_seconds(req: ClosureObjectRequirement, config: "RivusConfig") -> int:
    """Seconds the parent moves ``req``'s rows forward at staging; 0 for a kind no feed delays.

    The delay comes from the run config, which is required: a staging without a run has no
    delay to apply and must not silently stage raw stamps.
    """
    feed = req.kind.delayed_by_feed
    if feed is None:
        return 0
    return config.feed_delay(feed)


def _delay_shifted_parquet(raw: bytes, delay_seconds: int) -> bytes:
    """``raw`` parquet with every ``timestamp`` moved forward by ``delay_seconds``.

    The raw stamps are not kept: a column holding them would hand the look-ahead back to the
    child.
    """
    frame = pd.read_parquet(io.BytesIO(raw))
    stamps = pd.to_datetime(frame["timestamp"], utc=True) + pd.Timedelta(seconds=delay_seconds)
    return parquet_bytes_like(frame.assign(timestamp=stamps), raw)


def unstage_game_objects(
    requirements: Iterable[ClosureObjectRequirement], games: "set[str]", root: Path
) -> None:
    """Parent side: withdraw the staged objects of dropped ``games`` so the child cannot read them.

    The declaration marker goes first: a child read of a withdrawn object is then an
    ``UndeclaredClosureReadError``, never a stale file.
    """
    file_port = require_local_file_io()
    for req in requirements:
        if req.instrument_id not in games:
            continue
        marker = _declaration_path(root, req)
        if marker.is_file():
            file_port.remove_file(staged_path(root, file_port.read_bytes(marker).decode()))
        file_port.remove_file(marker)


def _atomic_stage_write(dest: Path, data: bytes, *, mode: int | None = None) -> None:
    """Write ``data`` to a unique sibling temp file and atomically replace ``dest``."""
    file_port = require_local_file_io()
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.tmp")
    try:
        file_port.write_bytes(tmp, data)
        if mode is not None:
            tmp.chmod(mode)
        file_port.rename_if_present(tmp, dest)
    except OSError:
        file_port.remove_file(tmp)
        raise


def _stage_one_object(
    req: ClosureObjectRequirement,
    source_key: str,
    backend: "StorageBackend",
    root: Path,
    delay_seconds: int,
) -> str:
    # Refuse an unmarked/stale source file here, in the parent, so the
    # child never starts on it. The child reads its staged copy through the same marker
    # check; the marker is stamped inside the bytes, so the copy carries it.
    # The scoreboard play-row object is stamped at the play's wallclock, not at a bar
    # edge, so the NBA bar-stamp marker does not apply to it.
    # Sports bars carry the plain bar-stamp convention marker (no NBA content version).
    carries_nba_marker = req.kind in (
        ClosureObjectKind.NBA_GAME_BARS,
        ClosureObjectKind.NBA_GAME_GAMESTATE,
    )
    carries_stamp_marker = req.kind is ClosureObjectKind.SPORTS_GAME_BARS
    raw = backend.read_bytes(source_key)
    if carries_nba_marker:
        ensure_nba_data_marker(raw, source_key)
    if carries_stamp_marker:
        ensure_data_convention(raw, ".parquet", source_key)
    filename = source_key.rsplit("/", 1)[-1]
    if carries_nba_marker:
        # the child lists files by the requirement's own token
        for token in nba_frequency_tokens(req.frequency):
            filename = filename.replace(f"_{token}_", f"_{req.frequency}_")
    dest = staged_path(root, filename)
    staged_bytes = _delay_shifted_parquet(raw, delay_seconds) if delay_seconds else raw
    _atomic_stage_write(dest, staged_bytes, mode=STAGED_OBJECT_MODE)
    marker = _declaration_path(root, req)
    _atomic_stage_write(marker, filename.encode())
    return filename


def declared_object_path(root: Path, req: ClosureObjectRequirement) -> Path:
    """Child side: the staged file for ``req``, or :class:`UndeclaredClosureReadError`."""
    marker = _declaration_path(root, req)
    if not marker.is_file():
        raise UndeclaredClosureReadError(req.key)
    file_port = require_local_file_io()
    return staged_path(root, file_port.read_bytes(marker).decode())

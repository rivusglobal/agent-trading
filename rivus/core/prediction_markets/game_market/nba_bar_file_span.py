"""Single owner of which UTC days a per-game NBA bar set occupies and of window
admission.

A game belongs to a backtest window only if its WHOLE span (the file's first/last bar
dates) lies inside ``[start, end)``. The universe filter and ``assert_prewarmed`` both
use :func:`nba_span_inside_window`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, Tuple

from rivus.core.market_data.bars.period import frequency_to_seconds

_NBA_STEM = "polymarket_nba_"
_SPORTS_STEM = "polymarket_sports_"
_BAR_SUFFIX = ".parquet"
_SPORTS_GAMESTATE_SUFFIX = "_sg_gamestate.parquet"
_ONE_DAY = timedelta(days=1)

NbaBarSpan = Tuple[datetime, datetime]  # (first UTC day, last UTC day), both inclusive


# Legacy zero-bar sentinel files carry this token; it is not a real date.
_LEGACY_SENTINEL_DAY = "00000000"


def _parse_day(token: str) -> datetime:
    return datetime(int(token[:4]), int(token[4:6]), int(token[6:8]), tzinfo=timezone.utc)


def _is_valid_day_token(token: str) -> bool:
    return len(token) == 8 and token.isascii() and token.isdigit() and token != _LEGACY_SENTINEL_DAY


def _is_valid_freq_token(token: str, units: str) -> bool:
    return len(token) >= 2 and token[-1] in units and token[:-1].isascii() and token[:-1].isdigit()


def _parse_stem_filename(
    filename: str,
    stem: str,
    freq_units: str,
    suffix: str,
) -> tuple[str, str, str, str] | None:
    if not filename.startswith(stem) or not filename.endswith(suffix):
        return None
    if suffix == _BAR_SUFFIX and filename.endswith(_SPORTS_GAMESTATE_SUFFIX):
        return None
    body = filename[len(stem) : -len(suffix)]
    parts = body.rsplit("_", 3)
    if len(parts) != 4:
        return None
    game, freq, start_tok, end_tok = parts
    if (
        not game
        or not _is_valid_freq_token(freq, freq_units)
        or not _is_valid_day_token(start_tok)
        or not _is_valid_day_token(end_tok)
    ):
        return None
    return game, freq, start_tok, end_tok


def _spans(
    keys: Iterable[str],
    stem: str,
    freq_units: str,
    frequencies: Iterable[str],
    *,
    suffix: str = _BAR_SUFFIX,
) -> Dict[str, NbaBarSpan]:
    spans: Dict[str, NbaBarSpan] = {}
    freq_set = frozenset(frequencies)
    day_cache: Dict[str, datetime] = {}
    for key in keys:
        filename = key.rsplit("/", 1)[-1]
        parsed = _parse_stem_filename(filename, stem, freq_units, suffix)
        if parsed is None:
            continue
        game, freq, start_tok, end_tok = parsed
        if freq not in freq_set:
            continue
        first = day_cache.get(start_tok)
        if first is None:
            first = _parse_day(start_tok)
            day_cache[start_tok] = first
        last = day_cache.get(end_tok)
        if last is None:
            last = _parse_day(end_tok)
            day_cache[end_tok] = last
        old = spans.get(game)
        spans[game] = (first, last) if old is None else (min(old[0], first), max(old[1], last))
    return spans


def nba_frequency_tokens(frequency: str) -> Tuple[str, str]:
    """The spellings of one NBA bar frequency: as asked, and in seconds ("1m", "60s")."""
    return frequency, f"{frequency_to_seconds(frequency)}s"


def nba_stored_frequencies(keys: Iterable[str], game_ids: Iterable[str]) -> Tuple[str, ...]:
    """The frequencies the bar files of ``game_ids`` are stored at."""
    wanted = set(game_ids)
    found: set[str] = set()
    for key in keys:
        parsed = _parse_stem_filename(key.rsplit("/", 1)[-1], _NBA_STEM, "smhd", _BAR_SUFFIX)
        if parsed is not None and parsed[0] in wanted:
            found.add(parsed[1])
    return tuple(sorted(found))


def nba_game_spans(keys: Iterable[str], frequency: str) -> Dict[str, NbaBarSpan]:
    """``{game_id: (first_day, last_day)}`` over the bar-file keys of one frequency."""
    return _spans(keys, _NBA_STEM, "smhd", nba_frequency_tokens(frequency))


def sports_game_spans(keys: Iterable[str], frequency: str) -> Dict[str, NbaBarSpan]:
    """:func:`nba_game_spans` for ``polymarket_sports_<slug>_<freq>_...`` game-market bar files."""
    return _spans(keys, _SPORTS_STEM, "sm", (frequency,))


def sports_game_spans_by_frequency(keys: Iterable[str]) -> Dict[str, Dict[str, NbaBarSpan]]:
    """``{frequency: {slug: (first_day, last_day)}}`` over stored sports game-market bar files."""
    by_freq: Dict[str, Dict[str, NbaBarSpan]] = {}
    day_cache: Dict[str, datetime] = {}
    for key in keys:
        parsed = _parse_stem_filename(key.rsplit("/", 1)[-1], _SPORTS_STEM, "sm", _BAR_SUFFIX)
        if parsed is None:
            continue
        game, freq, start_tok, end_tok = parsed
        first = day_cache.get(start_tok)
        if first is None:
            first = _parse_day(start_tok)
            day_cache[start_tok] = first
        last = day_cache.get(end_tok)
        if last is None:
            last = _parse_day(end_tok)
            day_cache[end_tok] = last
        per_game = by_freq.setdefault(freq, {})
        old = per_game.get(game)
        per_game[game] = (first, last) if old is None else (min(old[0], first), max(old[1], last))
    return by_freq


def sports_game_spans_all_frequencies(keys: Iterable[str]) -> Dict[str, Dict[str, NbaBarSpan]]:
    """``{slug: {frequency: (first_day, last_day)}}`` over stored sports game-market bar files."""
    by_slug: Dict[str, Dict[str, NbaBarSpan]] = {}
    day_cache: Dict[str, datetime] = {}
    for key in keys:
        parsed = _parse_stem_filename(key.rsplit("/", 1)[-1], _SPORTS_STEM, "sm", _BAR_SUFFIX)
        if parsed is None:
            continue
        game, freq, start_tok, end_tok = parsed
        first = day_cache.get(start_tok)
        if first is None:
            first = _parse_day(start_tok)
            day_cache[start_tok] = first
        last = day_cache.get(end_tok)
        if last is None:
            last = _parse_day(end_tok)
            day_cache[end_tok] = last
        per_freq = by_slug.setdefault(game, {})
        old = per_freq.get(freq)
        per_freq[freq] = (first, last) if old is None else (min(old[0], first), max(old[1], last))
    return by_slug


def sports_game_gamestate_spans(keys: Iterable[str], frequency: str) -> Dict[str, NbaBarSpan]:
    """:func:`sports_game_spans` for ``_sg_gamestate.parquet`` game-market sidecar files."""
    return _spans(keys, _SPORTS_STEM, "sm", (frequency,), suffix=_SPORTS_GAMESTATE_SUFFIX)


def nba_span_inside_window(span: NbaBarSpan, start: datetime, end: datetime) -> bool:
    """True iff every UTC day of ``span`` lies inside ``[start, end)``.

    Window bounds are midnight-aligned today (``assert_prewarmed`` floors ``start`` to the UTC
    day). A non-aligned bound only makes this STRICTER (a game on the cut day is excluded); it
    never admits a game the engine would replay in part, so no normalization is needed.
    """
    return span[0] >= start and span[1] + _ONE_DAY <= end

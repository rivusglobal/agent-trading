"""PIT-safe parser for ESPN Core API v2 opening and closing sportsbook odds (NFL & NBA).

Timestamp and look-ahead contract:
- ESPN Core Odds does not expose per-line publication timestamps.
- ``close_line`` (closing spread, over/under total, moneylines, devigged home win probability)
  is stamped STRICTLY at ``kickoff_utc`` (scheduled kickoff/tipoff UTC) and is NEVER populated
  when ``allow_close=False`` or ``observed_at < kickoff_utc``. We never copy ``current`` or
  top-level ``spread``/``overUnder`` into ``close``.
- ``open_line`` is stamped at ``observed_at`` when captured live before kickoff, or at
  ``kickoff_utc - league.pre_game_window`` (start of the Rivus game-market bar window, 3 h
  before start) for post-kickoff historical backfills (NFL lines open 5-7 days prior; NBA
  lines open 12-24 h prior).
- Missing or ``"OFF"`` odds stay ``None`` (omitted from ``FieldStore`` -> ``NaN`` on read),
  never fabricated as ``0.0``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import cast

from rivus.adapters.espn.constant import (
    ESPN_CORE_ODDS_FIELD_NAMES,
    ESPN_CORE_ODDS_LIVE_PROVIDER_IDS,
    ESPN_CORE_ODDS_MAX_ABS_AMERICAN_ML,
    ESPN_CORE_ODDS_MAX_ABS_SPREAD,
    ESPN_CORE_ODDS_MAX_ITEMS,
    ESPN_CORE_ODDS_MAX_TOTAL,
    ESPN_CORE_ODDS_MIN_ABS_AMERICAN_ML,
    ESPN_CORE_ODDS_PREFERRED_PROVIDER_IDS,
    ESPN_ODDS_CLOSE_AWAY_MONEYLINE,
    ESPN_ODDS_CLOSE_HOME_IMPLIED_PROB,
    ESPN_ODDS_CLOSE_HOME_MONEYLINE,
    ESPN_ODDS_CLOSE_HOME_SPREAD,
    ESPN_ODDS_CLOSE_TOTAL,
    ESPN_ODDS_OPEN_AWAY_MONEYLINE,
    ESPN_ODDS_OPEN_HOME_IMPLIED_PROB,
    ESPN_ODDS_OPEN_HOME_MONEYLINE,
    ESPN_ODDS_OPEN_HOME_SPREAD,
    ESPN_ODDS_OPEN_TOTAL,
)
from rivus.adapters.espn.errors import EspnCoreOddsParseError
from rivus.adapters.espn.types import (
    EspnCoreOddsItem,
    EspnCoreOddsPayload,
    EspnCoreOddsTeam,
    EspnCoreOddsTeamPeriod,
    EspnCoreOddsTotalPeriod,
    EspnCoreOddsValue,
)
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec

_SIGNED_NUMBER_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)")
_ALPHA_TOKEN_RE = re.compile(r"[a-z]+")
_UTC_ISO_RE = re.compile(
    r"([0-9]{4}-[0-9]{2}-[0-9]{2})T([0-9]{2}:[0-9]{2})(?::([0-9]{2}))?(?:\.([0-9]{1,6}))?Z"
)
_EVEN_TOKENS = frozenset({"EVEN", "EV"})
_PICKEM_TOKENS = frozenset({"PK", "PICK", "EVEN", "EV"})
_OFF_TOKENS = frozenset({"OFF", "N/A", "-"})
_SPREAD_SYMMETRY_TOLERANCE = 1e-6
_PREFERRED_RANK_BY_ID: dict[str, int] = {
    pid: idx for idx, pid in enumerate(ESPN_CORE_ODDS_PREFERRED_PROVIDER_IDS)
}
_UNLISTED_PRIORITY = 10**9


@dataclass(frozen=True)
class EspnOddsLine:
    """One sportsbook line snapshot (either ``open`` or ``close``) from the home perspective.

    - ``home_spread``: home point spread in points (negative = home favored, positive = home
      underdog, ``0.0`` = pick'em).
    - ``total``: over/under combined points (strictly positive).
    - ``home_moneyline`` / ``away_moneyline``: American moneyline odds (``|ml| >= 100``).
    - ``home_implied_prob``: vig-removed home win probability in ``(0, 1)``, set only when both
      home and away moneylines are present.
    """

    home_spread: float | None
    total: float | None
    home_moneyline: float | None
    away_moneyline: float | None
    home_implied_prob: float | None

    @property
    def populated_count(self) -> int:
        return sum(
            1
            for v in (
                self.home_spread,
                self.total,
                self.home_moneyline,
                self.away_moneyline,
                self.home_implied_prob,
            )
            if v is not None
        )

    @property
    def has_any_value(self) -> bool:
        return self.populated_count > 0


@dataclass(frozen=True)
class EspnOddsContext:
    """Identity and scheduled start time of the ESPN event being parsed."""

    league: LeagueSpec
    event_id: str
    kickoff_utc: datetime


@dataclass(frozen=True)
class EspnCoreOddsSnapshot:
    """Validated opening and closing sportsbook lines for one ESPN event."""

    league_code: str
    event_id: str
    provider_id: str
    provider_name: str
    kickoff_utc: datetime
    open_timestamp: datetime
    close_timestamp: datetime
    open_line: EspnOddsLine | None
    close_line: EspnOddsLine | None


def parse_espn_utc_timestamp(value: object, label: str) -> datetime:
    """Parse an ESPN UTC ISO string (``YYYY-MM-DDTHH:MM[[:SS][.ffffff]]Z``) into aware UTC."""
    if not isinstance(value, str):
        raise EspnCoreOddsParseError(f"ESPN {label} must be str, got {type(value).__name__}")
    match = _UTC_ISO_RE.fullmatch(value)
    if match is None:
        raise EspnCoreOddsParseError(
            f"ESPN {label} {value[:40]!r} is not a valid UTC ISO-8601 timestamp"
        )
    day_part, hm_part, sec_part, frac_part = match.groups()
    seconds = sec_part if sec_part is not None else "00"
    iso_text = f"{day_part}T{hm_part}:{seconds}"
    if frac_part is not None:
        iso_text = f"{iso_text}.{frac_part}"
    try:
        return datetime.fromisoformat(iso_text).replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise EspnCoreOddsParseError(f"ESPN {label} has invalid calendar value") from exc


def _require_utc_datetime(value: datetime, label: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() != timezone.utc.utcoffset(None):
        raise EspnCoreOddsParseError(f"{label} must be tz-aware UTC, got {value!r}")
    return value


def american_to_raw_implied_prob(american: float) -> float:
    """Convert American odds (``|ml| >= 100``) to unadjusted implied probability in ``(0, 1)``."""
    if not math.isfinite(american) or abs(american) < ESPN_CORE_ODDS_MIN_ABS_AMERICAN_ML:
        raise EspnCoreOddsParseError(
            f"American odds must satisfy |ml| >= {ESPN_CORE_ODDS_MIN_ABS_AMERICAN_ML}, "
            f"got {american!r}"
        )
    if american < 0.0:
        return (-american) / (-american + 100.0)
    return 100.0 / (american + 100.0)


def devig_home_implied_prob(home_ml: float, away_ml: float) -> float:
    """Proportional vig-removed home win probability from paired home and away American odds."""
    p_home = american_to_raw_implied_prob(home_ml)
    p_away = american_to_raw_implied_prob(away_ml)
    return p_home / (p_home + p_away)


def is_live_odds_provider(provider_id: str, provider_name: str) -> bool:
    """True when the ESPN provider entry represents in-game live odds rather than pre-game lines."""
    if provider_id in ESPN_CORE_ODDS_LIVE_PROVIDER_IDS:
        return True
    tokens = _ALPHA_TOKEN_RE.findall(provider_name.lower())
    return "live" in tokens


def _provider_identity(item: object) -> tuple[str, str, int]:
    if not isinstance(item, dict):
        raise EspnCoreOddsParseError(
            f"ESPN core odds item must be object, got {type(item).__name__}"
        )
    provider = item.get("provider")
    if not isinstance(provider, dict):
        raise EspnCoreOddsParseError("ESPN core odds item missing provider object")
    raw_id = provider.get("id")
    raw_name = provider.get("name")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise EspnCoreOddsParseError("ESPN core odds provider missing string id")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise EspnCoreOddsParseError("ESPN core odds provider missing string name")
    raw_priority = provider.get("priority")
    if raw_priority is None:
        priority = _UNLISTED_PRIORITY
    elif type(raw_priority) is int and raw_priority >= 0:
        priority = raw_priority
    else:
        raise EspnCoreOddsParseError(
            f"ESPN core odds provider priority must be non-negative int, got {raw_priority!r}"
        )
    return raw_id.strip(), raw_name.strip(), priority


def _provider_sort_key(provider_id: str, priority: int) -> tuple[int, int, int, int, str]:
    preferred = _PREFERRED_RANK_BY_ID.get(provider_id, len(ESPN_CORE_ODDS_PREFERRED_PROVIDER_IDS))
    if provider_id.isdigit():
        return (preferred, priority, 0, int(provider_id), provider_id)
    return (preferred, priority, 1, 0, provider_id)


@dataclass(frozen=True)
class _ParsedOddsCandidate:
    item: EspnCoreOddsItem
    provider_id: str
    provider_name: str
    priority: int
    open_line: EspnOddsLine | None
    close_line: EspnOddsLine | None

    @property
    def rank_key(self) -> tuple[int, int, tuple[int, int, int, int, str]]:
        open_count = self.open_line.populated_count if self.open_line is not None else 0
        close_count = self.close_line.populated_count if self.close_line is not None else 0
        return (
            -(open_count + close_count),
            -close_count,
            _provider_sort_key(self.provider_id, self.priority),
        )


def _select_best_pregame_candidate(
    items: Sequence[EspnCoreOddsItem],
    *,
    include_close: bool,
) -> _ParsedOddsCandidate | None:
    if len(items) > ESPN_CORE_ODDS_MAX_ITEMS:
        raise EspnCoreOddsParseError(
            f"ESPN core odds payload has {len(items)} items (max {ESPN_CORE_ODDS_MAX_ITEMS})"
        )
    candidates: list[_ParsedOddsCandidate] = []
    for item in items:
        pid, pname, priority = _provider_identity(item)
        if is_live_odds_provider(pid, pname):
            continue
        home_team = _optional_team_block(item, "homeTeamOdds")
        away_team = _optional_team_block(item, "awayTeamOdds")
        open_line = _parse_period_line(item, home_team, away_team, "open")
        close_line = (
            _parse_period_line(item, home_team, away_team, "close") if include_close else None
        )
        candidates.append(
            _ParsedOddsCandidate(
                item=item,
                provider_id=pid,
                provider_name=pname,
                priority=priority,
                open_line=open_line,
                close_line=close_line,
            )
        )
    if not candidates:
        return None
    candidates.sort(key=lambda candidate: candidate.rank_key)
    return candidates[0]


def select_pregame_odds_item(
    items: Sequence[EspnCoreOddsItem],
    *,
    include_close: bool = True,
) -> EspnCoreOddsItem | None:
    """Select the single most complete pre-game sportsbook item, excluding Live Odds providers."""
    best = _select_best_pregame_candidate(items, include_close=include_close)
    return None if best is None else best.item


def _extract_quote_token(node: object, label: str) -> str | int | float | None:
    """Extract the explicit line/American quote token, never ``value``/``decimal`` vig."""
    if node is None:
        return None
    if not isinstance(node, dict):
        raise EspnCoreOddsParseError(f"ESPN core odds {label} must be object")
    typed_node = cast(EspnCoreOddsValue, node)
    raw_american = typed_node.get("american")
    if raw_american is not None and raw_american != "":
        if isinstance(raw_american, bool) or not isinstance(raw_american, (str, int, float)):
            raise EspnCoreOddsParseError(f"ESPN core odds {label}.american has invalid type")
        return raw_american
    raw_alt = typed_node.get("alternateDisplayValue")
    if raw_alt is not None and raw_alt != "":
        if not isinstance(raw_alt, str):
            raise EspnCoreOddsParseError(
                f"ESPN core odds {label}.alternateDisplayValue has invalid type"
            )
        return raw_alt
    return None


def _parse_numeric_token(
    raw: str | int | float | None,
    *,
    label: str,
    zero_tokens: frozenset[str] = frozenset(),
    even_hundred_tokens: frozenset[str] = frozenset(),
) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        if isinstance(raw, bool) or not math.isfinite(float(raw)):
            raise EspnCoreOddsParseError(f"ESPN core odds {label} must be a finite number")
        return 0.0 if float(raw) == 0.0 else float(raw)
    token = raw.strip().upper()
    if not token or token in _OFF_TOKENS:
        return None
    if token in zero_tokens:
        return 0.0
    if token in even_hundred_tokens:
        return 100.0
    if _SIGNED_NUMBER_RE.fullmatch(token) is None:
        raise EspnCoreOddsParseError(f"ESPN core odds {label} token {token[:24]!r} is not numeric")
    value = float(token)
    if not math.isfinite(value):
        raise EspnCoreOddsParseError(f"ESPN core odds {label} is not finite")
    return 0.0 if value == 0.0 else value


def _parse_spread_value(node: object, label: str) -> float | None:
    token = _extract_quote_token(node, label)
    value = _parse_numeric_token(token, label=label, zero_tokens=_PICKEM_TOKENS)
    if value is None:
        return None
    if abs(value) > ESPN_CORE_ODDS_MAX_ABS_SPREAD:
        raise EspnCoreOddsParseError(
            f"ESPN core odds {label} {value} exceeds +/-{ESPN_CORE_ODDS_MAX_ABS_SPREAD}"
        )
    return value


def _parse_total_value(node: object, label: str) -> float | None:
    token = _extract_quote_token(node, label)
    value = _parse_numeric_token(token, label=label)
    if value is None:
        return None
    if value <= 0.0 or value > ESPN_CORE_ODDS_MAX_TOTAL:
        raise EspnCoreOddsParseError(
            f"ESPN core odds {label} {value} out of (0, {ESPN_CORE_ODDS_MAX_TOTAL}]"
        )
    return value


def _parse_moneyline_value(node: object, label: str) -> float | None:
    token = _extract_quote_token(node, label)
    value = _parse_numeric_token(token, label=label, even_hundred_tokens=_EVEN_TOKENS)
    if value is None:
        return None
    if (
        abs(value) < ESPN_CORE_ODDS_MIN_ABS_AMERICAN_ML
        or abs(value) > ESPN_CORE_ODDS_MAX_ABS_AMERICAN_ML
    ):
        raise EspnCoreOddsParseError(
            f"ESPN core odds {label} {value} out of American moneyline bounds "
            f"[{ESPN_CORE_ODDS_MIN_ABS_AMERICAN_ML}, {ESPN_CORE_ODDS_MAX_ABS_AMERICAN_ML}]"
        )
    return value


def _optional_team_block(item: EspnCoreOddsItem, key: str) -> EspnCoreOddsTeam | None:
    raw = item.get(key)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise EspnCoreOddsParseError(f"ESPN core odds {key} must be object")
    return cast(EspnCoreOddsTeam, raw)


def _optional_team_period(
    team: EspnCoreOddsTeam | None, period_key: str, label: str
) -> EspnCoreOddsTeamPeriod | None:
    if team is None:
        return None
    raw = team.get(period_key)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise EspnCoreOddsParseError(f"ESPN core odds {label} must be object")
    return cast(EspnCoreOddsTeamPeriod, raw)


def _optional_total_period(
    item: EspnCoreOddsItem, period_key: str
) -> EspnCoreOddsTotalPeriod | None:
    raw = item.get(period_key)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise EspnCoreOddsParseError(f"ESPN core odds {period_key} must be object")
    return cast(EspnCoreOddsTotalPeriod, raw)


def _parse_period_line(
    item: EspnCoreOddsItem,
    home_team: EspnCoreOddsTeam | None,
    away_team: EspnCoreOddsTeam | None,
    period_key: str,
) -> EspnOddsLine | None:
    home_period = _optional_team_period(home_team, period_key, f"homeTeamOdds.{period_key}")
    away_period = _optional_team_period(away_team, period_key, f"awayTeamOdds.{period_key}")
    total_period = _optional_total_period(item, period_key)
    if home_period is None and away_period is None and total_period is None:
        return None

    home_spread = (
        _parse_spread_value(
            home_period.get("pointSpread"), f"homeTeamOdds.{period_key}.pointSpread"
        )
        if home_period is not None
        else None
    )
    away_spread = (
        _parse_spread_value(
            away_period.get("pointSpread"), f"awayTeamOdds.{period_key}.pointSpread"
        )
        if away_period is not None
        else None
    )
    if home_spread is not None and away_spread is not None:
        if abs(home_spread + away_spread) > _SPREAD_SYMMETRY_TOLERANCE:
            raise EspnCoreOddsParseError(
                f"ESPN core odds {period_key} home spread ({home_spread}) and away spread "
                f"({away_spread}) are inconsistent"
            )
    elif home_spread is None and away_spread is not None:
        home_spread = 0.0 if away_spread == 0.0 else -away_spread

    total = (
        _parse_total_value(total_period.get("total"), f"{period_key}.total")
        if total_period is not None
        else None
    )
    home_ml = (
        _parse_moneyline_value(home_period.get("moneyLine"), f"homeTeamOdds.{period_key}.moneyLine")
        if home_period is not None
        else None
    )
    away_ml = (
        _parse_moneyline_value(away_period.get("moneyLine"), f"awayTeamOdds.{period_key}.moneyLine")
        if away_period is not None
        else None
    )
    implied_prob = (
        devig_home_implied_prob(home_ml, away_ml)
        if home_ml is not None and away_ml is not None
        else None
    )
    line = EspnOddsLine(
        home_spread=home_spread,
        total=total,
        home_moneyline=home_ml,
        away_moneyline=away_ml,
        home_implied_prob=implied_prob,
    )
    return line if line.has_any_value else None


def parse_espn_core_odds(
    payload: EspnCoreOddsPayload,
    *,
    context: EspnOddsContext,
    observed_at: datetime | None = None,
    allow_close: bool = True,
) -> EspnCoreOddsSnapshot | None:
    """Parse one ESPN Core Odds payload into a PIT-safe :class:`EspnCoreOddsSnapshot`.

    Returns ``None`` when the payload has no non-live pre-game sportsbook provider.
    Raises :class:`EspnCoreOddsParseError` on malformed, out-of-range, or inconsistent data.
    """
    kickoff = _require_utc_datetime(context.kickoff_utc, "kickoff_utc")
    obs_utc = _require_utc_datetime(observed_at, "observed_at") if observed_at is not None else None
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        raise EspnCoreOddsParseError("ESPN core odds payload missing list 'items'")
    if obs_utc is not None and obs_utc < kickoff:
        open_timestamp = obs_utc
        is_pregame_capture = True
    else:
        open_timestamp = kickoff - context.league.pre_game_window
        is_pregame_capture = False
    close_timestamp = kickoff
    selected = _select_best_pregame_candidate(
        raw_items, include_close=allow_close and not is_pregame_capture
    )
    if selected is None:
        return None
    return EspnCoreOddsSnapshot(
        league_code=context.league.code,
        event_id=context.event_id,
        provider_id=selected.provider_id,
        provider_name=selected.provider_name,
        kickoff_utc=kickoff,
        open_timestamp=open_timestamp,
        close_timestamp=close_timestamp,
        open_line=selected.open_line,
        close_line=selected.close_line,
    )


def snapshot_field_observations(
    snapshot: EspnCoreOddsSnapshot,
) -> dict[str, list[FieldObservation]]:
    """Map one :class:`EspnCoreOddsSnapshot` to strictly PIT-stamped ``FieldObservation`` lists.

    Missing or unavailable fields map to ``[]`` (never fabricated zeros).
    """
    series: dict[str, list[FieldObservation]] = {name: [] for name in ESPN_CORE_ODDS_FIELD_NAMES}
    if snapshot.open_line is not None:
        open_pairs = (
            (ESPN_ODDS_OPEN_HOME_SPREAD, snapshot.open_line.home_spread),
            (ESPN_ODDS_OPEN_TOTAL, snapshot.open_line.total),
            (ESPN_ODDS_OPEN_HOME_MONEYLINE, snapshot.open_line.home_moneyline),
            (ESPN_ODDS_OPEN_AWAY_MONEYLINE, snapshot.open_line.away_moneyline),
            (ESPN_ODDS_OPEN_HOME_IMPLIED_PROB, snapshot.open_line.home_implied_prob),
        )
        for field_name, value in open_pairs:
            if value is not None:
                series[field_name].append(
                    FieldObservation(timestamp=snapshot.open_timestamp, value=value)
                )
    if snapshot.close_line is not None:
        close_pairs = (
            (ESPN_ODDS_CLOSE_HOME_SPREAD, snapshot.close_line.home_spread),
            (ESPN_ODDS_CLOSE_TOTAL, snapshot.close_line.total),
            (ESPN_ODDS_CLOSE_HOME_MONEYLINE, snapshot.close_line.home_moneyline),
            (ESPN_ODDS_CLOSE_AWAY_MONEYLINE, snapshot.close_line.away_moneyline),
            (ESPN_ODDS_CLOSE_HOME_IMPLIED_PROB, snapshot.close_line.home_implied_prob),
        )
        for field_name, value in close_pairs:
            if value is not None:
                series[field_name].append(
                    FieldObservation(timestamp=snapshot.close_timestamp, value=value)
                )
    return series

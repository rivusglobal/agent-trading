"""One ESPN play as first seen by the forward collector (append-only log row)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from typing import Optional, Tuple

from rivus.adapters.espn.types import EspnPlay


@dataclass(frozen=True)
class PbpFirstSeenRow:
    """An ESPN play plus the UTC instant the collector first saw it.

    ``espn_wallclock`` is ESPN's own second-resolution stamp (ISO 8601, as ESPN gives it);
    ``first_seen_utc`` is the collector's clock at the poll that returned this content
    (ISO 8601, microseconds). ``revision`` is 0 for the first sighting of ``event_id`` and rises
    by one each time ESPN later serves different content for the same play (the earlier rows
    are never rewritten). The remaining fields are exactly what ``espn_summary_parser`` /
    ``nba_real_time_join`` read.
    """

    game_id: str
    event_id: str
    event_num: int
    revision: int
    espn_wallclock: str
    first_seen_utc: str
    period: int
    clock: str
    type_text: str
    scoring_play: bool
    shooting_play: bool
    home_score: int
    away_score: int
    list_position: int
    removed: bool
    # What an ESPN-only PBP export needs and ``join_play`` does not (the real-time join reads
    # none of these): ESPN's play text, points of the play, the team id credited ("" when ESPN
    # names none) and the athlete ids of ``participants`` in ESPN's order (shooter first, the
    # assister second on a made field goal). ``text`` is None when ESPN gives the play none:
    # ESPN's "Ejection" plays carry only ``shortDescription`` (real games 401810863, 401810897,
    # 401810982).
    text: Optional[str]
    score_value: int
    team_id: str
    participant_ids: Tuple[str, ...]

    @classmethod
    def from_espn_play(
        cls,
        game_id: str,
        play: EspnPlay,
        revision: int,
        first_seen_utc: str,
        list_position: int,
    ) -> "PbpFirstSeenRow":
        """Reduce one raw ESPN summary play (a missing wallclock is stored as "")."""
        return cls(
            game_id=game_id,
            event_id=str(play["id"]),
            event_num=int(play["sequenceNumber"]),
            revision=revision,
            espn_wallclock=play.get("wallclock", ""),
            first_seen_utc=first_seen_utc,
            period=int(play["period"]["number"]),
            clock=play["clock"]["displayValue"],
            type_text=play["type"]["text"],
            scoring_play=bool(play["scoringPlay"]),
            shooting_play=bool(play.get("shootingPlay", False)),
            home_score=int(play["homeScore"]),
            away_score=int(play["awayScore"]),
            list_position=list_position,
            removed=False,
            text=play.get("text"),
            score_value=int(play["scoreValue"]),
            team_id=str(play["team"]["id"]) if "team" in play else "",
            participant_ids=tuple(str(p["athlete"]["id"]) for p in play.get("participants", [])),
        )

    def as_removed(self, first_seen_utc: str) -> "PbpFirstSeenRow":
        """The row recording that ESPN no longer lists this play (next revision)."""
        return replace(
            self, revision=self.revision + 1, first_seen_utc=first_seen_utc, removed=True
        )

    def content(self) -> tuple:
        """Everything ESPN controls (excludes revision, first_seen_utc and list_position)."""
        return (
            self.event_num,
            self.espn_wallclock,
            self.period,
            self.clock,
            self.type_text,
            self.scoring_play,
            self.shooting_play,
            self.home_score,
            self.away_score,
            self.removed,
            self.text,
            self.score_value,
            self.team_id,
            self.participant_ids,
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, line: str) -> "PbpFirstSeenRow":
        fields = json.loads(line)
        fields["participant_ids"] = tuple(fields["participant_ids"])
        return cls(**fields)

    def join_play(self) -> EspnPlay:
        """The reduced ESPN play the real-time join reads (ESPN's key names)."""
        return {
            "period": {"number": self.period},
            "clock": {"displayValue": self.clock},
            "type": {"text": self.type_text},
            "scoringPlay": self.scoring_play,
            "shootingPlay": self.shooting_play,
            "homeScore": self.home_score,
            "awayScore": self.away_score,
            "wallclock": self.espn_wallclock,
        }

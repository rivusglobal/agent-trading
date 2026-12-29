"""Static PIT-safe NFL stadium metadata keyed by ESPN venue identifier.

Point-in-time contract:
- Every entry reflects fixed structural stadium characteristics known BEFORE season kickoff:
  - ``roof_type``: ``OUTDOORS`` (1), ``DOME`` (2, fixed non-retractable roof), or
    ``RETRACTABLE_UNKNOWN`` (3, retractable roof whose game-time open/closed state is unknown).
  - ``surface``: ``GRASS`` (1) or ``TURF`` (2).
- Retractable-roof stadiums are NEVER classified as open or closed (which is post-game/in-game
  metadata). Observed weather (temperature, wind, precipitation) and referee crew are NEVER
  encoded or emitted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Final

from rivus.adapters.espn.errors import EspnNflVenueError


class NflRoofType(IntEnum):
    """Fixed pre-kickoff roof classification stored as numeric codes in ``FieldStore``."""

    OUTDOORS = 1
    DOME = 2
    RETRACTABLE_UNKNOWN = 3


class NflSurface(IntEnum):
    """Playing surface classification stored as numeric codes in ``FieldStore``."""

    GRASS = 1
    TURF = 2


@dataclass(frozen=True)
class NflVenueMetadata:
    """Immutable pre-kickoff NFL stadium attributes for one ESPN ``venue.id``."""

    venue_id: str
    full_name: str
    roof_type: NflRoofType
    surface: NflSurface
    latitude: float
    longitude: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.latitude) or not -90.0 <= self.latitude <= 90.0:
            raise ValueError(
                f"Invalid WGS-84 latitude {self.latitude!r} for NFL venue {self.venue_id!r}"
            )
        if not math.isfinite(self.longitude) or not -180.0 <= self.longitude <= 180.0:
            raise ValueError(
                f"Invalid WGS-84 longitude {self.longitude!r} for NFL venue {self.venue_id!r}"
            )


_O = NflRoofType.OUTDOORS
_D = NflRoofType.DOME
_R = NflRoofType.RETRACTABLE_UNKNOWN
_G = NflSurface.GRASS
_T = NflSurface.TURF

# Static table verified against live 2023-2026 ESPN NFL scoreboards and official stadium specs.
NFL_VENUES_BY_ESPN_ID: Final[dict[str, NflVenueMetadata]] = {
    "1353": NflVenueMetadata("1353", "Santiago Bernabeu", _R, _G, 40.4530, -3.6883),
    "1775": NflVenueMetadata("1775", "Allianz Arena", _O, _G, 48.2188, 11.6247),
    "1781": NflVenueMetadata("1781", "Stade de France", _O, _G, 48.9244, 2.3601),
    "1875": NflVenueMetadata("1875", "Frankfurt Stadium", _R, _G, 50.0686, 8.6455),
    "2455": NflVenueMetadata("2455", "Wembley Stadium", _O, _G, 51.5560, -0.2795),
    "3493": NflVenueMetadata("3493", "Caesars Superdome", _D, _T, 29.9511, -90.0812),
    "3622": NflVenueMetadata("3622", "Arrowhead Stadium", _O, _G, 39.0489, -94.4839),
    "3628": NflVenueMetadata("3628", "Bank of America Stadium", _O, _T, 35.2258, -80.8528),
    "3673": NflVenueMetadata("3673", "Lumen Field", _O, _T, 47.5952, -122.3316),
    "3679": NflVenueMetadata("3679", "Huntington Bank Field", _O, _G, 41.5061, -81.6995),
    "3687": NflVenueMetadata("3687", "AT&T Stadium", _R, _T, 32.7473, -97.0945),
    "3712": NflVenueMetadata("3712", "EverBank Stadium", _O, _G, 30.3239, -81.6373),
    "3718": NflVenueMetadata("3718", "Tom Benson Hall of Fame Stadium", _O, _T, 40.8200, -81.3979),
    "3719": NflVenueMetadata("3719", "Northwest Stadium", _O, _G, 38.9076, -76.8645),
    "3727": NflVenueMetadata("3727", "Ford Field", _D, _T, 42.3400, -83.0456),
    "3738": NflVenueMetadata("3738", "Gillette Stadium", _O, _T, 42.0909, -71.2643),
    "3752": NflVenueMetadata("3752", "Acrisure Stadium", _O, _G, 40.4468, -80.0158),
    "3798": NflVenueMetadata("3798", "Lambeau Field", _O, _G, 44.5013, -88.0622),
    "3806": NflVenueMetadata("3806", "Lincoln Financial Field", _O, _G, 39.9008, -75.1675),
    "3810": NflVenueMetadata("3810", "Nissan Stadium", _O, _T, 36.1665, -86.7713),
    "3812": NflVenueMetadata("3812", "Lucas Oil Stadium", _R, _T, 39.7601, -86.1639),
    "3814": NflVenueMetadata("3814", "M&T Bank Stadium", _O, _G, 39.2780, -76.6227),
    "3839": NflVenueMetadata("3839", "MetLife Stadium", _O, _T, 40.8128, -74.0742),
    "3874": NflVenueMetadata("3874", "Paycor Stadium", _O, _T, 39.0954, -84.5160),
    "3883": NflVenueMetadata("3883", "Highmark Stadium (Old)", _O, _T, 42.7738, -78.7870),
    "3886": NflVenueMetadata("3886", "Raymond James Stadium", _O, _G, 27.9759, -82.5033),
    "3891": NflVenueMetadata("3891", "Reliant Stadium", _R, _T, 29.6847, -95.4107),
    "3933": NflVenueMetadata("3933", "Soldier Field", _O, _G, 41.8623, -87.6167),
    "3937": NflVenueMetadata("3937", "Empower Field at Mile High", _O, _G, 39.7439, -105.0201),
    "3948": NflVenueMetadata("3948", "Hard Rock Stadium", _O, _G, 25.9580, -80.2389),
    "3970": NflVenueMetadata("3970", "State Farm Stadium", _R, _G, 33.5276, -112.2626),
    "4737": NflVenueMetadata("4737", "Croke Park", _O, _G, 53.3607, -6.2512),
    "4738": NflVenueMetadata("4738", "Levi's Stadium", _O, _G, 37.4030, -121.9700),
    "5239": NflVenueMetadata("5239", "U.S. Bank Stadium", _D, _T, 44.9736, -93.2575),
    "5348": NflVenueMetadata("5348", "Mercedes-Benz Stadium", _R, _T, 33.7553, -84.4006),
    "5534": NflVenueMetadata("5534", "Tottenham Hotspur Stadium", _O, _T, 51.6042, -0.0662),
    "6501": NflVenueMetadata("6501", "Allegiant Stadium", _D, _G, 36.0909, -115.1833),
    "7065": NflVenueMetadata("7065", "SoFi Stadium", _D, _T, 33.9535, -118.3390),
    "7696": NflVenueMetadata("7696", "Olympic Stadium Berlin", _O, _G, 52.5147, 13.2395),
    "8219": NflVenueMetadata("8219", "Estadio Banorte", _O, _G, 19.3029, -99.1505),
    "8748": NflVenueMetadata("8748", "Corinthians Arena", _O, _G, -23.5453, -46.4742),
    "9119": NflVenueMetadata("9119", "Melbourne Cricket Ground", _O, _G, -37.8200, 144.9834),
    "11930": NflVenueMetadata("11930", "FC Bayern Munich Stadium", _O, _G, 48.2188, 11.6247),
    "11931": NflVenueMetadata("11931", "Maracana Stadium", _O, _G, -22.9122, -43.2302),
    "11938": NflVenueMetadata("11938", "Highmark Stadium", _O, _G, 42.7731, -78.7900),
}


def lookup_nfl_venue(venue_id: str | None) -> NflVenueMetadata:
    """Return static pre-kickoff metadata for ESPN ``venue_id`` or raise ``EspnNflVenueError``."""
    if venue_id is None or not venue_id.strip():
        raise EspnNflVenueError("ESPN NFL competition is missing venue.id")
    key = venue_id.strip()
    meta = NFL_VENUES_BY_ESPN_ID.get(key)
    if meta is None:
        raise EspnNflVenueError(f"Unmapped ESPN NFL venue_id={key!r} in NFL_VENUES_BY_ESPN_ID")
    return meta

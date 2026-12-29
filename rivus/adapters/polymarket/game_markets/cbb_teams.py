"""Deterministic NCAA Division I men's college basketball (CBB) team and school canonicalizer.

Bridges naming differences across Polymarket Gamma ``teams[].name``, ESPN scoreboard
``displayName`` / ``location`` / ``shortDisplayName``, and Kalshi ``KXNCAAMBGAME``
``yes_sub_title`` without fuzzy heuristics or ambiguous code-dict collisions.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final

_APOSTROPHES = str.maketrans("", "", "'\u2018\u2019\u02bb`")
_LEADING_ST_RE = re.compile(r"^st\.?\s+")
_MOUNT_ST_RE = re.compile(r"\b(?:mount|mt\.?)\s+st\.?\s+")
_CAL_ST_RE = re.compile(r"\bcal\s+st\.?(?=\s|$)")
_TRAILING_ST_DOT_RE = re.compile(r"\bst\.$")
_TRAILING_ST_WORD_RE = re.compile(r"\bst$")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

# Verified D-I Gamma ``teams[].name`` -> ESPN ``displayName`` canonical keys (post-normalization).
# Never maps non-D1 teams or vendor typos (e.g. South Carolina Gamecocks != USC Upstate).
CBB_GAMMA_TO_ESPN_ALIASES: Final[dict[str, str]] = {
    "albany great danes": "ualbany great danes",
    "american eagles": "american university eagles",
    "app state mountaineers": "appalachian state mountaineers",
    "arkansas little rock trojans": "little rock trojans",
    "army west point black knights": "army black knights",
    "boston u terriers": "boston university terriers",
    "brigham young cougars": "byu cougars",
    "cal baptist lancers": "california baptist lancers",
    "cal golden bears": "california golden bears",
    "california state bakersfield roadrunners": "cal state bakersfield roadrunners",
    "california state fullerton titans": "cal state fullerton titans",
    "california state northridge matadors": "cal state northridge matadors",
    "ccsu blue devils": "central connecticut blue devils",
    "central connecticut state blue devils": "central connecticut blue devils",
    "central florida knights": "ucf knights",
    "citadel bulldogs": "the citadel bulldogs",
    "college of charleston cougars": "charleston cougars",
    "connecticut huskies": "uconn huskies",
    "csu bakersfield roadrunners": "cal state bakersfield roadrunners",
    "csu fullerton titans": "cal state fullerton titans",
    "csu northridge matadors": "cal state northridge matadors",
    "csun matadors": "cal state northridge matadors",
    "detroit titans": "detroit mercy titans",
    "fau owls": "florida atlantic owls",
    "fdu knights": "fairleigh dickinson knights",
    "florida international panthers": "fiu panthers",
    "george washington colonials": "george washington revolutionaries",
    "grambling state tigers": "grambling tigers",
    "illinois chicago flames": "uic flames",
    "indiana university indianapolis jaguars": "iu indianapolis jaguars",
    "ipfw mastodons": "purdue fort wayne mastodons",
    "iupui jaguars": "iu indianapolis jaguars",
    "liu brooklyn blackbirds": "long island university sharks",
    "liu brooklyn sharks": "long island university sharks",
    "liu sharks": "long island university sharks",
    "long island sharks": "long island university sharks",
    "louisiana lafayette ragin cajuns": "louisiana ragin cajuns",
    "louisiana monroe warhawks": "ul monroe warhawks",
    "louisiana state tigers": "lsu tigers",
    "loyola il ramblers": "loyola chicago ramblers",
    "loyola illinois ramblers": "loyola chicago ramblers",
    "loyola md greyhounds": "loyola maryland greyhounds",
    "maryland baltimore county retrievers": "umbc retrievers",
    "massachusetts lowell river hawks": "umass lowell river hawks",
    "massachusetts minutemen": "umass minutemen",
    "mcneese state cowboys": "mcneese cowboys",
    "miami fl hurricanes": "miami hurricanes",
    "miami ohio redhawks": "miami oh redhawks",
    "middle tennessee state blue raiders": "middle tennessee blue raiders",
    "mississippi rebels": "ole miss rebels",
    "missouri kansas city roos": "kansas city roos",
    "mtsu blue raiders": "middle tennessee blue raiders",
    "nebraska omaha mavericks": "omaha mavericks",
    "nevada las vegas rebels": "unlv rebels",
    "new jersey institute of technology highlanders": "njit highlanders",
    "nicholls state colonels": "nicholls colonels",
    "north carolina asheville bulldogs": "unc asheville bulldogs",
    "north carolina greensboro spartans": "unc greensboro spartans",
    "north carolina state wolfpack": "nc state wolfpack",
    "north carolina wilmington seahawks": "unc wilmington seahawks",
    "pennsylvania quakers": "penn quakers",
    "pitt panthers": "pittsburgh panthers",
    "prairie view panthers": "prairie view a m panthers",
    "queens nc royals": "queens university royals",
    "queens royals": "queens university royals",
    "saint francis pa red flash": "saint francis red flash",
    "saint joes hawks": "saint josephs hawks",
    "saint marys ca gaels": "saint marys gaels",
    "saint thomas mn tommies": "saint thomas minnesota tommies",
    "sam houston state bearkats": "sam houston bearkats",
    "seattle redhawks": "seattle u redhawks",
    "seattle university redhawks": "seattle u redhawks",
    "semo redhawks": "southeast missouri state redhawks",
    "sfa lumberjacks": "stephen f austin lumberjacks",
    "siue cougars": "siu edwardsville cougars",
    "south carolina upstate spartans": "usc upstate spartans",
    "southern california trojans": "usc trojans",
    "southern illinois edwardsville cougars": "siu edwardsville cougars",
    "southern methodist mustangs": "smu mustangs",
    "southern university jaguars": "southern jaguars",
    "suny albany great danes": "ualbany great danes",
    "tamu corpus christi islanders": "texas a m corpus christi islanders",
    "tennessee martin skyhawks": "ut martin skyhawks",
    "texas a m cc islanders": "texas a m corpus christi islanders",
    "texas a m commerce lions": "east texas a m lions",
    "texas arlington mavericks": "ut arlington mavericks",
    "texas christian horned frogs": "tcu horned frogs",
    "texas el paso miners": "utep miners",
    "texas rio grande valley vaqueros": "ut rio grande valley vaqueros",
    "texas san antonio roadrunners": "utsa roadrunners",
    "ualr trojans": "little rock trojans",
    "ucsb gauchos": "uc santa barbara gauchos",
    "umes hawks": "maryland eastern shore hawks",
    "umkc roos": "kansas city roos",
    "unca bulldogs": "unc asheville bulldogs",
    "uncg spartans": "unc greensboro spartans",
    "uncw seahawks": "unc wilmington seahawks",
    "university at albany great danes": "ualbany great danes",
    "unlv runnin rebels": "unlv rebels",
    "utrgv vaqueros": "ut rio grande valley vaqueros",
    "virginia commonwealth rams": "vcu rams",
    "virginia military institute keydets": "vmi keydets",
}

# Verified ESPN ``location``/``shortDisplayName`` <-> Kalshi ``yes_sub_title`` school aliases.
# Strictly disambiguates:
# - Miami (FL) vs Miami (OH)
# - Loyola Chicago vs Loyola Maryland vs Loyola Marymount
# - St. John's vs Saint John's (MN)
# - Saint Louis vs Saint Leo
# - USC vs USC Upstate
# - Texas vs Texas A&M vs Texas A&M-Corpus Christi vs East Texas A&M vs North Texas vs
#   Texas Southern vs Texas State vs Texas Tech
CBB_SCHOOL_ALIASES: Final[dict[str, str]] = {
    "a m corpus christi": "texas a m corpus christi",
    "albany": "ualbany",
    "american": "american university",
    "app state": "appalachian state",
    "arkansas little rock": "little rock",
    "army west point": "army",
    "boston u": "boston university",
    "brigham young": "byu",
    "cal": "california",
    "cal baptist": "california baptist",
    "california state bakersfield": "cal state bakersfield",
    "california state fullerton": "cal state fullerton",
    "california state northridge": "cal state northridge",
    "ccsu": "central connecticut",
    "central connecticut state": "central connecticut",
    "central florida": "ucf",
    "citadel": "the citadel",
    "college of charleston": "charleston",
    "connecticut": "uconn",
    "csu bakersfield": "cal state bakersfield",
    "csu fullerton": "cal state fullerton",
    "csu northridge": "cal state northridge",
    "csun": "cal state northridge",
    "detroit": "detroit mercy",
    "fau": "florida atlantic",
    "fdu": "fairleigh dickinson",
    "florida international": "fiu",
    "grambling state": "grambling",
    "illinois chicago": "uic",
    "indiana university indianapolis": "iu indianapolis",
    "ipfw": "purdue fort wayne",
    "iupui": "iu indianapolis",
    "liu": "long island university",
    "liu brooklyn": "long island university",
    "lmu": "loyola marymount",
    "long island": "long island university",
    "louisiana lafayette": "louisiana",
    "louisiana monroe": "ul monroe",
    "louisiana state": "lsu",
    "loyola il": "loyola chicago",
    "loyola illinois": "loyola chicago",
    "loyola md": "loyola maryland",
    "maryland baltimore county": "umbc",
    "massachusetts": "umass",
    "massachusetts lowell": "umass lowell",
    "mcneese state": "mcneese",
    "md eastern shore": "maryland eastern shore",
    "miami": "miami fl",
    "miami florida": "miami fl",
    "miami ohio": "miami oh",
    "middle tennessee state": "middle tennessee",
    "mississippi": "ole miss",
    "missouri kansas city": "kansas city",
    "mtsu": "middle tennessee",
    "n c state": "nc state",
    "nau": "northern arizona",
    "nebraska omaha": "omaha",
    "nevada las vegas": "unlv",
    "new jersey institute of technology": "njit",
    "nicholls state": "nicholls",
    "north carolina asheville": "unc asheville",
    "north carolina greensboro": "unc greensboro",
    "north carolina state": "nc state",
    "north carolina wilmington": "unc wilmington",
    "pennsylvania": "penn",
    "pitt": "pittsburgh",
    "prairie view": "prairie view a m",
    "queens": "queens university",
    "queens nc": "queens university",
    "saint francis pa": "saint francis",
    "saint joes": "saint josephs",
    "saint marys ca": "saint marys",
    "saint thomas": "saint thomas minnesota",
    "saint thomas mn": "saint thomas minnesota",
    "sam houston state": "sam houston",
    "sdsu": "san diego state",
    "se missouri state": "southeast missouri state",
    "seattle": "seattle u",
    "seattle university": "seattle u",
    "semo": "southeast missouri state",
    "sfa": "stephen f austin",
    "siue": "siu edwardsville",
    "sjsu": "san jose state",
    "south carolina upstate": "usc upstate",
    "southern california": "usc",
    "southern illinois edwardsville": "siu edwardsville",
    "southern methodist": "smu",
    "southern u": "southern",
    "southern university": "southern",
    "suny albany": "ualbany",
    "tamu corpus christi": "texas a m corpus christi",
    "tennessee martin": "ut martin",
    "texas a m cc": "texas a m corpus christi",
    "texas a m commerce": "east texas a m",
    "texas arlington": "ut arlington",
    "texas christian": "tcu",
    "texas el paso": "utep",
    "texas rio grande valley": "ut rio grande valley",
    "texas san antonio": "utsa",
    "ualr": "little rock",
    "ucsb": "uc santa barbara",
    "ulm": "ul monroe",
    "umes": "maryland eastern shore",
    "umkc": "kansas city",
    "unc": "north carolina",
    "unca": "unc asheville",
    "uncg": "unc greensboro",
    "uncw": "unc wilmington",
    "university at albany": "ualbany",
    "uta": "ut arlington",
    "utrgv": "ut rio grande valley",
    "uvu": "utah valley",
    "virginia commonwealth": "vcu",
    "virginia military institute": "vmi",
}


def normalize_cbb_team_name(name: str) -> str:
    """Normalize a CBB team or school name to lowercase ASCII tokens.

    Strips NFKD accents (``San José`` -> ``san jose``) and apostrophes/okina
    (``Hawaiʻi`` -> ``hawaii``), expands leading ``st.``/``st `` and ``mount st.``
    to ``saint``, expands ``cal st.`` and trailing ``st.`` to ``state``, and
    collapses non-alphanumeric runs to single spaces.
    """
    stripped = name.strip()
    if not stripped:
        return ""
    decomposed = unicodedata.normalize("NFKD", stripped)
    no_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = no_marks.lower().translate(_APOSTROPHES)
    expanded = _LEADING_ST_RE.sub("saint ", lowered)
    expanded = _MOUNT_ST_RE.sub("mount saint ", expanded)
    expanded = _CAL_ST_RE.sub("cal state", expanded)
    expanded = _TRAILING_ST_DOT_RE.sub("state", expanded)
    return _NON_ALNUM_RE.sub(" ", expanded).strip()


def canonical_cbb_team_name(name: str) -> str:
    """Return canonical D-I CBB full team name (Gamma ``teams[].name`` <-> ESPN ``displayName``)."""
    normalized = normalize_cbb_team_name(name)
    if not normalized:
        return ""
    return CBB_GAMMA_TO_ESPN_ALIASES.get(normalized, normalized)


def canonical_cbb_school_name(name: str) -> str:
    """Return canonical D-I CBB school name (ESPN ``location`` <-> Kalshi ``yes_sub_title``)."""
    normalized = normalize_cbb_team_name(name)
    if not normalized:
        return ""
    normalized = _TRAILING_ST_WORD_RE.sub("state", normalized)
    return CBB_SCHOOL_ALIASES.get(normalized, normalized)

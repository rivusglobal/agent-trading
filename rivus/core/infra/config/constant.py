"""Constants shared by the V3 config validators' value-echo policy (config_value_text.py)."""

from __future__ import annotations

import re
from typing import Final

MAX_LISTED_ENTRIES: Final = 20
MAX_SAFE_ID_CHARS: Final = 130
MAX_PAIR_WORD_CHARS: Final = 16
UNKNOWN_KEY_MATCH_CUTOFF: Final = 0.8
MAX_KEY_MATCH_CHARS: Final = 64
LENGTH_BUCKET_BOUNDS: Final = (8, 16, 32, 64, 128, 256)

UUID_ID: Final = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
HEX64_ID: Final = re.compile(r"0x[0-9a-fA-F]{64}")
PAIR_PART: Final = re.compile(r"[A-Za-z0-9._:/-]{1,120}")
BARE_TICKER: Final = re.compile(r"[A-Z.-]{1,12}")
BAR_FREQUENCY_SHAPE: Final = re.compile(r"[1-9][0-9]{0,2}[smhdw]")
ISO_TIMESTAMP: Final = re.compile(
    r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
)

_SECRET_KEY_WORDS: Final = (
    r"api[_-]?key|secret|token|passw(?:or)?d|passphrase|authorization|credential|private[_-]?key"
)
# Shapes of a credential; an instrument-id pair that contains one is never echoed.
CREDENTIAL_SHAPES: Final = (
    re.compile(r"-----BEGIN [A-Z ]*-----.*?(?:-----END [A-Z ]*-----|$)", re.DOTALL),
    re.compile(r"(?i)\b(?:bearer|basic)\s+[A-Za-z0-9._~+/=-]{4,}"),
    re.compile(
        rf"(?i)(?<![A-Za-z0-9])[A-Za-z0-9_]*(?:{_SECRET_KEY_WORDS})[A-Za-z0-9_]*[\"']?\s*[=:]\s*"
        r"(?:\"[^\"]*\"|'[^']*'|[^\s,;&\"']+)"
    ),
    re.compile(
        r"\b(?:(?:sk|pk|rk)[_-](?:live[_-]|test[_-]|proj[_-]|ant[_-])?[A-Za-z0-9_-]{8,}"
        r"|(?:gh[pousr]_|github_pat_|xox[abprs]-|AKIA|ASIA)[A-Za-z0-9_-]{8,}"
        r"|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*)"
    ),
)

# Session-level params consumed by the NBA feed / real executor but not accepted by the strategy
# __init__. ``nba_feed_game_types`` is the required game-type selection of a
# schedule-driven NBA run: the feed reads it, the strategy never does.
# ``real_execution`` is retired (mode alone arms live); stripped so stored configs still launch.
SESSION_LEVEL_STRATEGY_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "poll_interval_s",
        "home_tricode",
        "away_tricode",
        "game_type",
        "nba_feed_game_types",
        "real_execution",
        "frequency_seconds",
    }
)

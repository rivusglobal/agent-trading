"""Whole-word keyword test for free text (titles, play descriptions)."""

from rivus.core.prediction_markets.data.team_name_matcher import normalize_team_text


def contains_any_word(text: str, *words: str) -> bool:
    """True when any of ``words`` appears in ``text`` as whole words.

    Ceiling: inflections and compounds match only if listed ("misses" is not "miss"; "restart"
    is not "start"); callers list the forms their real inputs use.
    """
    padded = f" {normalize_team_text(text)} "
    return any(f" {normalize_team_text(word)} " in padded for word in words)

"""Boundary: encode/decode one alpha's saved pair-correlation summary object."""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

from rivus.core.research.analysis.signal_store import PairCorrelation

#: Summary objects live outside the pair PREFIX so a pair LIST skips them.
SUMMARY_PREFIX: Final = "signal_correlation_summaries"

# Path / encode failures only: cloud SDK error types are not imported here (no stubs).
SOFT_SUMMARY_WRITE_ERRORS: Final[tuple[type[BaseException], ...]] = (
    OSError,
    TypeError,
    ValueError,
)


def summary_object_key(target_stem: str) -> str:
    return SUMMARY_PREFIX + "/" + target_stem + ".json"


def encode_summary_payload(
    schema: int, pairs: dict[str, PairCorrelation], signals: dict[str, float | None]
) -> dict[str, object]:
    return {"schema": schema, "pairs": {k: list(v) for k, v in pairs.items()}, "signals": signals}


def _pair_from_row(row: object) -> PairCorrelation | None:
    if type(row) is not list or len(row) != 3:
        return None
    corr_v, reason_v, cross_v = row[0], row[1], row[2]
    if corr_v is None:
        corr: float | None = None
    elif type(corr_v) is bool:
        return None
    elif type(corr_v) is int or type(corr_v) is float:
        corr = float(corr_v)
    else:
        return None
    if reason_v is None:
        reason: str | None = None
    elif type(reason_v) is str:
        reason = reason_v
    else:
        return None
    if cross_v is None:
        cross: float | None = None
    elif type(cross_v) is bool:
        return None
    elif type(cross_v) is int or type(cross_v) is float:
        cross = float(cross_v)
    else:
        return None
    return PairCorrelation(corr, reason, cross)


def decode_summary_payload(
    payload: object,
    *,
    schema: int,
    target_stem: str,
    pair_key: Callable[[str, str], str],
    signal_times: Callable[..., dict[str, float | None]],
) -> dict[str, PairCorrelation] | None:
    """Pairs keyed like ``load_cached_pairs``, or ``None`` when the object is unusable. A pair
    whose signals were written since the summary was saved is left out."""
    if type(payload) is not dict:
        return None
    if payload.get("schema") != schema:
        return None
    pairs = payload.get("pairs")
    signals = payload["signals"] if "signals" in payload else {}
    if type(pairs) is not dict or type(signals) is not dict:
        return None
    out: dict[str, PairCorrelation] = {}
    for other, row in pairs.items():
        if type(other) is not str:
            continue
        pair = _pair_from_row(row)
        if pair is None:
            continue
        current = signal_times(target_stem, other)
        if any(signals.get(stem) != written for stem, written in current.items()):
            continue
        out[pair_key(target_stem, other)] = pair
    return out

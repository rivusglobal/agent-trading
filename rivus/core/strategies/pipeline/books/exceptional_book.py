"""Exceptional-signal selection for ``ConstructedBookStrategy`` (``selection='exceptional'``).

Trade only when the cross-sectional score is exceptional, and stay flat otherwise:

  * z = (score - mean) / std over every scored name (population std).
  * entry: long when ``z >= entry_z``, short when ``z <= -entry_z``.
  * hysteresis: a name already held on a side stays while ``z >= exit_z`` (long) /
    ``z <= -exit_z`` (short). ``exit_z < entry_z``, so a score that wobbles around
    the entry line does not flip the position. "Held" is read from the live
    Portfolio, so the rule is stateless and restart-safe.
  * at most ``n_long`` longs / ``n_short`` shorts (highest |z| first); fewer, or none,
    when fewer names qualify. Nothing is forced into the book.
  * minimum holding period is the decision cadence: exits are only evaluated on a
    decision bar, so a position is held at least ``decision_every_bars`` bars.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

import numpy as np

from rivus.core.strategies.pipeline.constraint_resolver import ConstraintError
from rivus.core.strategies.pipeline.exceptional_band import ExceptionalBand
from rivus.core.strategies.pipeline.held_sides import HeldSides
from rivus.core.strategies.pipeline.selection_options_input import SelectionOptionsInput

SELECTIONS = ("top_n", "exceptional")
SELECTION_TOP_N = "top_n"
SELECTION_EXCEPTIONAL = "exceptional"
_Z_EPS = 1e-12

# The ONE copy of what each selection requires of (mode, weighting, neutrality).
# Read by the constructor, the spec boundary and the candidate pre-flight alike.
SELECTION_REQUIRED_OPTIONS: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        SELECTION_EXCEPTIONAL: MappingProxyType(
            {"mode": "long_short", "weighting": "equal", "neutrality": "none"}
        )
    }
)


def check_selection_required_options(
    *, selection: str, mode: str, weighting: str, neutrality: str
) -> None:
    """Raise ``ConstraintError`` when ``mode``/``weighting``/``neutrality`` differ from what
    ``selection`` requires (a selection with no entry in the table requires nothing)."""
    chosen = {"mode": mode, "weighting": weighting, "neutrality": neutrality}
    for field, allowed in SELECTION_REQUIRED_OPTIONS.get(selection, {}).items():
        value = chosen[field]
        if value != allowed:
            raise ConstraintError(
                f"construction.{field}",
                value,
                allowed,
                f"{selection} selection sizes fixed slots and bounds net with max_net_exposure; "
                f"{field}={value} would change that book",
                f"set {field} to {allowed}",
            )


def check_selection_options(options: SelectionOptionsInput) -> None:
    """Structural rules: exceptional options need ``exceptional``; ``exceptional`` needs all of
    them."""
    selection, entry_z, exit_z = options.selection, options.entry_z, options.exit_z
    max_net_exposure, no_trade_band = options.max_net_exposure, options.no_trade_band
    n_long, n_short, gross_exposure = options.n_long, options.n_short, options.gross_exposure
    net_exposure, target_vol = options.net_exposure, options.target_vol
    if selection not in SELECTIONS:
        raise ValueError(f"selection must be one of {SELECTIONS}, got {selection!r}")
    opts = (entry_z, exit_z, max_net_exposure)
    if selection == SELECTION_TOP_N:
        if any(x is not None for x in opts):
            raise ConstraintError(
                "construction.entry_z/exit_z/max_net_exposure",
                "set",
                "only with selection exceptional",
                "they are read only by selection='exceptional'",
                "remove them or set selection to exceptional",
            )
        return
    if entry_z is None or exit_z is None or max_net_exposure is None:
        raise ConstraintError(
            "construction.entry_z/exit_z/max_net_exposure",
            "missing",
            "all three set",
            "selection exceptional has no default threshold or net cap",
            "set entry_z, exit_z and max_net_exposure",
        )
    if not (0 <= exit_z < entry_z):
        raise ConstraintError(
            "construction.exit_z",
            exit_z,
            f"0 <= exit_z < entry_z ({entry_z})",
            "hysteresis needs a lower exit than entry threshold",
            "lower exit_z or raise entry_z",
        )
    if not (0 <= max_net_exposure <= 1):
        raise ConstraintError(
            "construction.max_net_exposure",
            max_net_exposure,
            "[0, 1]",
            "a net-exposure cap is a fraction of capital",
            "set a fraction between 0 and 1",
        )
    if no_trade_band <= 0:
        raise ConstraintError(
            "construction.no_trade_band",
            no_trade_band,
            "> 0",
            "exceptional selection trades only moves worth their cost; a zero band "
            "re-trades every resize",
            "set a positive no_trade_band",
        )
    if net_exposure is not None:
        raise ConstraintError(
            "portfolio.net_exposure",
            net_exposure,
            "unset",
            "exceptional selection bounds net with construction.max_net_exposure; "
            "portfolio.net_exposure would be silently ignored",
            "remove net_exposure and set max_net_exposure",
        )
    slot = gross_exposure / (n_long + n_short)
    if slot < no_trade_band:
        raise ConstraintError(
            "construction.no_trade_band",
            no_trade_band,
            f"<= slot {slot} (gross_exposure / (n_long + n_short))",
            "every entry is a move of one slot; a band above it means no name is ever traded",
            "lower no_trade_band or reduce n_long + n_short",
        )
    check_selection_required_options(
        selection=selection,
        mode=options.mode,
        weighting=options.weighting,
        neutrality=options.neutrality,
    )
    if target_vol is not None:
        raise ConstraintError(
            "construction.target_vol",
            target_vol,
            "unset",
            "an exceptional book can be empty, and a vol-target scale of an empty book is "
            "undefined",
            "remove target_vol",
        )


def exceptional_legs(
    scores: Mapping[str, float],
    held: HeldSides,
    band: ExceptionalBand,
    *,
    n_long: int,
    n_short: int,
) -> tuple[list[str], list[str]]:
    """(longs, shorts): names beyond the entry z, or still beyond the exit z when held."""
    ids = sorted(scores)
    s = np.array([scores[i] for i in ids], dtype=float)
    sd = float(np.std(s))
    if sd < _Z_EPS:
        return [], []
    z = dict(zip(ids, ((s - s.mean()) / sd).tolist(), strict=False))
    entry_z, exit_z = band.entry_z, band.exit_z
    longs = [i for i in ids if z[i] >= entry_z or (i in held.long and z[i] >= exit_z)]
    shorts = [i for i in ids if z[i] <= -entry_z or (i in held.short and z[i] <= -exit_z)]
    longs.sort(key=lambda i: (-z[i], i))
    shorts.sort(key=lambda i: (z[i], i))
    return longs[:n_long], shorts[:n_short]


def cap_net(
    long_w: Mapping[str, float], short_w: Mapping[str, float], max_net: float
) -> tuple[dict[str, float], dict[str, float]]:
    """Scale the heavier side down so |long total - short total| <= ``max_net``."""
    lt, st = sum(long_w.values()), sum(short_w.values())
    if abs(lt - st) <= max_net:
        return dict(long_w), dict(short_w)
    if lt > st:
        k = (st + max_net) / lt
        return {i: w * k for i, w in long_w.items()}, dict(short_w)
    k = (lt + max_net) / st
    return dict(long_w), {i: w * k for i, w in short_w.items()}

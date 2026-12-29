"""Per-instrument skip policy for a vendor bar that breaks an invariant.

A live fetch whose batch fails :func:`rivus.core.research.features.bar.validation.validate_bars` is
refused at the one seam every caller fetches through, so the bad row never reaches the scratch cache
or the cold store. That refusal is correct — and it is about ONE instrument, so it must not cost the
whole job. The instrument is skipped for this job, recorded with the closed
:attr:`rivus.core.market_data.closure.types.SkipCause.INVALID_VENDOR_BARS` cause and its id, and the
other instruments carry on.

It is never repaired: no fill, no clamp, no interpolation, no NaN, and no second vendor (a series is
pinned to one vendor deliberately). The bytes stay untouched and the skip stays visible.

The cap, and why it has its own. An ordinary instrument skip (standing order 13) only fails at zero
usable, because a missing bar is usually one instrument's own history. A bar that breaks an oh/lc
invariant is different: it is a statement about the VENDOR's bytes, and a vendor that serves one
malformed row tends to serve many. So a job fails when invalid-vendor-bar skips exceed the larger of
:data:`~rivus.core.market_data.closure.constant.INVALID_VENDOR_BARS_MAX_SKIP_FRACTION` of the
requested universe (5%) and
:data:`~rivus.core.market_data.closure.constant.INVALID_VENDOR_BARS_MIN_SKIPS` instruments. Both
live in :mod:`rivus.core.market_data.closure.constant` beside every other closure cap.

Five percent because a real single-symbol case in a broad index is about
0.26%, while a vendor-wide regression crosses 5% of any real universe immediately; it is also far
tighter than the downstream IC coverage gate (0.8), so it fires as an early warning rather than
after a mutilated panel has already been scored. The one-instrument floor exists because a share
alone is meaningless on a small universe: one bad symbol is 10% of ten names and 33% of three, so a
pure share cap would fail exactly the ordinary single-row case it is meant to survive. A cap of
"at least one, and no more than 5%" keeps every real one-row defect running while a vendor that
serves malformed rows by the handful still ends the job loudly.
"""

from __future__ import annotations

from collections.abc import Sequence

from rivus.core.infra.process.env_hook import read_process_env
from rivus.core.market_data.closure.constant import (
    INVALID_VENDOR_BARS_MAX_SKIP_FRACTION,
    INVALID_VENDOR_BARS_MIN_SKIPS,
)
from rivus.core.market_data.closure.errors import UniverseTooPartialError
from rivus.core.market_data.closure.universe_skip import display_id

#: Overrides :data:`INVALID_VENDOR_BARS_MAX_SKIP_FRACTION`; a value outside ``(0, 1]`` is refused.
MAX_SKIPPED_FRACTION_ENV = "RIVUS_INVALID_VENDOR_BARS_MAX_SKIP_FRACTION"


def max_skipped_fraction() -> float:
    """The configured share cap, or the closure default when the variable is unset.

    An OPTIONAL tuning knob must never be able to fail a job or a CLI, so a **missing process-env
    reader** (``read_process_env`` raises ``RuntimeError`` on a checkout that never called
    ``compose``) falls back to
    :data:`~rivus.core.market_data.closure.constant.INVALID_VENDOR_BARS_MAX_SKIP_FRACTION`. The knob
    simply cannot be configured there.

    When a reader IS installed and the variable holds a value outside ``(0, 1]`` or a non-number,
    that is a real misconfiguration and is refused loudly (``ValueError``): a job that believes it
    enforces a cap it does not is worse than one that refuses to start.
    """
    try:
        raw = (read_process_env(MAX_SKIPPED_FRACTION_ENV) or "").strip()
    except RuntimeError:
        # No reader installed: the knob cannot be configured, so the default applies.
        return INVALID_VENDOR_BARS_MAX_SKIP_FRACTION
    if not raw:
        return INVALID_VENDOR_BARS_MAX_SKIP_FRACTION
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"{MAX_SKIPPED_FRACTION_ENV} must be a fraction in (0, 1], got {raw!r}"
        ) from exc
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{MAX_SKIPPED_FRACTION_ENV} must be a fraction in (0, 1], got {raw!r}")
    return value


def allowed_skips(requested: int) -> int:
    """The most instruments this job may skip for an invalid vendor batch before failing.

    The larger of the share cap (floored to whole instruments) and the one-instrument floor, so a
    single malformed symbol never fails a job at any universe size.
    """
    share = int(max_skipped_fraction() * requested) if requested > 0 else 0
    return max(INVALID_VENDOR_BARS_MIN_SKIPS, share)


def check_invalid_vendor_bars_cap(requested: int, skipped: Sequence[str]) -> None:
    """Raise :class:`UniverseTooPartialError` when invalid-vendor-bar skips cross the cap.

    ``requested`` is the job's requested instrument count and ``skipped`` the ids skipped for this
    cause so far (the caller excludes every other cause, so a thin universe is still judged by the
    ordinary standing-order-13 rule). Nothing skipped is a no-op, and zero usable always fails.
    """
    unique = list(dict.fromkeys(skipped))
    if not unique:
        return
    count = len(unique)
    remaining = requested - count
    listing = ", ".join(display_id(i) for i in unique[:10])
    if count > 10:
        listing += f", +{count - 10} more"
    if remaining <= 0:
        raise UniverseTooPartialError(
            f"no usable instrument remains (0 of {requested}); every one served an invalid "
            f"vendor bar: {listing}"
        )
    allowed = allowed_skips(requested)
    if count > allowed:
        raise UniverseTooPartialError(
            f"{count} of {requested} instruments were skipped for an invalid vendor bar, over the "
            f"cap of {allowed} (at most {max_skipped_fraction():.0%} of the universe, and at least "
            f"{INVALID_VENDOR_BARS_MIN_SKIPS}; {MAX_SKIPPED_FRACTION_ENV}): {listing}. That is a "
            "vendor defect, not one instrument's bad row; refusing to run on the rest."
        )

"""Errors of ``rivus.core.research.features.alpha``."""

from __future__ import annotations


class AlphaConfigInvalidError(ValueError):
    """A declared alpha setting has the wrong type. A ``ValueError`` so the family validator
    and worker contract test see author-input errors.
    """


class AlphaIcReferenceBarsError(RuntimeError):
    """Raised when a DECLARED reference instrument has too few bars in the window."""

    def __init__(self, instrument_id: str, n_bars: int, required: int) -> None:
        self.instrument_id = instrument_id
        self.n_bars = n_bars
        self.required = required
        super().__init__(
            f"reference instrument {instrument_id!r} has {n_bars} bar(s) in the evaluation "
            f"window, fewer than the {required} required; the alpha declares it as a "
            "reference, so it cannot be evaluated without it. Check that bars exist for "
            "it over the whole window at its declared frequency."
        )

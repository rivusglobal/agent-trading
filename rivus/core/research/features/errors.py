"""Errors of ``rivus.core.research.features``."""

from __future__ import annotations

from typing import Sequence


class LegacyFrequencyLiteralMismatchError(RuntimeError):
    """Legacy source asked for a frequency this context was not provisioned with.

    The context stays the sole owner of the frequency — the stored
    literal is only ever cross-checked against it, never used to select bars.
    """

    def __init__(self, instrument_id: str, requested: str, provisioned: str, lookback: int) -> None:
        self.instrument_id = instrument_id
        self.requested = requested
        self.provisioned = provisioned
        self.lookback = lookback
        # Kept short for the same reason UnprovisionedContextFrequencyError is:
        # this error's highest-stakes destination is a bounded-subprocess
        # failure where the parent keeps only the last, truncated line.
        super().__init__(
            f"{instrument_id!r}: stored alpha source requested {lookback} bars at "
            f"{requested!r}, but this evaluation is provisioned at {provisioned!r}. "
            "This source predates the removal of get_bars' frequency "
            "argument and names a frequency the worldview does not supply — "
            "regenerate the source rather than rescoring it at the wrong frequency."
        )


class ScoreOnlyReplayRefusedError(ValueError):
    """The family reads inputs the score-only replay does not carry, so it is not scored.

    A deterministic ruling on the family (``AlphaFamilyEvaluator.run(scores_only=True)``),
    never an infrastructure failure: the sandbox child reports it with its own exit code so
    the parent can tell it from a crash, kill or timeout.
    """


class UnprovisionedContextFrequencyError(RuntimeError):
    """A ``SimpleBarContext`` holds the (present) instrument at more than one frequency,
    which ``get_bars`` cannot resolve.
    """

    def __init__(self, instrument_id: str, provisioned: Sequence[str], lookback: int) -> None:
        self.instrument_id = instrument_id
        self.lookback = lookback
        self.provisioned = list(provisioned)
        # Kept short enough to survive a truncating reader intact. This error's
        # highest-stakes destination is a bounded-subprocess failure, where the
        # parent keeps only the LAST line of the child's traceback, capped at
        # BOUNDED_CHILD_DETAIL_MAX_CHARS — so an over-long message loses its tail
        # exactly where an operator most needs it. The rationale
        # lives in this MODULE's docstring above (which is never truncated); the
        # message carries only what identifies and fixes the fault.
        super().__init__(
            f"{instrument_id!r}: requested {lookback} bars but this context holds "
            f"bars at more than one frequency for this instrument: {self.provisioned}. "
            "A SimpleBarContext must be constructed with exactly one frequency per "
            "instrument — this is a context-construction bug, not "
            "something get_bars's caller can fix."
        )

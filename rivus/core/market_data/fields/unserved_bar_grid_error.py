"""A bar read named a grid the run does not serve."""

from __future__ import annotations

from collections.abc import Iterable


class UnservedBarGridError(ValueError):
    """A strategy asked for bars on a grid that is not one of the run's declared bar frequencies.

    An empty read must only ever mean "this instrument has no bars yet on a served grid". A grid
    the run never loads can never have bars, so reading it is a code bug and fails loudly rather
    than returning an empty list the strategy would treat as "no signal".
    """

    def __init__(self, requested: str, served: Iterable[str], location: str | None = None) -> None:
        self.requested = requested
        self.served = tuple(sorted(served))
        where = "" if location is None else f" ({location})"
        super().__init__(
            f"strategy requested grid={requested}{where}, this run serves {list(self.served)}. "
            "Read the run's grid from ctx.bar_frequency (and size lookbacks with "
            "ctx.bars_for_minutes) instead of hard-coding it."
        )

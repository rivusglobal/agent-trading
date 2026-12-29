"""The per-dataset facts and the one port the ensure loop calls: ``Dataset`` and ``Fetcher``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Protocol, Sequence

from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.outcome import Outcome


@dataclass(frozen=True)
class Dataset:
    """What ``ensure`` needs to know about one client family; a data row, not a class.

    ``lag_guarded``: a window ending inside ``BAR_COMPLETENESS_LAG`` raises (the source may still
    be filling it). False: the fetcher already handles a live tail, so the window passes through.
    ``remembers_empty``: an EMPTY result is stored as a TTL-bounded negative sentinel, unless the
    result is ``input_pending`` (a sibling dataset has not produced its inputs yet).
    ``inputs``: clients whose stored output this dataset's fetch reads. They are ensured first,
    for the same instrument and window, and only for a request that still needs a fetch.
    ``empty_version``: stamped into the negative sentinel; a sentinel with a lower (or no) version
    is not honoured, so a fix to the source's parser retries the games it dropped: bump it then.
    """

    client: str
    lag_guarded: bool
    remembers_empty: bool
    inputs: tuple[str, ...] = ()
    empty_version: int = 0


class Fetcher(Protocol):
    """One implementation per client family. A transport/API failure of one unit is a FAILED
    outcome (``fetch_failed_outcome``), never EMPTY and never a raise. A client with no historical
    source has no Fetcher: a request for it fails loudly as unregistered."""

    @property
    def dataset(self) -> Dataset: ...

    def find_stored(self, request: BarEnsureRequest) -> Outcome | None:
        """A PRESENT outcome when the store already holds the request's window, else ``None``."""
        ...

    def fetch_and_store(
        self, batch: Sequence[BarEnsureRequest], as_of: datetime
    ) -> Iterable[Outcome]:
        """Fetch ``batch`` from the source and write it stamped; one outcome per request, in order,
        produced lazily so the caller can stop between requests.

        FETCHED, EMPTY (the source answered with nothing), NOT_YET (the source cannot have it
        yet), DEFERRED (a peer holds the claim) or FAILED (skippable).
        """
        ...

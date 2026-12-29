"""Ambient run scope for the fetch hooks.

With no run active (live engines, lazy ``get_bars``, backtest prewarm) every hook is a total no-op
that touches nothing.
Recording needs both an explicit ``with IngestionRun(...)`` and a fetch context naming the requested
instrument.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from typing import TYPE_CHECKING, Protocol

from rivus.core.market_data.ingestion_ledger.call_probe import CallProbe
from rivus.core.market_data.ingestion_ledger.types import FetchContext

if TYPE_CHECKING:
    from contextlib import AbstractContextManager


class LedgerRun(Protocol):
    """The run the fetch hooks record into."""

    @property
    def run_id(self) -> str: ...

    def vendor_call(
        self,
        *,
        context: FetchContext,
        candidate_instrument_id: str,
        frequency: str,
        requested_start: datetime,
        requested_end: datetime,
    ) -> AbstractContextManager[CallProbe]: ...

    def begin_prewarm(self) -> None: ...

    def begin_instrument(
        self,
        instrument_id: str,
        frequency: str,
        requested_start: datetime | None,
        requested_end: datetime | None,
    ) -> None: ...

    def finish_instruments(self) -> None: ...

    def defer_open_instrument(self) -> None: ...

    def instrument_scope(
        self,
        instrument_id: str,
        frequency: str,
        requested_start: datetime | None,
        requested_end: datetime | None,
    ) -> AbstractContextManager[None]: ...


ACTIVE_RUN: ContextVar[LedgerRun | None] = ContextVar("bar_ingestion_active_run", default=None)
FETCH_CONTEXT: ContextVar[FetchContext | None] = ContextVar(
    "bar_ingestion_fetch_context", default=None
)


@contextmanager
def ledger_fetch_context(
    instrument_id: str, existing_closes: Callable[[], Mapping[datetime, float]]
) -> Iterator[None]:
    if ACTIVE_RUN.get() is None:
        yield
        return
    token = FETCH_CONTEXT.set(FetchContext(instrument_id, existing_closes))
    try:
        yield
    finally:
        FETCH_CONTEXT.reset(token)


@contextmanager
def ledger_vendor_call(
    *,
    candidate_instrument_id: str,
    frequency: str,
    requested_start: datetime,
    requested_end: datetime,
) -> Iterator[CallProbe]:
    run = ACTIVE_RUN.get()
    context = FETCH_CONTEXT.get()
    if run is None or context is None:
        yield CallProbe()
        return
    with run.vendor_call(
        context=context,
        candidate_instrument_id=candidate_instrument_id,
        frequency=frequency,
        requested_start=requested_start,
        requested_end=requested_end,
    ) as probe:
        yield probe


def ledger_begin_prewarm() -> None:
    run = ACTIVE_RUN.get()
    if run is not None:
        run.begin_prewarm()


def ledger_begin_instrument(
    instrument_id: str,
    frequency: str,
    requested_start: datetime | None,
    requested_end: datetime | None,
) -> None:
    run = ACTIVE_RUN.get()
    if run is not None:
        run.begin_instrument(instrument_id, frequency, requested_start, requested_end)


def ledger_finish_instruments() -> None:
    run = ACTIVE_RUN.get()
    if run is not None:
        run.finish_instruments()


@contextmanager
def ledger_instrument_scope(
    instrument_id: str,
    frequency: str,
    requested_start: datetime | None,
    requested_end: datetime | None,
) -> Iterator[None]:
    run = ACTIVE_RUN.get()
    if run is None:
        yield
        return
    with run.instrument_scope(instrument_id, frequency, requested_start, requested_end):
        yield

"""Fee schedules looked up by instrument: catalog (instrument -> condition) x fee store."""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import TYPE_CHECKING, AbstractSet, Callable, Iterable, Mapping

from rivus.core.prediction_markets.discovery.assumed_fee_schedules import ASSUMED_FEE_TYPE
from rivus.core.prediction_markets.discovery.venue_fee_schedule_store import VenueFeeScheduleStore
from rivus.core.trading.engine.fee.errors import (
    FeeRateBelowFloorError,
    FeeScheduleMissingError,
    FeeScheduleUnsupportedError,
)
from rivus.core.trading.engine.fee.rate_source import ensure_fee_schedules, is_priced
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend
    from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
        PredictionContractSpec,
    )


@dataclass(frozen=True)
class CatalogFeeRateSource:
    """``FeeRateSource`` over captured schedules; every miss or mismatch raises.

    ``condition_by_instrument`` maps instrument id to lowercased condition id; ``schedules`` is
    keyed by lowercased condition id (latest capture).
    """

    condition_by_instrument: Mapping[str, str]
    schedules: Mapping[str, VenueFeeSchedule]
    expected_host: str

    def schedule_for(self, instrument_id: str) -> VenueFeeSchedule:
        if instrument_id not in self.condition_by_instrument:
            raise FeeScheduleMissingError(f"no condition id on record for {instrument_id}")
        condition_id = self.condition_by_instrument[instrument_id]
        if condition_id not in self.schedules:
            raise FeeScheduleMissingError(
                f"no fee schedule captured for condition {condition_id} ({instrument_id})"
            )
        schedule = self.schedules[condition_id]
        run_assumed = schedule.fee_type == "assumed" and schedule.source_host.startswith("assumed:")
        if schedule.source_host != self.expected_host and not run_assumed:
            raise FeeScheduleUnsupportedError(
                f"schedule for {condition_id} came from {schedule.source_host}, "
                f"this run assumes {self.expected_host}"
            )
        return schedule


def ensure_fee_rate_floor(source: CatalogFeeRateSource, min_rate: float) -> None:
    """Refuse (``FeeRateBelowFloorError``) when a captured schedule charges less than ``min_rate``.

    Covers the whole mapped universe (not only instruments the strategy will trade): a mapped
    instrument with NO schedule also refuses, since it would otherwise die mid-run.
    """
    floor = Decimal(str(min_rate))
    below = sorted(
        f"{instrument_id} (no schedule)"
        if condition_id not in source.schedules
        else f"{instrument_id} ({source.schedules[condition_id].rate})"
        for instrument_id, condition_id in source.condition_by_instrument.items()
        if condition_id not in source.schedules or source.schedules[condition_id].rate < floor
    )
    if below:
        shown = ", ".join(below[:10])
        below_assumed = [
            condition_id in source.schedules
            and source.schedules[condition_id].fee_type == ASSUMED_FEE_TYPE
            for condition_id in source.condition_by_instrument.values()
            if condition_id not in source.schedules or source.schedules[condition_id].rate < floor
        ]
        causes = []
        if any(below_assumed):
            causes.append("assumed_venue_fee_rate is itself below the floor")
        if not all(below_assumed):
            causes.append(
                "the fee store holds each market's CURRENT Gamma schedule; a market from "
                "before the venue charged fees reads rate 0"
            )
        raise FeeRateBelowFloorError(
            f"min_venue_fee_rate {floor} not met by {len(below)} instrument(s): {shown}"
            f"{' ...' if len(below) > 10 else ''}. {'; '.join(causes)}."
        )


def durable_fee_rate_source(
    *,
    storage_backend: StorageBackend,
    contract_specs: Mapping[str, PredictionContractSpec] | None = None,
    instrument_conditions: Mapping[str, str] | None = None,
    expected_host: str,
) -> CatalogFeeRateSource:
    """One snapshot of the durable fee store and the instrument->condition map.

    Both arms produce the same ``CatalogFeeRateSource``: one store read, the same
    preflight behaviour, no sibling source class. Each call performs exactly ONE
    store read. The live runtime builds the startup snapshot with this and
    refreshes it (only) when an instrument registers
    (``RefreshableCatalogFeeRateSource``); the fill path never calls it.

    An empty store returns a source with ``schedules={}`` — NOT ``None``: every
    instrument is then unmetered, and the startup preflight
    (``ensure_fee_schedules``) refuses the run with the full list instead of a
    fill booking a zero. The concrete ``CatalogFeeRateSource`` is the only shape
    this returns, so no caller can branch on "no source".

    ``VenueFeeScheduleStore`` (and its pandas import) is loaded lazily: a
    runtime that never opens this door does not pay for pandas.
    At least one of the two inputs is required; their instrument ids are disjoint and are unioned.
    """

    if contract_specs is None and instrument_conditions is None:
        raise TypeError(
            "durable_fee_rate_source requires at least one of contract_specs or "
            "instrument_conditions"
        )
    condition_by_instrument: dict[str, str] = {}
    if contract_specs is not None:
        condition_by_instrument.update(
            (instrument_id, spec.condition_id.lower())
            for instrument_id, spec in contract_specs.items()
        )
    if instrument_conditions is not None:
        condition_by_instrument.update(
            (instrument_id, condition_id.lower())
            for instrument_id, condition_id in instrument_conditions.items()
        )
    return CatalogFeeRateSource(
        condition_by_instrument=condition_by_instrument,
        schedules=VenueFeeScheduleStore(storage_backend).load_latest(),
        expected_host=expected_host,
    )


class RefreshableCatalogFeeRateSource:
    """The live runtime's ONE fee source: one snapshot, refreshed at registration.

    The live runtime uses it for configured contracts (catalog
    resolver) and for markets discovered mid-stream (explicit
    instrument->condition resolver). The startup snapshot is read once at
    construction (``durable_fee_rate_source``), but a rolling successor contract
    — or a discovered market's schedule captured at its registration — is
    resolved AFTER startup and is therefore absent from that snapshot.
    Instrument registration refreshes the snapshot from the CURRENT resolver
    mapping plus ONE ``VenueFeeScheduleStore.load_latest()`` read (the
    capture path, ``fetch_specs_for_conditions``, may already have appended the
    successor's schedule when its conditions resolved), then swaps it in
    atomically. A fill between refreshes sees either snapshot in full.
    ``schedule_for`` is in-memory: no storage read ever happens inside ``_commit_fills``.
    """

    def __init__(self, initial: CatalogFeeRateSource) -> None:
        self._lock = threading.Lock()
        # Serialises a whole refresh (store read, merge, preflight, install): the static
        # and nba registration paths hold different locks and may overlap.
        self._refresh_lock = threading.Lock()
        self._current = initial
        # Instruments tradeable at startup, named by a caller's protected ids, or
        # marked via ``mark_activated``: the only ones a refresh may not un-meter. A
        # game whose schedule was never acceptable (e.g. maker-charging) is never
        # marked. nba marks a game before its position seeding, so a game that later
        # DEFERs at seeding stays marked: conservative (it keeps a priced game
        # protected), never a veto from an unpriced one.
        self._activated = {i for i in initial.condition_by_instrument if is_priced(initial, i)}
        # Ids ``discard_activated`` retired: a refresh whose caller still names one in its
        # (earlier-taken) protected ids must not resurrect it. ``mark_activated`` clears it.
        self._retired: set[str] = set()

    def schedule_for(self, instrument_id: str) -> VenueFeeSchedule:
        with self._lock:
            current = self._current
        return current.schedule_for(instrument_id)

    def refresh(
        self,
        *,
        storage_backend: StorageBackend,
        contract_specs: Mapping[str, PredictionContractSpec] | None = None,
        instrument_conditions: Mapping[str, str] | None = None,
        expected_host: str,
        protected_instrument_ids: Iterable[str] = (),
    ) -> None:
        """Rebuild the snapshot (one store read) and install it atomically.

        ``protected_instrument_ids`` are instruments already ACTIVATED: the
        rebuilt snapshot must still price every one of them, or the swap is
        REFUSED with ``FeeSchedulePreflightError`` and the old snapshot stays in
        force. Without that check a store change could un-meter an active
        instrument and the failure would surface only after a venue fill.

        Any store/factory/validation failure propagates unchanged: the caller
        (instrument registration) turns it into a typed, logged DEFERRED, never a
        silent zero and never an ACTIVATE on a stale snapshot.
        """
        with self._refresh_lock:
            refreshed = durable_fee_rate_source(
                storage_backend=storage_backend,
                contract_specs=contract_specs,
                instrument_conditions=instrument_conditions,
                expected_host=expected_host,
            )
            with self._lock:
                previous = self._current
            merged = replace(
                refreshed,
                condition_by_instrument={
                    **previous.condition_by_instrument,
                    **refreshed.condition_by_instrument,
                },
            )
            must_price = (self._activated | set(protected_instrument_ids)) - self._retired
            ensure_fee_schedules(merged, sorted(must_price))
            self.replace(merged)
            self._activated = must_price

    def add_captured(
        self, instrument_id: str, schedule: VenueFeeSchedule, *, expected_host: str
    ) -> None:
        """Price ``instrument_id`` from ``schedule`` captured at registration, in memory.

        The paper engine's registration path: no store read or write, so there is
        nothing to defer. The caller preflights ``schedule`` first
        (``ensure_fee_schedules`` over a candidate source); this only merges it
        into the current snapshot and installs the result atomically.
        """
        with self._refresh_lock:
            with self._lock:
                previous = self._current
            self.replace(
                CatalogFeeRateSource(
                    condition_by_instrument={
                        **previous.condition_by_instrument,
                        instrument_id: schedule.condition_id,
                    },
                    schedules={**previous.schedules, schedule.condition_id: schedule},
                    expected_host=expected_host,
                )
            )
            self._activated.add(instrument_id)
            self._retired.discard(instrument_id)

    def mark_activated(self, instrument_id: str) -> None:
        """Record an instrument activated WITHOUT a refresh of its own.

        Without this a later refresh from the other resolver could leave the instrument unpriced.
        """
        with self._refresh_lock:
            self._activated.add(instrument_id)
            self._retired.discard(instrument_id)

    def discard_activated(
        self, instrument_ids: Iterable[str], *, still_protected: Callable[[], AbstractSet[str]]
    ) -> None:
        """Forget retired instruments so they can no longer veto a refresh.

        The caller decided these ids retired earlier, under its own lock. An
        activation may have raced in since: ``still_protected`` is read INSIDE the
        refresh lock (every ``mark_activated`` and refresh serialises on it), and
        any id it names is kept, so a retire decision can never drop an id a
        racing activation just protected.
        """
        retired = set(instrument_ids)
        if not retired:
            return
        with self._refresh_lock:
            retired -= still_protected()
            self._activated.difference_update(retired)
            self._retired |= retired

    def replace(self, snapshot: CatalogFeeRateSource) -> None:
        """Install a pre-built snapshot atomically (``refresh`` is the store-backed path)."""
        with self._lock:
            self._current = snapshot

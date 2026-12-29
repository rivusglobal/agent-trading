"""ClobCaptureService: keeps the current and next 5m windows subscribed and recorded."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone
from typing import Protocol

from rivus.adapters.polymarket.clob_capture.window_resolver import (
    WindowResolver,
    WindowTokens,
    outcome_spec,
)
from rivus.core.contracts.market_event import MarketEvent
from rivus.core.prediction_markets.clob_capture.recorder import (
    CaptureTarget,
    ClobCaptureRecorder,
)
from rivus.core.prediction_markets.clob_capture.records import (
    WINDOW_SECONDS,
    Outcome,
    WindowKey,
)
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec

logger = logging.getLogger(__name__)

REFRESH_INTERVAL_SECONDS = 5.0
# Windows kept subscribed ahead of now, in addition to the current one.
WINDOWS_AHEAD = 1


class CaptureStream(Protocol):
    """The part of ``PolymarketStreamingClient`` the service drives."""

    def connect(self, instruments: list[str], **kwargs: object) -> None: ...
    def disconnect(self) -> None: ...
    def stream_events(self) -> Iterator[MarketEvent]: ...
    def subscribe_contracts(self, specs: Iterable[PredictionContractSpec]) -> None: ...
    def unsubscribe_contracts(self, instrument_ids: Iterable[str]) -> None: ...
    def complete_gap_recovery(self, cutoff: datetime) -> None: ...
    def configure_gap_recovery(
        self,
        *,
        on_gap: Callable[[], None],
        on_transport_restored: Callable[[datetime], None],
    ) -> None: ...


class ClobCaptureService:
    """Thread contract: ``run`` consumes events on the caller's thread; ``tick`` and the gap
    callbacks run on others; every touch of the recorder and gap state holds ``_lock``."""

    def __init__(
        self,
        stream: CaptureStream,
        recorder: ClobCaptureRecorder,
        resolver: WindowResolver,
        assets: tuple[str, ...],
        now_ms: Callable[[], int],
    ) -> None:
        self._stream = stream
        self._recorder = recorder
        self._resolver = resolver
        self._assets = assets
        self._now_ms = now_ms
        self._lock = threading.Lock()
        self._targets: dict[str, CaptureTarget] = {}
        self._subscribed: dict[WindowKey, tuple[str, str]] = {}
        self._gap_open_ms: int | None = None
        stream.configure_gap_recovery(
            on_gap=self._on_gap, on_transport_restored=self._on_transport_restored
        )

    def start(self) -> None:
        """Connect, subscribe, and record the process-down time since the last frame as a gap."""
        previous = self._recorder.previous_status()
        self._stream.connect([])
        self.tick()
        now_ms = self._now_ms()
        if previous is not None and previous.last_frame_ms is not None:
            end_ms = max(now_ms, previous.last_frame_ms + 1)
            with self._lock:
                self._recorder.record_gap(previous.last_frame_ms, end_ms, "process_down")

    def run(self) -> None:
        """Record events until the stream ends (``disconnect``) or raises."""
        for event in self._stream.stream_events():
            with self._lock:
                target = self._targets.get(event.instrument_id)
                if target is None:
                    self._recorder.late_dropped += 1
                    continue
                self._recorder.record(event, target)

    def tick(self) -> None:
        """Subscribe due windows, seal and unsubscribe finished ones, publish the status."""
        now_ms = self._now_ms()
        self._subscribe_due(now_ms)
        with self._lock:
            sealed = self._recorder.maintain(now_ms)
            self._recorder.publish_status(now_ms)
        for window in sealed:
            self._unsubscribe(window)

    def disconnect(self) -> None:
        """End the stream so ``run`` finishes draining queued events and returns."""
        self._stream.disconnect()

    def stop(self) -> None:
        """End the stream first, then flush every open window's buffered rows."""
        self._stream.disconnect()
        with self._lock:
            self._recorder.flush_all(self._now_ms())

    def _subscribe_due(self, now_ms: int) -> None:
        """One subscribe call for every window that became due: the venue drops a socket that
        receives a burst of per-window control messages right after connecting."""
        current = now_ms // 1000 // WINDOW_SECONDS * WINDOW_SECONDS
        due: list[WindowTokens] = []
        for asset in self._assets:
            for ahead in range(WINDOWS_AHEAD + 1):
                window = WindowKey(asset, current + ahead * WINDOW_SECONDS)
                if window in self._subscribed:
                    continue
                tokens = self._resolver.resolve(window)
                if tokens is not None:
                    due.append(tokens)
        if not due:
            return
        specs: list[PredictionContractSpec] = []
        with self._lock:
            for tokens in due:
                up, down = tokens.up_token_id, tokens.down_token_id
                self._recorder.track(tokens.window, now_ms)
                self._targets[f"polymarket:{up}"] = CaptureTarget(tokens.window, Outcome.UP, up)
                self._targets[f"polymarket:{down}"] = CaptureTarget(
                    tokens.window, Outcome.DOWN, down
                )
                specs += [outcome_spec(tokens, up), outcome_spec(tokens, down)]
        self._stream.subscribe_contracts(specs)
        for tokens in due:
            self._subscribed[tokens.window] = (
                f"polymarket:{tokens.up_token_id}",
                f"polymarket:{tokens.down_token_id}",
            )

    def _unsubscribe(self, window: WindowKey) -> None:
        instruments = self._subscribed.pop(window)
        self._stream.unsubscribe_contracts(instruments)
        with self._lock:
            for instrument in instruments:
                del self._targets[instrument]

    def _on_gap(self) -> None:
        with self._lock:
            self._gap_open_ms = self._now_ms()

    def _on_transport_restored(self, restored_at: datetime) -> None:
        end_ms = int(restored_at.timestamp() * 1000)
        with self._lock:
            start_ms = self._gap_open_ms if self._gap_open_ms is not None else end_ms - 1
            self._gap_open_ms = None
            self._recorder.record_gap(start_ms, max(end_ms, start_ms + 1), "transport")
            self._recorder.note_reconnect()
        self._stream.complete_gap_recovery(datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc))


def run_service(service: ClobCaptureService, stop: threading.Event) -> None:
    """Record until ``stop`` is set or a thread fails; disconnect, drain, then flush."""

    def _ticker() -> None:
        try:
            while not stop.wait(REFRESH_INTERVAL_SECONDS):
                service.tick()
        finally:
            service.disconnect()

    service.start()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="clob-capture-tick") as pool:
        ticker = pool.submit(_ticker)
        try:
            service.run()
        finally:
            stop.set()
            wait((ticker,))
            service.stop()
        ticker.result()

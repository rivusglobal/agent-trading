"""Outcome contracts of the live CLOB capture: which tokens are subscribed and what is recorded."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path

import pytest

import rivus.adapters.polymarket.clob_capture.service as service_mod
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.clob_capture.service import ClobCaptureService, run_service
from rivus.adapters.polymarket.clob_capture.store import ClobCaptureStore
from rivus.adapters.polymarket.clob_capture.window_resolver import (
    GammaWindowResolver,
    WindowTokens,
    outcome_spec,
)
from rivus.adapters.polymarket.market_data.streaming import PolymarketStreamingClient
from rivus.core.contracts.market_event import EventHeader, MarketEvent
from rivus.core.prediction_markets.clob_capture.recorder import SEAL_GRACE_MS, ClobCaptureRecorder
from rivus.core.prediction_markets.clob_capture.records import (
    CaptureKind,
    CaptureStatus,
    WindowKey,
)
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec

_NOW_S = 1_797_100_800 + 30
_CURRENT = _NOW_S // 300 * 300


class _FakeStream:
    def __init__(self) -> None:
        self.specs: list[PredictionContractSpec] = []
        self.unsubscribed: list[str] = []
        self.recovered_to: list[datetime] = []
        self.on_gap: Callable[[], None] | None = None
        self.on_restored: Callable[[datetime], None] | None = None
        self.events: list[MarketEvent] = []

    def connect(self, instruments: list[str], **kwargs: object) -> None:
        assert instruments == []

    def disconnect(self) -> None:
        return None

    def stream_events(self) -> Iterator[MarketEvent]:
        yield from self.events

    def subscribe_contracts(self, specs: Iterable[PredictionContractSpec]) -> None:
        self.specs.extend(specs)

    def unsubscribe_contracts(self, instrument_ids: Iterable[str]) -> None:
        self.unsubscribed.extend(instrument_ids)

    def complete_gap_recovery(self, cutoff: datetime) -> None:
        self.recovered_to.append(cutoff)

    def configure_gap_recovery(
        self, *, on_gap: Callable[[], None], on_transport_restored: Callable[[datetime], None]
    ) -> None:
        self.on_gap, self.on_restored = on_gap, on_transport_restored


class _FakeResolver:
    def resolve(self, window: WindowKey) -> WindowTokens | None:
        return WindowTokens(
            window,
            f"cond-{window.asset}-{window.window_start}",
            f"up-{window.asset}-{window.window_start}",
            f"down-{window.asset}-{window.window_start}",
        )


class _Clock:
    def __init__(self, now_ms: int) -> None:
        self.now_ms = now_ms

    def __call__(self) -> int:
        return self.now_ms


def _service(
    tmp_path: Path, clock: _Clock, assets: tuple[str, ...] = ("btc", "eth")
) -> tuple[ClobCaptureService, _FakeStream, ClobCaptureStore]:
    store = ClobCaptureStore(LocalStorageBackend(tmp_path))
    stream = _FakeStream()
    recorder = ClobCaptureRecorder(store, started_ms=clock.now_ms)
    return (
        ClobCaptureService(stream, recorder, _FakeResolver(), assets, clock),
        stream,
        store,
    )


def _book(instrument_id: str, ms: int) -> MarketEvent:
    header = EventHeader(
        instrument_id,
        datetime.fromtimestamp(ms / 1000, tz=timezone.utc),
        0,
        "polymarket",
        arrival_timestamp=datetime.fromtimestamp(ms / 1000 + 0.01, tz=timezone.utc),
    )
    return MarketEvent.create_book_l2_event(header, bids=[[0.4, 5.0]], asks=[[0.6, 5.0]])


def test_current_and_next_window_of_every_asset_get_both_outcome_tokens_as_streamed_tokens(
    tmp_path: Path,
) -> None:
    service, stream, _ = _service(tmp_path, _Clock(_NOW_S * 1000))
    service.start()
    service.tick()

    streamed = {spec.yes_token_id for spec in stream.specs}
    expected = {
        f"{side}-{asset}-{start}"
        for asset in ("btc", "eth")
        for start in (_CURRENT, _CURRENT + 300)
        for side in ("up", "down")
    }
    assert streamed == expected
    assert len(stream.specs) == len(expected)


def test_events_of_both_tokens_are_recorded_under_their_outcome(tmp_path: Path) -> None:
    clock = _Clock(_NOW_S * 1000)
    service, stream, store = _service(tmp_path, clock, assets=("btc",))
    service.start()
    stream.events = [
        _book(f"polymarket:up-btc-{_CURRENT}", clock.now_ms + 1000),
        _book(f"polymarket:down-btc-{_CURRENT}", clock.now_ms + 2000),
        _book("polymarket:not-subscribed", clock.now_ms + 3000),
    ]
    service.run()
    clock.now_ms = (_CURRENT + 300) * 1000 + SEAL_GRACE_MS
    service.tick()

    l1 = store.read_window(CaptureKind.L1, WindowKey("btc", _CURRENT))
    assert l1[["token_id", "outcome"]].values.tolist() == [
        [f"up-btc-{_CURRENT}", "up"],
        [f"down-btc-{_CURRENT}", "down"],
    ]


def test_finished_window_is_sealed_and_its_tokens_unsubscribed_once(tmp_path: Path) -> None:
    clock = _Clock(_NOW_S * 1000)
    service, stream, store = _service(tmp_path, clock, assets=("btc",))
    service.start()
    clock.now_ms = (_CURRENT + 300) * 1000 + SEAL_GRACE_MS
    service.tick()
    service.tick()

    assert sorted(stream.unsubscribed) == sorted(
        [f"polymarket:up-btc-{_CURRENT}", f"polymarket:down-btc-{_CURRENT}"]
    )
    status = store.read_status()
    assert status is not None and status.open_windows == 2


def test_transport_gap_is_recorded_on_open_windows_and_recovery_cutoff_is_the_gap_start(
    tmp_path: Path,
) -> None:
    clock = _Clock(_NOW_S * 1000)
    service, stream, store = _service(tmp_path, clock, assets=("btc",))
    service.start()
    assert stream.on_gap is not None and stream.on_restored is not None
    clock.now_ms += 4000
    stream.on_gap()
    restored = datetime.fromtimestamp(clock.now_ms / 1000 + 9, tz=timezone.utc)
    stream.on_restored(restored)
    clock.now_ms = (_CURRENT + 300) * 1000 + SEAL_GRACE_MS
    service.tick()

    gaps = store.read_window(CaptureKind.GAP, WindowKey("btc", _CURRENT))
    assert gaps[["start_ms", "end_ms", "reason"]].values.tolist() == [
        [_NOW_S * 1000 + 4000, _NOW_S * 1000 + 13000, "transport"]
    ]
    assert stream.recovered_to == [datetime.fromtimestamp(_NOW_S + 4, tz=timezone.utc)]


def test_restart_records_the_down_time_since_the_previous_last_frame(tmp_path: Path) -> None:
    clock = _Clock(_NOW_S * 1000)
    service, _, store = _service(tmp_path, clock, assets=("btc",))
    store.write_status(CaptureStatus(1, 1, _NOW_S * 1000 - 20_000, 0, 1, 1, 1, 0))
    service.start()
    clock.now_ms = (_CURRENT + 300) * 1000 + SEAL_GRACE_MS
    service.tick()

    gaps = store.read_window(CaptureKind.GAP, WindowKey("btc", _CURRENT))
    assert gaps[["start_ms", "end_ms", "reason"]].values.tolist() == [
        [_NOW_S * 1000 - 20_000, _NOW_S * 1000, "process_down"]
    ]


def test_stream_client_registers_both_outcome_tokens_of_a_window(tmp_path: Path) -> None:
    tokens = WindowTokens(WindowKey("btc", _CURRENT), "cond", "tok-up", "tok-down")
    specs = [outcome_spec(tokens, "tok-up"), outcome_spec(tokens, "tok-down")]

    client = PolymarketStreamingClient.from_contract_specs(specs)

    assert set(client.contract_specs) == {"polymarket:tok-up", "polymarket:tok-down"}


class _Response:
    def __init__(self, payload: object) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> object:
        return self._payload


class _Session:
    def __init__(self, payload: object) -> None:
        self.payload = payload
        self.slugs: list[str] = []

    def get(self, url: str, *, params: dict[str, str], timeout: float) -> _Response:
        self.slugs.append(params["slug"])
        return _Response(self.payload)


def _market(outcomes: list[str], tokens: list[str]) -> dict[str, str]:
    return {
        "conditionId": "0xabc",
        "outcomes": json.dumps(outcomes),
        "clobTokenIds": json.dumps(tokens),
    }


def test_resolver_maps_outcome_labels_to_tokens_whatever_their_order() -> None:
    session = _Session([_market(["Down", "Up"], ["t-down", "t-up"])])

    tokens = GammaWindowResolver(session).resolve(WindowKey("sol", _CURRENT))

    assert tokens == WindowTokens(WindowKey("sol", _CURRENT), "0xabc", "t-up", "t-down")
    assert session.slugs == [f"sol-updown-5m-{_CURRENT}"]


def test_resolver_returns_none_for_an_unlisted_window_and_refuses_ambiguous_ones() -> None:
    assert GammaWindowResolver(_Session([])).resolve(WindowKey("sol", _CURRENT)) is None
    with pytest.raises(ValueError, match="not Up/Down"):
        GammaWindowResolver(_Session([_market(["Yes", "No"], ["a", "b"])])).resolve(
            WindowKey("sol", _CURRENT)
        )


@pytest.mark.parametrize("offset_ms", [0, 5_000])
def test_restart_clamps_gap_end_when_clock_is_not_ahead_of_previous_last_frame(
    tmp_path: Path, offset_ms: int
) -> None:
    clock = _Clock(_NOW_S * 1000)
    service, _, store = _service(tmp_path, clock, assets=("btc",))
    prev_frame_ms = clock.now_ms + offset_ms
    store.write_status(CaptureStatus(1, 1, prev_frame_ms, 0, 1, 1, 1, 0))

    service.start()
    clock.now_ms = (_CURRENT + 300) * 1000 + SEAL_GRACE_MS
    service.tick()

    gaps = store.read_window(CaptureKind.GAP, WindowKey("btc", _CURRENT))
    assert gaps[["start_ms", "end_ms", "reason"]].values.tolist() == [
        [prev_frame_ms, prev_frame_ms + 1, "process_down"]
    ]


class _BlockingStream(_FakeStream):
    def __init__(self, initial: list[MarketEvent], tail: list[MarketEvent]) -> None:
        super().__init__()
        self._initial = initial
        self._tail = tail
        self.started_blocking = threading.Event()
        self.disconnected = threading.Event()

    def disconnect(self) -> None:
        self.disconnected.set()

    def stream_events(self) -> Iterator[MarketEvent]:
        yield from self._initial
        self.started_blocking.set()
        assert self.disconnected.wait(timeout=5.0)
        yield from self._tail


def test_ticker_exception_unblocks_run_service_propagates_and_flushes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service_mod, "REFRESH_INTERVAL_SECONDS", 0.01)
    clock = _Clock(_NOW_S * 1000)
    store = ClobCaptureStore(LocalStorageBackend(tmp_path))
    stream = _BlockingStream(
        initial=[_book(f"polymarket:up-btc-{_CURRENT}", clock.now_ms + 1000)],
        tail=[],
    )
    recorder = ClobCaptureRecorder(store, started_ms=clock.now_ms)
    service = ClobCaptureService(stream, recorder, _FakeResolver(), ("btc",), clock)
    calls = 0
    original_tick = service.tick

    def failing_tick() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            original_tick()
            return
        raise RuntimeError("ticker boom")

    monkeypatch.setattr(service, "tick", failing_tick)

    with pytest.raises(RuntimeError, match="ticker boom"):
        run_service(service, threading.Event())

    assert stream.disconnected.is_set()
    l1 = store.read_window(CaptureKind.L1, WindowKey("btc", _CURRENT))
    assert l1["token_id"].tolist() == [f"up-btc-{_CURRENT}"]


def test_run_service_disconnects_and_drains_tail_events_before_flushing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service_mod, "REFRESH_INTERVAL_SECONDS", 0.01)
    clock = _Clock(_NOW_S * 1000)
    store = ClobCaptureStore(LocalStorageBackend(tmp_path))
    stream = _BlockingStream(
        initial=[_book(f"polymarket:up-btc-{_CURRENT}", clock.now_ms + 1000)],
        tail=[_book(f"polymarket:down-btc-{_CURRENT}", clock.now_ms + 2000)],
    )
    recorder = ClobCaptureRecorder(store, started_ms=clock.now_ms)
    service = ClobCaptureService(stream, recorder, _FakeResolver(), ("btc",), clock)
    stop = threading.Event()

    def trigger_stop() -> None:
        assert stream.started_blocking.wait(timeout=5.0)
        stop.set()

    stopper = threading.Thread(target=trigger_stop)
    stopper.start()
    try:
        run_service(service, stop)
    finally:
        stopper.join()

    l1 = store.read_window(CaptureKind.L1, WindowKey("btc", _CURRENT))
    assert l1[["token_id", "outcome"]].values.tolist() == [
        [f"up-btc-{_CURRENT}", "up"],
        [f"down-btc-{_CURRENT}", "down"],
    ]

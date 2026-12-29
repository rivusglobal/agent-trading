"""Two appends that overlap on the shared fee-schedule file both keep their rows."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.prediction_markets.discovery.venue_fee_schedule_store import VenueFeeScheduleStore
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule


def _schedule(condition_id: str) -> VenueFeeSchedule:
    return VenueFeeSchedule(
        condition_id=condition_id,
        captured_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        source_host="gamma-api.polymarket.com",
        fee_type="sports_fees_v2",
        fees_enabled=True,
        rate=Decimal("0.05"),
        exponent=1,
        taker_only=True,
        rebate_rate=Decimal("0.25"),
    )


class _PeerWritesAfterTheRead(LocalStorageBackend):
    """Another writer appends between this writer's first read and its write."""

    peer: VenueFeeSchedule | None = None

    def read_bytes_with_version(self, key: str) -> tuple[bytes, str]:
        try:
            return super().read_bytes_with_version(key)
        finally:
            peer, self.peer = self.peer, None
            if peer is not None:
                VenueFeeScheduleStore(self).append([peer])


def test_an_overlapping_append_loses_no_row(tmp_path: Path) -> None:
    backend = _PeerWritesAfterTheRead(root_dir=tmp_path)
    store = VenueFeeScheduleStore(backend)
    store.append([_schedule("first")])
    backend.peer = _schedule("peer")

    assert store.append([_schedule("mine")]) == 1

    assert sorted(store.load_latest()) == ["first", "mine", "peer"]

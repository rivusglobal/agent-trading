"""Empty markers written by the retired 15s-only NBA refusal are not trusted."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.bar_stamp_store import (
    read_honoured_sentinel,
    write_empty_sentinel,
)
from rivus.core.market_data.bars.ensure.constant import CLIENT_VENUE_NBA


def test_only_the_retired_frequency_refusal_is_asked_again(tmp_path: Path) -> None:
    backend = LocalStorageBackend(tmp_path)
    start = datetime(2025, 11, 1, tzinfo=timezone.utc)
    as_of = start + timedelta(days=30)
    old, genuine = (
        BarEnsureRequest(
            client=CLIENT_VENUE_NBA,
            instrument_id=instrument,
            frequency="1m",
            window_start=start,
            window_end=start + timedelta(days=2),
        )
        for instrument in ("NBA:nba-bos-nyk-2025-11-01", "NBA:nba-lal-den-2025-11-01")
    )
    # The literal text the retired code stored, not the constant: stored markers do not change.
    write_empty_sentinel(
        backend,
        old,
        as_of,
        "the NBA bar ingest produces 15s bars only, not 1m",
        0,
    )
    write_empty_sentinel(backend, genuine, as_of, "no trade tape", 0)

    assert read_honoured_sentinel(backend, old, as_of, 0) is None
    assert read_honoured_sentinel(backend, genuine, as_of, 0) is not None

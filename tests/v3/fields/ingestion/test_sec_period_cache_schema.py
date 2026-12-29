"""A quarter cached before ``accepted_at`` existed is refetched, never served."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pa_parquet
import pytest

from rivus.adapters.local.period_cache_coordinator import PeriodCacheCoordinator
from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.sec.form4_client import SecForm4Client
from rivus.adapters.sec.mdna_client import SecMdnaClient
from rivus.adapters.sec.period_cache import stamp_fetched_at
from rivus.core.market_data.bars.sources.period_fetch_source import CachePeriod, PeriodGrain
from rivus.core.market_data.fields.ingestion.constant import CLIENT_SEC_FORM4, CLIENT_SEC_MDNA
from rivus.core.market_data.fields.ingestion.source_manifest import SharedClientPool


@pytest.mark.parametrize(
    ("client_type", "old_namespace"),
    [(SecForm4Client, CLIENT_SEC_FORM4), (SecMdnaClient, CLIENT_SEC_MDNA)],
)
def test_pre_accepted_at_artifact_is_not_served(
    client_type: type[SecForm4Client] | type[SecMdnaClient],
    old_namespace: str,
    tmp_path: Path,
) -> None:
    old = stamp_fetched_at(
        pa.table({"filing_date": ["2019-06-28"]}), datetime(2020, 1, 1, tzinfo=timezone.utc)
    )
    hot = tmp_path / "hot" / old_namespace / "ABBV_2019Q2.parquet"
    hot.parent.mkdir(parents=True)
    pa_parquet.write_table(old, hot)
    coordinator = PeriodCacheCoordinator(LocalStorageBackend(tmp_path / "cold"), tmp_path / "hot")

    cached = coordinator.peek(
        client_type(clients=SharedClientPool()),
        "ABBV",
        CachePeriod(PeriodGrain.QUARTER, 2019, 2),
    )

    assert cached is None

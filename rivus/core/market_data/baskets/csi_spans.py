"""The stored CSI 300 / CSI 500 membership spans and the basket snapshots derived from them.

The spans object is the single CSI membership source for stage-one readers: live readers and
sandbox prewarm derive both baskets from one spans read, with zero writes to cold or shared
hot storage.
"""

from __future__ import annotations

import datetime as dt
import io
from typing import Final

import pyarrow as pa
import pyarrow.parquet as pq

from rivus.core.market_data.baskets.types import BasketConstituent, BasketDefinition, BasketSource
from rivus.core.market_data.catalog.csi_membership import (
    MembershipSource,
    MembershipSpan,
    members_on,
)

SPANS_KEY: Final = "universe_membership/csi.parquet"
CSI_ETF_BY_INDEX_CODE: Final = {
    "300": "ashare_equity:510300.SH",
    "500": "ashare_equity:510500.SH",
}
CSI_INDEX_CODE_BY_ETF: Final = {etf: code for code, etf in CSI_ETF_BY_INDEX_CODE.items()}
_SCHEMA: Final = pa.schema(
    [
        ("index_code", pa.string()),
        ("instrument_id", pa.string()),
        ("effective_from", pa.date32()),
        ("effective_to", pa.date32()),
        ("source", pa.string()),
        ("announced_at", pa.date32()),
    ]
)


def spans_to_bytes(spans: tuple[MembershipSpan, ...]) -> bytes:
    ordered = sorted(spans, key=lambda s: (s.index_code, s.effective_from, s.instrument_id))
    table = pa.Table.from_pylist(
        [
            {
                "index_code": s.index_code,
                "instrument_id": s.instrument_id,
                "effective_from": s.effective_from,
                "effective_to": s.effective_to,
                "source": s.source.value,
                "announced_at": s.announced_at,
            }
            for s in ordered
        ],
        schema=_SCHEMA,
    )
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    return buffer.getvalue()


def spans_from_bytes(data: bytes) -> tuple[MembershipSpan, ...]:
    return tuple(
        MembershipSpan(
            index_code=row["index_code"],
            instrument_id=row["instrument_id"],
            effective_from=row["effective_from"],
            effective_to=row["effective_to"],
            source=MembershipSource(row["source"]),
            announced_at=row["announced_at"],
        )
        for row in pq.read_table(io.BytesIO(data)).to_pylist()
    )


def csi_definitions(
    spans: tuple[MembershipSpan, ...], index_code: str
) -> tuple[BasketDefinition, ...]:
    """One snapshot per boundary date; ``filed_at`` is that date's UTC midnight."""
    etf = CSI_ETF_BY_INDEX_CODE[index_code]
    days = sorted(
        {
            day
            for s in spans
            if s.index_code == index_code
            for day in (s.effective_from, s.effective_to)
            if day is not None
        }
    )
    return tuple(
        BasketDefinition(
            etf_instrument_id=etf,
            period_end=day,
            filed_at=dt.datetime.combine(day, dt.time.min, tzinfo=dt.timezone.utc),
            source=BasketSource.CSI_SPANS,
            constituents=tuple(
                BasketConstituent(instrument_id, None, None, None)
                for instrument_id in sorted(members_on(spans, index_code, day))
            ),
            accession_number=f"csi_spans|{index_code}|{day.isoformat()}",
        )
        for day in days
    )

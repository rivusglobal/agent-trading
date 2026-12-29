"""Arrow codec for ``PortfolioSnapshotRow``."""

from decimal import Decimal
from typing import List, Sequence

import pyarrow as pa

from rivus.core.contracts.portfolio import Portfolio, Position
from rivus.core.trading.recording.codec import RecordingCodec
from rivus.core.trading.recording.timeline_encoder import (
    ARROW_DECIMAL,
    decimal_for_arrow,
    ensure_utc,
)
from rivus.core.trading.recording.types import PortfolioSnapshotRow

# Every ``Position`` field, INCLUDING the two P&L fields the published
# timeline's ``POSITION_STRUCT`` drops. Flat positions are kept here too: the
# published artifact omits them as an information-preserving size optimization,
# but a private spill that a run reads back must reproduce the exact
# ``Portfolio`` the engine held.
FULL_POSITION_STRUCT = pa.struct(
    [
        pa.field("instrument_id", pa.string()),
        pa.field("quantity", ARROW_DECIMAL),
        pa.field("entry_price", ARROW_DECIMAL),
        pa.field("current_price", ARROW_DECIMAL),
        pa.field("unrealized_pnl", ARROW_DECIMAL),
        pa.field("realized_pnl", ARROW_DECIMAL),
    ]
)

PORTFOLIO_SNAPSHOT_ROW_SCHEMA = pa.schema(
    [
        pa.field("timestamp", pa.timestamp("us", tz="UTC")),
        pa.field("portfolio_timestamp", pa.timestamp("us", tz="UTC")),
        pa.field("cash", ARROW_DECIMAL),
        pa.field("account_id", pa.string()),
        pa.field("positions", pa.list_(FULL_POSITION_STRUCT)),
    ]
)


def encode_position(position: Position) -> dict[str, object]:
    """Encode one ``Position`` into a :data:`FULL_POSITION_STRUCT` value."""
    return {
        "instrument_id": position.instrument_id,
        "quantity": decimal_for_arrow(position.quantity),
        "entry_price": decimal_for_arrow(position.entry_price),
        "current_price": decimal_for_arrow(position.current_price),
        "unrealized_pnl": decimal_for_arrow(position.unrealized_pnl),
        "realized_pnl": decimal_for_arrow(position.realized_pnl),
    }


def decode_position(value: dict[str, Decimal | str]) -> Position:
    """Rebuild a ``Position`` from a :data:`FULL_POSITION_STRUCT` value."""
    return Position(
        instrument_id=str(value["instrument_id"]),
        quantity=Decimal(str(value["quantity"])),
        entry_price=Decimal(str(value["entry_price"])),
        current_price=Decimal(str(value["current_price"])),
        unrealized_pnl=Decimal(str(value["unrealized_pnl"])),
        realized_pnl=Decimal(str(value["realized_pnl"])),
    )


class PortfolioSnapshotSpillCodec(RecordingCodec[PortfolioSnapshotRow]):
    """One row per periodic portfolio snapshot, positions nested."""

    @property
    def filename(self) -> str:
        return "portfolio_snapshots.parquet"

    @property
    def schema(self) -> pa.Schema:
        return PORTFOLIO_SNAPSHOT_ROW_SCHEMA

    def encode(self, rows: Sequence[PortfolioSnapshotRow]) -> pa.Table:
        return pa.table(
            {
                "timestamp": pa.array(
                    [ensure_utc(row.timestamp) for row in rows],
                    type=pa.timestamp("us", tz="UTC"),
                ),
                "portfolio_timestamp": pa.array(
                    [ensure_utc(row.portfolio.timestamp) for row in rows],
                    type=pa.timestamp("us", tz="UTC"),
                ),
                "cash": pa.array(
                    [decimal_for_arrow(row.portfolio.cash) for row in rows], type=ARROW_DECIMAL
                ),
                "account_id": pa.array(
                    [row.portfolio.account_id for row in rows], type=pa.string()
                ),
                "positions": pa.array(
                    [
                        [encode_position(p) for p in row.portfolio.positions.values()]
                        for row in rows
                    ],
                    type=pa.list_(FULL_POSITION_STRUCT),
                ),
            },
            schema=PORTFOLIO_SNAPSHOT_ROW_SCHEMA,
        )

    def decode(self, table: pa.Table) -> List[PortfolioSnapshotRow]:
        timestamps = table.column("timestamp").to_pylist()
        portfolio_timestamps = table.column("portfolio_timestamp").to_pylist()
        cashes = table.column("cash").to_pylist()
        account_ids = table.column("account_id").to_pylist()
        position_lists = table.column("positions").to_pylist()

        rows: List[PortfolioSnapshotRow] = []
        for timestamp, portfolio_timestamp, cash, account_id, positions in zip(
            timestamps, portfolio_timestamps, cashes, account_ids, position_lists, strict=False
        ):
            decoded = [decode_position(value) for value in positions]
            rows.append(
                PortfolioSnapshotRow(
                    timestamp=timestamp,
                    portfolio=Portfolio(
                        timestamp=portfolio_timestamp,
                        cash=Decimal(str(cash)),
                        positions={p.instrument_id: p for p in decoded},
                        account_id=account_id,
                    ),
                )
            )
        return rows

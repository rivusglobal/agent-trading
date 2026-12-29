"""The order released bars are delivered in: ``(end_ts, instrument_id, frequency)``."""

from __future__ import annotations

from datetime import datetime

from rivus.core.market_data.bar_stream.shared.bar_record import SealedBarRecord


def released_order(record: SealedBarRecord) -> tuple[datetime, str, str]:
    return (record.end_ts, record.instrument_id, record.frequency.value)

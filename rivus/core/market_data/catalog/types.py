"""Small value types and enums of ``rivus.core.market_data.catalog``."""

from __future__ import annotations

from enum import StrEnum


class IngestFrequency(StrEnum):
    HOUR_1 = "1h"
    HOUR_4 = "4h"
    DAY_1 = "1d"


class IngestMarkRefusal(StrEnum):
    NOT_BARE_CANONICAL_ID = "not_bare_canonical_id"
    NO_CATALOG_ROW = "no_catalog_row"
    FREQUENCY_NOT_ALLOWED = "frequency_not_allowed"
    NO_BASE_UNIT_CUTOVER = "no_base_unit_cutover"
    NO_CONTRACT_SIZE = "no_contract_size"
    NO_INGEST_MARK = "no_ingest_mark"

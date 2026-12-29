"""FMP earnings-call transcript ``PeriodFetchSource`` client.

Paid: requires ``FMP_API_KEY`` and raises :class:`CredentialsNotConfiguredError`
without it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pyarrow as pa
import requests

from rivus.adapters.fmp.constant import CLIENT_FMP_TRANSCRIPT, FMP_API_KEY_ENV
from rivus.adapters.local.http import (
    send_without_url_secrets,
    vendor_key,
)
from rivus.core.market_data.bars.ensure.vendor_text import redact_vendor_text
from rivus.core.market_data.bars.sources.period_fetch_source import (
    CachePeriod,
    PeriodFetchSource,
    PeriodGrain,
)
from rivus.core.market_data.fields.ingestion.errors import (
    CredentialsNotConfiguredError,
    FmpPayloadInvalidError,
)

_TRANSCRIPT_URL = "https://financialmodelingprep.com/stable/earning-call-transcript"
_HTTP_TIMEOUT_SECONDS = 20


def _require_field(entry: dict[str, Any], key: str, *, symbol: str) -> str | int | float:
    """Return ``entry[key]`` or raise: a missing required field must never become a guessed
    value that is then permanently cached as real.
    """
    if key not in entry or entry[key] is None:
        raise ValueError(
            f"FMP transcript entry for {symbol!r} is missing required field {key!r}: {entry!r}"
        )
    return entry[key]


_EMPTY_TABLE_SCHEMA = pa.schema(
    [
        ("symbol", pa.string()),
        ("fiscal_year", pa.int64()),
        ("fiscal_quarter", pa.int64()),
        ("call_date", pa.string()),
        ("availability_date", pa.string()),
        ("transcript_text", pa.string()),
    ]
)


@dataclass(frozen=True)
class FmpTranscriptClient(PeriodFetchSource):
    """`PeriodFetchSource` for FMP earnings-call transcripts.

    Periods are keyed by the call's publish date (when the text became readable), not the fiscal
    quarter it is about.
    """

    api_key: str = field(default_factory=lambda: _resolve_api_key(), repr=False)
    session: requests.Session = field(default_factory=requests.Session)
    source_id: str = CLIENT_FMP_TRANSCRIPT
    period_grain: PeriodGrain = PeriodGrain.QUARTER
    artifact_suffix: str = ".parquet"

    def __post_init__(self) -> None:
        object.__setattr__(self, "api_key", vendor_key(self.api_key))

    def fetch_period(self, symbol: str, period: CachePeriod) -> pa.Table:
        params: dict[str, str | int] = {
            "symbol": symbol,
            "year": period.year,
            "quarter": period.index,
            "apikey": self.api_key,
        }
        response = send_without_url_secrets(
            lambda: self.session.get(
                _TRANSCRIPT_URL,
                params=params,
                timeout=_HTTP_TIMEOUT_SECONDS,
                allow_redirects=False,
            )
        )
        if not (200 <= response.status_code < 300):
            raise ConnectionError(
                f"FMP earnings-call transcript request for {symbol!r} "
                f"{period.key!r} failed with HTTP {response.status_code}: "
                f"{redact_vendor_text(response.text)[:240]}"
            )
        payload = response.json()
        if not isinstance(payload, list):
            raise FmpPayloadInvalidError(
                redact_vendor_text(
                    f"FMP earnings-call transcript response for {symbol!r} "
                    f"{period.key!r} was not a list (got {type(payload).__name__}): "
                    f"{payload!r}"
                )[:500]
            )

        rows: list[dict[str, object]] = []
        for entry in payload:
            call_date = entry.get("date")
            if not call_date:
                continue
            fiscal_quarter_raw = str(_require_field(entry, "period", symbol=symbol)).lstrip("Qq")
            rows.append(
                {
                    "symbol": symbol,
                    "fiscal_year": int(_require_field(entry, "fiscalYear", symbol=symbol)),
                    "fiscal_quarter": int(fiscal_quarter_raw),
                    "call_date": call_date,
                    "availability_date": call_date,
                    "transcript_text": _require_field(entry, "content", symbol=symbol),
                }
            )

        return pa.Table.from_pylist(rows, schema=_EMPTY_TABLE_SCHEMA)

    def is_period_satisfied(self, symbol: str, period: CachePeriod, table: pa.Table) -> bool:
        # FMP's transcript endpoint is authoritative for a given
        # symbol/year/quarter -- an empty response is a confirmed-empty
        # result (no call transcript published for that quarter yet or
        # ever), not a partial fetch.
        return True


def _resolve_api_key() -> str:
    import os

    resolved = os.environ.get(FMP_API_KEY_ENV)
    if not resolved:
        raise CredentialsNotConfiguredError(vendor=CLIENT_FMP_TRANSCRIPT, env_var=FMP_API_KEY_ENV)
    return resolved

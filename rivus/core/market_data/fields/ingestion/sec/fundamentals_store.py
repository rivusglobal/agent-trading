"""Per-company Parquet store for SEC XBRL fundamental statement history.

Stores one atomic Parquet file per canonical instrument under
``<rivus_database_dir>/sec_fundamentals/<safe_instrument>.parquet``. Each row holds one
fiscal period (``annual``, ``quarterly``, or ``ttm``) with its ``fiscal_period_end``,
``filing_date``, UTC ``accepted_at`` (point-in-time availability), and the 17 company
fundamental fields stored as-filed. Verified SEC stock-split events are stored in the same
Parquet file's schema metadata so reads are atomic and point-in-time split adjustment never
uses a split before the filing that announced it was accepted.
"""

from __future__ import annotations

import io
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import (
    BaseModel,
    ConfigDict,
    StrictFloat,
    StrictInt,
    StrictStr,
    TypeAdapter,
    ValidationError,
)

from rivus.core.market_data.catalog.canonical import (
    canonical_field_instrument_id,
    canonical_us_equity_ticker,
)
from rivus.core.market_data.fields.ingestion.sec.types import (
    FUNDAMENTAL_FIELD_MAX_AGE_DAYS,
    FUNDAMENTAL_FIELD_NAMES,
    SEC_FUNDAMENTALS_DIRNAME,
    FundamentalPeriodType,
    SecCompanyMetadata,
    SecCoverShareObservation,
    SecFundamentalPeriod,
    SecFundamentalsBundle,
    SecFundamentalSnapshot,
    SecSplitEvent,
)
from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.market_data.paths import instrument_file_name

_SCHEMA_VERSION_KEY = b"rivus_sec_fundamentals_schema"
_SCHEMA_VERSION_VALUE = b"1"
_SPLIT_EVENTS_KEY = b"rivus_sec_split_events"
_COMPANY_METADATA_KEY = b"rivus_sec_company_metadata"
_COVER_SHARES_KEY = b"rivus_sec_cover_shares"

_PERIOD_SCHEMA = pa.schema(
    [
        pa.field("instrument_id", pa.string(), nullable=False),
        pa.field("period_type", pa.string(), nullable=False),
        pa.field("form", pa.string(), nullable=False),
        pa.field("fiscal_period_end", pa.date32(), nullable=False),
        pa.field("filing_date", pa.date32(), nullable=False),
        pa.field("accepted_at", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("split_basis_verified", pa.bool_(), nullable=False),
        *(pa.field(name, pa.float64(), nullable=True) for name in FUNDAMENTAL_FIELD_NAMES),
    ]
)

_DAYS_PER_YEAR_CAP = 366


def sec_fundamentals_dir(field_store_root: Path) -> Path:
    """Canonical directory beside ``fields/`` holding per-company SEC fundamental tables."""
    return field_store_root.parent / SEC_FUNDAMENTALS_DIRNAME


def canonical_sec_instrument_id(instrument_id: str) -> str:
    """Normalize a bare or prefixed US equity id (e.g. ``BRK.B`` -> ``BRK-B``)."""
    return canonical_us_equity_ticker(canonical_field_instrument_id(instrument_id))


def _require_utc(ts: datetime, label: str) -> datetime:
    if ts.tzinfo is None:
        raise ValueError(f"{label} must be tz-aware UTC, got naive {ts!r}")
    return ts.astimezone(timezone.utc)


def _float_or_none(value: float | int | None) -> float | None:
    if value is None:
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _encode_splits(splits: tuple[SecSplitEvent, ...]) -> bytes:
    payload = [
        {
            "split_accepted_at": event.split_accepted_at.astimezone(timezone.utc).isoformat(),
            "split_filing_date": event.split_filing_date.isoformat(),
            "ratio": event.ratio,
        }
        for event in sorted(splits, key=lambda item: item.split_accepted_at)
    ]
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _decode_splits(metadata: Mapping[bytes, bytes] | None) -> tuple[SecSplitEvent, ...]:
    if not metadata or _SPLIT_EVENTS_KEY not in metadata:
        return ()
    raw = json.loads(metadata[_SPLIT_EVENTS_KEY].decode("utf-8"))
    return tuple(
        SecSplitEvent(
            split_accepted_at=datetime.fromisoformat(item["split_accepted_at"]).astimezone(
                timezone.utc
            ),
            split_filing_date=date.fromisoformat(item["split_filing_date"]),
            ratio=float(item["ratio"]),
        )
        for item in raw
    )


def _encode_company_metadata(company_metadata: SecCompanyMetadata | None) -> bytes | None:
    if company_metadata is None or (
        company_metadata.sic is None and company_metadata.sic_description is None
    ):
        return None
    payload = {
        "sic": company_metadata.sic,
        "sic_description": company_metadata.sic_description,
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _decode_company_metadata(metadata: Mapping[bytes, bytes] | None) -> SecCompanyMetadata | None:
    if not metadata or _COMPANY_METADATA_KEY not in metadata:
        return None
    raw = json.loads(metadata[_COMPANY_METADATA_KEY].decode("utf-8"))
    sic = raw.get("sic")
    sic_desc = raw.get("sic_description")
    if sic is None and sic_desc is None:
        return None
    return SecCompanyMetadata(
        sic=None if sic is None else str(sic),
        sic_description=None if sic_desc is None else str(sic_desc),
    )


def _encode_cover_shares(cover_shares: tuple[SecCoverShareObservation, ...]) -> bytes | None:
    if not cover_shares:
        return None
    payload = [
        {
            "as_of_date": obs.as_of_date.isoformat(),
            "filing_date": obs.filing_date.isoformat(),
            "accepted_at": obs.accepted_at.astimezone(timezone.utc).isoformat(),
            "shares": obs.shares,
        }
        for obs in sorted(
            cover_shares, key=lambda item: (item.as_of_date, item.filing_date, item.accepted_at)
        )
    ]
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


class _CoverShareMetadataItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    as_of_date: StrictStr
    filing_date: StrictStr
    accepted_at: StrictStr
    shares: StrictInt | StrictFloat


_COVER_SHARES_ADAPTER: TypeAdapter[tuple[_CoverShareMetadataItem, ...]] = TypeAdapter(
    tuple[_CoverShareMetadataItem, ...]
)


def _decode_cover_shares(
    metadata: Mapping[bytes, bytes] | None,
) -> tuple[SecCoverShareObservation, ...]:
    if not metadata or _COVER_SHARES_KEY not in metadata:
        return ()
    raw = json.loads(metadata[_COVER_SHARES_KEY].decode("utf-8"))
    try:
        items = _COVER_SHARES_ADAPTER.validate_python(raw)
    except ValidationError as exc:
        raise TypeError(
            "cover_shares metadata must decode to a JSON list of objects with numeric shares"
        ) from exc
    return tuple(
        SecCoverShareObservation(
            as_of_date=date.fromisoformat(item.as_of_date),
            filing_date=date.fromisoformat(item.filing_date),
            accepted_at=_require_utc(
                datetime.fromisoformat(item.accepted_at), "cover_shares.accepted_at"
            ),
            shares=float(item.shares),
        )
        for item in items
    )


def _split_multiplier_for_period(
    period: SecFundamentalPeriod,
    splits: tuple[SecSplitEvent, ...],
    as_of: datetime,
) -> float:
    """Cumulative share-count multiplier bringing ``period`` onto the share basis at ``as_of``.

    Only splits whose first post-split SEC filing was accepted after ``period.accepted_at`` and
    on/before ``as_of`` are applied, preserving strict point-in-time semantics.
    """
    factor = 1.0
    for event in splits:
        if period.accepted_at < event.split_accepted_at <= as_of:
            factor *= event.ratio
    return factor


def apply_pit_split_adjustment(
    period: SecFundamentalPeriod,
    splits: tuple[SecSplitEvent, ...],
    as_of: datetime,
) -> SecFundamentalPeriod:
    """Return ``period`` with share-basis fields adjusted onto the basis knowable at ``as_of``.

    If ``period.split_basis_verified`` is False, per-share and share-count fields are cleared
    (``None``) so an unverified split discontinuity can never produce a false trend or check.
    """
    if not period.split_basis_verified:
        return replace(
            period,
            split_factor=1.0,
            diluted_eps=None,
            diluted_shares=None,
            dividends_per_share=None,
        )
    factor = _split_multiplier_for_period(period, splits, as_of)
    if math.isclose(factor, 1.0, rel_tol=1e-9):
        return replace(period, split_factor=1.0)
    return replace(
        period,
        split_factor=factor,
        diluted_eps=None if period.diluted_eps is None else period.diluted_eps / factor,
        diluted_shares=None if period.diluted_shares is None else period.diluted_shares * factor,
        dividends_per_share=(
            None if period.dividends_per_share is None else period.dividends_per_share / factor
        ),
    )


def _table_from_periods(
    periods: Iterable[SecFundamentalPeriod],
    splits: tuple[SecSplitEvent, ...],
    company_metadata: SecCompanyMetadata | None = None,
    cover_shares: tuple[SecCoverShareObservation, ...] = (),
) -> pa.Table:
    ordered = sorted(
        periods,
        key=lambda p: (p.period_type.value, p.fiscal_period_end, p.accepted_at),
    )
    for p in ordered:
        if not math.isclose(p.split_factor, 1.0, rel_tol=1e-9):
            raise ValueError(
                "SecFundamentalsStore persists as-filed periods only (split_factor=1.0), "
                f"got split_factor={p.split_factor} for {p.instrument_id} {p.fiscal_period_end}"
            )
    columns: dict[str, list[object]] = {
        "instrument_id": [p.instrument_id for p in ordered],
        "period_type": [p.period_type.value for p in ordered],
        "form": [p.form for p in ordered],
        "fiscal_period_end": [p.fiscal_period_end for p in ordered],
        "filing_date": [p.filing_date for p in ordered],
        "accepted_at": [p.accepted_at.astimezone(timezone.utc) for p in ordered],
        "split_basis_verified": [p.split_basis_verified for p in ordered],
    }
    for name in FUNDAMENTAL_FIELD_NAMES:
        columns[name] = [getattr(p, name) for p in ordered]
    schema_meta: dict[bytes, bytes] = {
        _SCHEMA_VERSION_KEY: _SCHEMA_VERSION_VALUE,
        _SPLIT_EVENTS_KEY: _encode_splits(splits),
    }
    encoded_meta = _encode_company_metadata(company_metadata)
    if encoded_meta is not None:
        schema_meta[_COMPANY_METADATA_KEY] = encoded_meta
    encoded_covers = _encode_cover_shares(cover_shares)
    if encoded_covers is not None:
        schema_meta[_COVER_SHARES_KEY] = encoded_covers
    schema = _PERIOD_SCHEMA.with_metadata(schema_meta)
    return pa.table(columns, schema=schema)


def _periods_from_table(table: pa.Table) -> tuple[SecFundamentalPeriod, ...]:
    version = (table.schema.metadata or {}).get(_SCHEMA_VERSION_KEY)
    if version != _SCHEMA_VERSION_VALUE:
        raise ValueError(f"Unsupported SEC fundamentals Parquet schema version: {version!r}")
    accepted_type = table.schema.field("accepted_at").type
    if not pa.types.is_timestamp(accepted_type) or accepted_type.tz is None:
        raise TypeError(
            f"Expected tz-aware timestamp column for accepted_at, got {accepted_type!r}"
        )
    rows = table.to_pylist()
    out: list[SecFundamentalPeriod] = []
    for row in rows:
        accepted: datetime = row["accepted_at"]
        out.append(
            SecFundamentalPeriod(
                instrument_id=str(row["instrument_id"]),
                period_type=FundamentalPeriodType(str(row["period_type"])),
                form=str(row["form"]),
                fiscal_period_end=row["fiscal_period_end"],
                filing_date=row["filing_date"],
                accepted_at=accepted.astimezone(timezone.utc),
                split_basis_verified=bool(row["split_basis_verified"]),
                split_factor=1.0,
                revenue=_float_or_none(row["revenue"]),
                operating_profit=_float_or_none(row["operating_profit"]),
                net_profit=_float_or_none(row["net_profit"]),
                diluted_eps=_float_or_none(row["diluted_eps"]),
                diluted_shares=_float_or_none(row["diluted_shares"]),
                interest_cost=_float_or_none(row["interest_cost"]),
                operating_cash_flow=_float_or_none(row["operating_cash_flow"]),
                capital_spending=_float_or_none(row["capital_spending"]),
                current_assets=_float_or_none(row["current_assets"]),
                total_assets=_float_or_none(row["total_assets"]),
                current_liabilities=_float_or_none(row["current_liabilities"]),
                total_liabilities=_float_or_none(row["total_liabilities"]),
                short_term_debt=_float_or_none(row["short_term_debt"]),
                long_term_debt=_float_or_none(row["long_term_debt"]),
                cash_and_short_term_investments=_float_or_none(
                    row["cash_and_short_term_investments"]
                ),
                equity=_float_or_none(row["equity"]),
                dividends_per_share=_float_or_none(row["dividends_per_share"]),
            )
        )
    return tuple(out)


def _select_periods(
    raw: tuple[tuple[SecFundamentalPeriod, ...], tuple[SecSplitEvent, ...]],
    *,
    period_type: FundamentalPeriodType | None,
    as_of: datetime | None,
    max_years: int | None,
    split_adjusted: bool,
) -> tuple[SecFundamentalPeriod, ...]:
    periods, splits = raw
    if not periods:
        return ()
    cutoff = (
        _require_utc(as_of, "as_of") if as_of is not None else max(p.accepted_at for p in periods)
    )
    latest_visible: dict[tuple[FundamentalPeriodType, date], SecFundamentalPeriod] = {}
    for p in periods:
        if p.accepted_at > cutoff:
            continue
        if period_type is not None and p.period_type is not period_type:
            continue
        key = (p.period_type, p.fiscal_period_end)
        prev = latest_visible.get(key)
        if prev is None or p.accepted_at >= prev.accepted_at:
            latest_visible[key] = p
    if not latest_visible:
        return ()
    visible = sorted(
        latest_visible.values(),
        key=lambda p: (p.fiscal_period_end, p.accepted_at),
    )
    if max_years is not None:
        if max_years <= 0:
            raise ValueError(f"max_years must be positive, got {max_years}")
        latest_end = visible[-1].fiscal_period_end
        floor = latest_end - timedelta(days=max_years * _DAYS_PER_YEAR_CAP)
        visible = [p for p in visible if p.fiscal_period_end > floor]
    if not split_adjusted:
        return tuple(visible)
    return tuple(apply_pit_split_adjustment(p, splits, cutoff) for p in visible)


def select_fundamental_periods(
    bundle: SecFundamentalsBundle,
    *,
    period_type: FundamentalPeriodType | None = None,
    as_of: datetime | None = None,
    max_years: int | None = None,
    split_adjusted: bool = True,
) -> tuple[SecFundamentalPeriod, ...]:
    """Filter ``bundle.periods`` strictly PIT at ``as_of``, oldest period_end first."""
    return _select_periods(
        (bundle.periods, bundle.splits),
        period_type=period_type,
        as_of=as_of,
        max_years=max_years,
        split_adjusted=split_adjusted,
    )


def build_fundamental_snapshot(
    bundle: SecFundamentalsBundle,
    *,
    as_of: datetime | None = None,
    max_age_days: int = FUNDAMENTAL_FIELD_MAX_AGE_DAYS,
    split_adjusted: bool = True,
) -> SecFundamentalSnapshot | None:
    """Build the latest trusted TTM + balance-sheet snapshot as of ``as_of`` from ``bundle``."""
    if max_age_days < 0:
        raise ValueError(f"max_age_days must be >= 0, got {max_age_days}")
    if not bundle.periods:
        return None
    cutoff = (
        _require_utc(as_of, "as_of")
        if as_of is not None
        else max(p.accepted_at for p in bundle.periods)
    )
    ttm_periods = _select_periods(
        (bundle.periods, bundle.splits),
        period_type=FundamentalPeriodType.TTM,
        as_of=cutoff,
        max_years=None,
        split_adjusted=split_adjusted,
    )
    if not ttm_periods:
        return None
    latest = ttm_periods[-1]
    min_period_end = latest.fiscal_period_end - timedelta(days=max_age_days)
    resolved_values: dict[str, float | None] = {}
    field_period_ends: dict[str, date] = {}
    for field_name in FUNDAMENTAL_FIELD_NAMES:
        chosen_val: float | None = None
        chosen_end: date | None = None
        for candidate in reversed(ttm_periods):
            if candidate.fiscal_period_end < min_period_end:
                break
            val = getattr(candidate, field_name)
            if val is not None:
                chosen_val = val
                chosen_end = candidate.fiscal_period_end
                break
        resolved_values[field_name] = chosen_val
        if chosen_end is not None:
            field_period_ends[field_name] = chosen_end
    merged = replace(
        latest,
        revenue=resolved_values["revenue"],
        operating_profit=resolved_values["operating_profit"],
        net_profit=resolved_values["net_profit"],
        diluted_eps=resolved_values["diluted_eps"],
        diluted_shares=resolved_values["diluted_shares"],
        interest_cost=resolved_values["interest_cost"],
        operating_cash_flow=resolved_values["operating_cash_flow"],
        capital_spending=resolved_values["capital_spending"],
        current_assets=resolved_values["current_assets"],
        total_assets=resolved_values["total_assets"],
        current_liabilities=resolved_values["current_liabilities"],
        total_liabilities=resolved_values["total_liabilities"],
        short_term_debt=resolved_values["short_term_debt"],
        long_term_debt=resolved_values["long_term_debt"],
        cash_and_short_term_investments=resolved_values["cash_and_short_term_investments"],
        equity=resolved_values["equity"],
        dividends_per_share=resolved_values["dividends_per_share"],
    )
    return SecFundamentalSnapshot(
        instrument_id=latest.instrument_id,
        as_of=cutoff,
        fiscal_period_end=latest.fiscal_period_end,
        filing_date=latest.filing_date,
        accepted_at=latest.accepted_at,
        form=latest.form,
        period=merged,
        field_period_ends=field_period_ends,
        company_metadata=bundle.company_metadata,
    )


def select_cover_shares(
    bundle: SecFundamentalsBundle,
    *,
    as_of: datetime | None = None,
    split_adjusted: bool = True,
) -> tuple[SecCoverShareObservation, ...]:
    """Filter ``bundle.cover_shares`` strictly PIT at ``as_of``, oldest ``as_of_date`` first."""
    if not bundle.cover_shares:
        return ()
    cutoff = (
        _require_utc(as_of, "as_of")
        if as_of is not None
        else max(
            [obs.accepted_at for obs in bundle.cover_shares]
            + [p.accepted_at for p in bundle.periods]
        )
    )
    visible = sorted(
        (obs for obs in bundle.cover_shares if obs.accepted_at <= cutoff),
        key=lambda obs: (obs.as_of_date, obs.filing_date, obs.accepted_at),
    )
    if not split_adjusted or not bundle.splits:
        return tuple(visible)
    adjusted: list[SecCoverShareObservation] = []
    for obs in visible:
        factor = 1.0
        for event in bundle.splits:
            if obs.accepted_at < event.split_accepted_at <= cutoff:
                factor *= event.ratio
        adjusted.append(
            obs
            if math.isclose(factor, 1.0, rel_tol=1e-9)
            else replace(obs, shares=obs.shares * factor)
        )
    return tuple(adjusted)


class SecFundamentalsStore:
    """Atomic per-company Parquet store for SEC XBRL fundamental periods and splits."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    @property
    def root(self) -> Path:
        return self._root

    def path_for(self, instrument_id: str) -> Path:
        canonical = canonical_sec_instrument_id(instrument_id)
        return self._root / f"{instrument_file_name(canonical)}.parquet"

    def exists(self, instrument_id: str) -> bool:
        return self.path_for(instrument_id).is_file()

    def write(
        self,
        instrument_id: str,
        periods: Iterable[SecFundamentalPeriod],
        splits: Iterable[SecSplitEvent] = (),
        *,
        metadata: SecCompanyMetadata | None = None,
        cover_shares: Iterable[SecCoverShareObservation] = (),
    ) -> Path:
        """Atomically persist all periods, split events, issuer metadata, and cover shares."""
        table = _table_from_periods(periods, tuple(splits), metadata, tuple(cover_shares))
        buf = io.BytesIO()
        pq.write_table(table, buf, compression="snappy")
        path = self.path_for(instrument_id)
        require_local_file_io().atomic_write_bytes(path, buf.getvalue())
        return path

    def read_metadata(self, instrument_id: str) -> SecCompanyMetadata | None:
        """Read stored SEC issuer metadata (SIC code and description), if present."""
        path = self.path_for(instrument_id)
        if not path.is_file():
            return None
        file_port = require_local_file_io()
        raw = file_port.read_bytes(path)
        schema = pq.read_schema(io.BytesIO(raw))
        return _decode_company_metadata(schema.metadata)

    def _read_raw_with_metadata(
        self, instrument_id: str
    ) -> tuple[
        tuple[SecFundamentalPeriod, ...],
        tuple[SecSplitEvent, ...],
        SecCompanyMetadata | None,
        tuple[SecCoverShareObservation, ...],
    ]:
        path = self.path_for(instrument_id)
        if not path.is_file():
            return (), (), None, ()
        file_port = require_local_file_io()
        raw = file_port.read_bytes(path)
        table = pq.read_table(io.BytesIO(raw))
        meta = table.schema.metadata
        return (
            _periods_from_table(table),
            _decode_splits(meta),
            _decode_company_metadata(meta),
            _decode_cover_shares(meta),
        )

    def read_bundle(self, instrument_id: str) -> SecFundamentalsBundle:
        """Read periods, splits, issuer metadata, and cover shares in one Parquet read."""
        periods, splits, company_metadata, cover_shares = self._read_raw_with_metadata(
            instrument_id
        )
        return SecFundamentalsBundle(
            periods=periods,
            splits=splits,
            company_metadata=company_metadata,
            cover_shares=cover_shares,
        )

    def read_raw(
        self, instrument_id: str
    ) -> tuple[tuple[SecFundamentalPeriod, ...], tuple[SecSplitEvent, ...]]:
        """Read as-filed periods and verified splits for ``instrument_id``."""
        periods, splits, _, _ = self._read_raw_with_metadata(instrument_id)
        return periods, splits

    def read_periods(
        self,
        instrument_id: str,
        *,
        period_type: FundamentalPeriodType | None = None,
        as_of: datetime | None = None,
        max_years: int | None = None,
        split_adjusted: bool = True,
    ) -> tuple[SecFundamentalPeriod, ...]:
        """Read periods for ``instrument_id`` visible at ``as_of``, oldest period_end first.

        When a fiscal period has both an original filing row and a later comparative-column
        backfill revision row visible at ``as_of``, only the latest visible revision per
        ``(period_type, fiscal_period_end)`` is returned.

        When ``split_adjusted`` is True (default), per-share and share-count fields are put
        onto the share basis knowable at ``as_of`` (or at the latest stored filing when
        ``as_of`` is ``None``). No period or split with ``accepted_at > as_of`` is ever used.
        """
        return _select_periods(
            self.read_raw(instrument_id),
            period_type=period_type,
            as_of=as_of,
            max_years=max_years,
            split_adjusted=split_adjusted,
        )

    def latest_snapshot(
        self,
        instrument_id: str,
        *,
        as_of: datetime | None = None,
        max_age_days: int = FUNDAMENTAL_FIELD_MAX_AGE_DAYS,
        split_adjusted: bool = True,
    ) -> SecFundamentalSnapshot | None:
        """Latest trusted TTM + balance-sheet snapshot as of ``as_of`` with per-field max age.

        Every field is taken from the latest visible TTM period that reports it, ONLY when
        that period's ``fiscal_period_end`` is within ``max_age_days`` of the latest filing's
        ``fiscal_period_end`` (preventing stopped tags such as AAPL's 2023 interest expense
        from silently carrying forward as current). Each present field records its true
        ``fiscal_period_end`` in ``field_period_ends``.
        """
        return build_fundamental_snapshot(
            self.read_bundle(instrument_id),
            as_of=as_of,
            max_age_days=max_age_days,
            split_adjusted=split_adjusted,
        )

"""OKX swap/spot availability discovery (crypto, commodity, tokenized equity)."""

from __future__ import annotations

import datetime as dt
import logging
from typing import TYPE_CHECKING, Final

import requests

from rivus.adapters.okx.catalog_seed import CURATED_OKX_COINS, okx_catalog_symbol
from rivus.core.market_data.catalog.schema import AssetClass, AvailabilityStatus
from rivus.core.market_data.discovery_base import FrequencyPlan, InstrumentSpec, ProviderPlan
from rivus.core.market_data.discovery_constants import CredentialsStatus

PROVIDER: Final = "okx"

if TYPE_CHECKING:
    from rivus.core.market_data.bars.fetch_source import BarFetchSource

logger = logging.getLogger(__name__)

_OKX_INSTRUMENTS_URL = "https://www.okx.com/api/v5/public/instruments"
_OKX_TIMEOUT_SECONDS = 30

# OKX's own instrument category field: "3" = equity, "4" = commodity. Read
# straight off the instrument object rather than inferred from the symbol.
_INST_CATEGORY_EQUITY = "3"
_INST_CATEGORY_COMMODITY = "4"

_FREQUENCY_PLANS: tuple[FrequencyPlan, ...] = tuple(
    FrequencyPlan(
        frequency=frequency,
        static_status=AvailabilityStatus.FETCHABLE,
        probe_status=AvailabilityStatus.FETCHABLE,
        notes="OKX history-candles serves multi-year history; no credentials required.",
    )
    for frequency in ("1m", "5m", "15m", "1h", "4h", "1d")
)


def curated_instruments() -> tuple[InstrumentSpec, ...]:
    """The 22 OKX perp coins tracked by the Rivus instrument catalog."""
    return tuple(
        InstrumentSpec(
            instrument_id=f"okx_perp:{coin}-USDT-SWAP",
            symbol=coin,
            asset_class=AssetClass.CRYPTO_PERP,
            hint_start=hint_start,
        )
        for coin, hint_start in CURATED_OKX_COINS
    )


def full_universe_instruments() -> tuple[InstrumentSpec, ...]:
    """All live USDT-margined perpetual swaps listed on OKX (public API)."""
    response = requests.get(
        _OKX_INSTRUMENTS_URL,
        params={"instType": "SWAP"},
        timeout=_OKX_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    payload = response.json()
    if payload["code"] != "0":
        raise RuntimeError(f"OKX instruments API error: {payload['code']} {payload['msg']}")
    hint_by_coin = dict(CURATED_OKX_COINS)
    instruments: list[InstrumentSpec] = []
    for row in payload["data"]:
        if row["state"] != "live" or row["settleCcy"] != "USDT":
            continue
        inst_id = str(row["instId"])  # e.g. BTC-USDT-SWAP
        coin = inst_id.split("-", 1)[0]
        instruments.append(
            InstrumentSpec(
                instrument_id=f"okx_perp:{inst_id}",
                symbol=okx_catalog_symbol(coin),
                asset_class=AssetClass.CRYPTO_PERP,
                hint_start=hint_by_coin.get(coin, "2021-01-01"),
            )
        )
    logger.info("okx_universe_loaded", extra={"instrument_count": len(instruments)})
    if not instruments:
        raise RuntimeError("OKX instruments API returned zero live USDT swaps")
    return tuple(sorted(instruments, key=lambda spec: spec.instrument_id))


def _fetch_instruments(inst_type: str) -> list[dict[str, str]]:
    """Return OKX's live public instrument rows for one instrument type."""
    response = requests.get(
        _OKX_INSTRUMENTS_URL,
        params={"instType": inst_type},
        timeout=_OKX_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    payload = response.json()
    if payload["code"] != "0":
        raise RuntimeError(f"OKX instruments API error: {payload['code']} {payload['msg']}")
    return [row for row in payload["data"] if row["state"] == "live"]


def _list_date(row: dict[str, str]) -> str:
    """Return the instrument's OKX listing date (its ``listTime``, UTC)."""
    listed = dt.datetime.fromtimestamp(int(row["listTime"]) / 1000, tz=dt.UTC)
    return listed.date().isoformat()


def full_universe_commodity_instruments() -> tuple[InstrumentSpec, ...]:
    """All live OKX commodity perpetual swaps (instCategory 4, public API)."""
    instruments = tuple(
        InstrumentSpec(
            instrument_id=f"okx_perp:{row['instId']}",
            symbol=okx_catalog_symbol(str(row["instId"]).split("-", 1)[0]),
            asset_class=AssetClass.COMMODITY_PERP,
            hint_start=_list_date(row),
        )
        for row in _fetch_instruments("SWAP")
        if row["instCategory"] == _INST_CATEGORY_COMMODITY
    )
    logger.info("okx_commodity_universe_loaded", extra={"instrument_count": len(instruments)})
    if not instruments:
        raise RuntimeError("OKX instruments API returned zero live commodity swaps")
    return tuple(sorted(instruments, key=lambda spec: spec.instrument_id))


def full_universe_equity_instruments() -> tuple[InstrumentSpec, ...]:
    """All live OKX tokenized stocks and stock perpetual swaps (instCategory 3)."""
    instruments: list[InstrumentSpec] = []
    for inst_type, prefix in (("SPOT", "okx_spot"), ("SWAP", "okx_perp")):
        instruments.extend(
            InstrumentSpec(
                instrument_id=f"{prefix}:{row['instId']}",
                symbol=okx_catalog_symbol(str(row["instId"]).split("-", 1)[0]),
                asset_class=AssetClass.TOKENIZED_EQUITY,
                hint_start=_list_date(row),
            )
            for row in _fetch_instruments(inst_type)
            if row["instCategory"] == _INST_CATEGORY_EQUITY
        )
    logger.info("okx_equity_universe_loaded", extra={"instrument_count": len(instruments)})
    if not instruments:
        raise RuntimeError("OKX instruments API returned zero live equity instruments")
    return tuple(sorted(instruments, key=lambda spec: spec.instrument_id))


def build_plan(
    instruments: tuple[InstrumentSpec, ...],
    source: BarFetchSource | None,
    asset_class: AssetClass,
) -> ProviderPlan:
    """Build the OKX provider plan over instruments of one asset class (source None: no API)."""
    mixed = sorted({spec.asset_class.value for spec in instruments} - {asset_class.value})
    if mixed:
        raise ValueError(
            f"OKX plan for asset_class={asset_class.value} got instruments of "
            f"other classes: {mixed}"
        )
    return ProviderPlan(
        provider=PROVIDER,
        asset_class=asset_class,
        credentials_status=CredentialsStatus.NOT_REQUIRED,
        credential_env_vars=(),
        instruments=instruments,
        frequency_plans=_FREQUENCY_PLANS,
        source=source,
        notes="Public candles API; warm 15m/1h research cache exists for curated coins.",
    )

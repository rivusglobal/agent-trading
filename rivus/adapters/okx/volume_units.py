"""OKX contract-size tables and the stored-bar / trade-print base-unit conversions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, Overflow, Underflow
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.market_data.bars.volume_units import BarVolumeUnitError, VolumeReferenceColumns
from rivus.core.market_data.constant import BASE_UNIT_CUTOVER_BY_SYMBOL, FIRST_BASE_UNIT_BAR

OKX_INST_TYPE_SPOT: Final[str] = "SPOT"
OKX_INST_TYPE_SWAP: Final[str] = "SWAP"
OKX_INST_TYPE_FUTURES: Final[str] = "FUTURES"
# Instrument prefix to OKX ``instType``.
OKX_NATIVE_INSTRUMENT_TYPES: Final[tuple[tuple[str, str], ...]] = (
    ("okx_spot", OKX_INST_TYPE_SPOT),
    ("okx_perp", OKX_INST_TYPE_SWAP),
    ("okx_futures", OKX_INST_TYPE_FUTURES),
)
INSTRUMENT_PREFIX_MAP: Final[dict[str, str]] = dict(OKX_NATIVE_INSTRUMENT_TYPES)
INST_TYPE_SPOT: Final[str] = OKX_INST_TYPE_SPOT

# OKX USDT-margined SWAP contract size (``ctVal``, base coin per contract) for EXACTLY the coins in
# BASE_UNIT_CUTOVER_BY_SYMBOL. Source: OKX public ``GET /api/v5/public/instruments?instType=SWAP``
# (``ctVal`` of ``<COIN>-USDT-SWAP``). The table is keyed
# by bare coin, so ``okx_futures`` (dated) instruments reuse the SWAP value: UNVERIFIED against
# ``instType=FUTURES``.
# Caveat: this is the CURRENT ctVal; OKX could in principle have changed one since 2021.
# Applied by ``bar_normalizer.okx_base_unit_volumes`` to bars stamped before the symbol's cutover.
OKX_CONTRACT_SIZE_BY_SYMBOL: Final[dict[str, float]] = {
    "AAVE": 0.1, "ADA": 100.0, "ANTHROPIC": 1.0, "ATOM": 1.0, "AVAX": 1.0, "BCH": 0.1, "BTC": 0.01,
    "COMP": 0.1, "DOGE": 1000.0, "DOT": 1.0, "ETC": 10.0, "ETH": 0.1, "LINK": 1.0,
    "LTC": 1.0, "MSFT": 1.0, "NVDA": 1.0, "OPENAI": 1.0, "SHIB": 1_000_000.0, "SOL": 1.0,
    "SPCX": 1.0, "UNI": 1.0, "XRP": 100.0,
    "BNB": 0.01, "PEPE": 10_000_000.0, "SUI": 1.0, "TIA": 1.0, "POL": 10.0,
    "1INCH": 1.0, "AGLD": 1.0, "ALGO": 10.0, "APE": 0.1, "API3": 1.0, "APT": 1.0,
    "AXS": 0.1, "BAND": 1.0, "BAT": 10.0, "BICO": 1.0, "CELO": 1.0, "CFX": 10.0,
    "CHZ": 10.0, "CRO": 10.0, "CRV": 1.0, "DYDX": 1.0,
    "ARB": 10.0, "OP": 1.0, "WIF": 1.0,
    "AXIS": 10.0, "BTW": 1.0, "BYD": 1.0, "CT": 10.0, "DNA": 10.0,
    "GIGADEV": 1.0, "H100": 1.0, "JCT": 1000.0, "NIO": 1.0, "QUANT": 0.01, "STRN": 10.0,
    "AAOI": 1.0, "AMAT": 1.0, "ARM": 1.0, "AVGO": 1.0, "BE": 1.0, "BMNR": 1.0,
    "CBRS": 1.0, "COHR": 1.0, "COST": 1.0, "CRWD": 1.0, "CRWV": 1.0, "CSCO": 1.0,
    "DELL": 1.0, "DRAM": 1.0, "GEV": 1.0, "GLW": 1.0, "GME": 1.0, "HIMS": 1.0,
    "IBM": 1.0, "INFQ": 1.0, "IWM": 1.0, "LITE": 1.0, "LLY": 1.0, "MRVL": 1.0,
    "NBIS": 1.0, "NOK": 1.0, "QCOM": 1.0, "RKLB": 1.0, "SHLD": 1.0, "SOXL": 1.0,
    "URNM": 1.0, "USAR": 1.0, "USO": 1.0, "VRT": 1.0, "WDC": 1.0, "XLE": 1.0,
    "AMDL": 1.0, "ANDD": 1.0, "ANUU": 1.0, "BITO": 1.0, "BWET": 1.0, "CATERPILLAR": 1.0,
    "DAMD": 1.0, "EIDO": 1.0, "EWZS": 1.0, "HANMI": 1.0, "KBLAMINATES": 1.0, "KSTR": 1.0,
    "KUAISHOU": 1.0, "LENOVO": 1.0, "LGELECTRONICS": 1.0, "MEITUAN": 1.0, "MSTU": 1.0,
    "MURATA": 1.0, "NAVER": 1.0, "NVD": 1.0, "OURA": 1.0, "SSPC": 1.0, "TENCENT": 1.0, "VT": 1.0,
    "WUXIBIO": 1.0,
    "ABBV": 1.0, "ACN": 1.0, "ADI": 1.0, "AGPU": 1.0, "AMGN": 1.0, "BAC": 1.0, "BIDU": 1.0,
    "BILI": 1.0, "CEG": 1.0, "CRML": 1.0, "CVNA": 1.0, "CYPH": 1.0, "DIS": 1.0, "DJT": 1.0,
    "EQT": 1.0, "FLEX": 1.0, "GE": 1.0, "GILD": 1.0, "GS": 1.0, "GTLB": 1.0, "HUT": 1.0,
    "IBIT": 1.0, "IBKR": 1.0, "ILMN": 1.0, "INTU": 1.0, "JD": 1.0, "JPM": 1.0, "KWEB": 1.0,
    "LI": 1.0, "MCD": 1.0, "MDB": 1.0, "MELI": 1.0, "MP": 1.0, "MPWR": 1.0, "NKE": 1.0,
    "NVO": 1.0, "OKLO": 1.0, "OXY": 1.0, "PANW": 1.0, "PDD": 1.0, "PEP": 1.0, "PFE": 1.0,
    "RUM": 1.0, "SECZ": 1.0, "SMR": 1.0, "SNPS": 1.0, "SOFI": 1.0, "SOXX": 1.0, "TEAM": 1.0,
    "TEM": 1.0, "TLT": 1.0, "TWST": 1.0, "TXN": 1.0, "UMC": 1.0, "V": 1.0, "VICR": 1.0,
    "VST": 1.0, "XLF": 1.0, "XLV": 1.0,
    "AAPL": 1.0, "ADBE": 1.0, "AEHR": 1.0, "ALAB": 1.0, "AMC": 1.0, "AMD": 1.0, "AMZN": 1.0,
    "APLD": 1.0, "APP": 1.0, "ASML": 1.0, "ASTS": 1.0, "AXTI": 1.0, "BB": 1.0, "BOT": 1.0,
    "BRKB": 1.0, "BSP": 1.0, "BX": 1.0, "CGNX": 1.0, "CIEN": 1.0, "COIN": 1.0, "CRCL": 1.0,
    "CRDO": 1.0, "CRM": 1.0, "CSOPSAMSUNG2L": 1.0, "CSOPSKHYNIX2L": 1.0, "CXMT": 1.0, "DDOG": 1.0,
    "DKNG": 1.0, "EWJ": 1.0, "EWT": 1.0, "EWY": 1.0, "EWZ": 1.0, "FLNC": 1.0, "FLY": 1.0,
    "FWDI": 1.0, "GOOGL": 1.0, "GPRO": 1.0, "HOOD": 1.0, "HPE": 1.0, "HYUNDAI": 1.0, "INTC": 1.0,
    "INTW": 1.0, "IONQ": 1.0, "IREN": 1.0, "ISRG": 1.0, "JNJ": 1.0, "JP225": 1.0, "KIOXIA": 1.0,
    "KLAC": 1.0, "KO": 1.0, "KORU": 1.0, "KR200": 1.0, "LRCX": 1.0, "LUNR": 1.0, "LYTE": 1.0,
    "MARA": 1.0, "META": 1.0, "MINIMAX": 1.0, "MOONSHOT": 1.0, "MRK": 1.0, "MRNA": 1.0,
    "MSTR": 1.0, "MU": 1.0, "MUU": 1.0, "MVLL": 1.0, "NET": 1.0, "NFLX": 1.0, "NOW": 1.0,
    "NVDL": 1.0, "OKTA": 1.0, "ON": 1.0, "ONDS": 1.0, "ORCL": 1.0, "OSCR": 1.0, "OUST": 1.0,
    "PENG": 1.0, "PLTR": 1.0, "POET": 1.0, "POPMART": 1.0, "PURR": 1.0, "PYPL": 1.0, "QNT": 1.0,
    "QQQ": 1.0, "RAM": 1.0, "RDDT": 1.0, "RDW": 1.0, "RIOT": 1.0, "RIVN": 1.0, "ROK": 1.0,
    "SAMSUNG": 1.0, "SHAZ": 1.0, "SHEIN": 1.0, "SHOP": 1.0, "SIMO": 1.0, "SKDD": 1.0, "SKHY": 1.0,
    "SKHYNIX": 1.0, "SKUU": 1.0, "SMCI": 1.0, "SMH": 1.0, "SNDK": 1.0, "SNOW": 1.0, "SNXX": 1.0,
    "SOFTBANK": 1.0, "SONY": 1.0, "SOXS": 1.0, "SPCH": 1.0, "SPY": 1.0, "SQQQ": 1.0, "STRC": 1.0,
    "TER": 1.0, "TMF": 1.0, "TQQQ": 1.0, "TSEM": 1.0, "TSLA": 1.0, "TSLL": 1.0, "TSM": 1.0,
    "TTMI": 1.0, "TTWO": 1.0, "TWLO": 1.0, "UNH": 1.0, "UNITREE": 1.0, "US100": 1.0, "US500": 1.0,
    "UVXY": 1.0, "WEN": 1.0, "WMT": 1.0, "XBI": 1.0, "XIAOMI": 1.0, "XOM": 1.0, "ZHIPU": 1.0,
    "ZHONGJI": 1.0, "ZM": 1.0,
}  # fmt: skip

# A pre-cutover OKX bar converted by contract size must land within this factor of
# quote_volume / close (base units by definition). Contract vs base differ by >= 10x for every
# coin with ctVal != 1; a bar's own price range stays well inside 3x.
OKX_VOLUME_PLAUSIBILITY_RATIO: Final[float] = 3.0


class OkxVolumeUnitError(BarVolumeUnitError):
    """A stored OKX derivative bar needs a contract-size conversion that cannot be made."""


def _parse_positive_contract_decimal(raw: object, label: str, field: str) -> Decimal:
    if not isinstance(raw, str):
        raise OkxVolumeUnitError(f"OKX instrument {label!r} is missing positive {field}: {raw!r}")
    text = raw.strip()
    if not text or "_" in text:
        raise OkxVolumeUnitError(f"OKX instrument {label!r} has invalid {field}={raw!r}")
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise OkxVolumeUnitError(
            f"OKX instrument {label!r} has unparseable {field}={raw!r}"
        ) from exc
    if not value.is_finite() or value <= 0:
        raise OkxVolumeUnitError(
            f"OKX instrument {label!r} has non-positive or non-finite {field}={raw!r}"
        )
    return value


def okx_swap_contract_size_from_instrument(instrument_row: Mapping[str, object]) -> Decimal:
    """Return base units per contract (``ctVal * ctMult``) from an OKX ``/public/instruments`` row.

    Raises:
        OkxVolumeUnitError: If the instrument is not a linear USDT-margined contract or lacks
            finite positive ``ctVal`` and ``ctMult`` fields.
    """
    raw_inst_id = instrument_row.get("instId")
    label = raw_inst_id if isinstance(raw_inst_id, str) and raw_inst_id else "<unknown>"
    ct_type = instrument_row.get("ctType")
    if ct_type != "linear":
        raise OkxVolumeUnitError(
            f"OKX instrument {label!r} has ctType={ct_type!r}; only linear USDT contracts are "
            "supported"
        )
    settle_ccy = instrument_row.get("settleCcy")
    if settle_ccy != "USDT":
        raise OkxVolumeUnitError(
            f"OKX instrument {label!r} has settleCcy={settle_ccy!r}; only USDT-margined contracts "
            "are supported"
        )
    ct_val = _parse_positive_contract_decimal(instrument_row.get("ctVal"), label, "ctVal")
    ct_mult = _parse_positive_contract_decimal(instrument_row.get("ctMult"), label, "ctMult")
    try:
        product = ct_val * ct_mult
    except (InvalidOperation, Overflow, Underflow) as exc:
        raise OkxVolumeUnitError(
            f"OKX instrument {label!r} ctVal*ctMult failed (ctVal={ct_val}, ctMult={ct_mult})"
        ) from exc
    if not product.is_finite() or product <= 0:
        raise OkxVolumeUnitError(
            f"OKX instrument {label!r} ctVal*ctMult underflowed or is non-finite "
            f"(ctVal={ct_val}, ctMult={ct_mult}, product={product})"
        )
    return product


def okx_trade_base_size(
    instrument_id: str,
    venue_size: Decimal,
    *,
    contract_size: Decimal | None = None,
) -> Decimal:
    """Return an OKX trade print's size in BASE-currency units.

    OKX trade ``sz`` (WebSocket ``trades`` and REST ``history-trades``) is base currency for
    SPOT and the number of CONTRACTS for SWAP/FUTURES. This is the one place a trade print
    is converted, so every bar built from trades (engine fold, shared producer, tick replay)
    carries the same base-unit volume as an OKX candle's ``volCcy``
    (``okx_candle_base_volume``). The conversion is exact: ``Decimal`` size times ``ctVal``
    (or an explicit ``contract_size`` resolved from OKX ``ctVal * ctMult``).

    Raises:
        ValueError: The prefix is not a known OKX instrument prefix.
        OkxVolumeUnitError: A SWAP/FUTURES instrument is not USDT-margined, has an invalid
            ``contract_size``, or has neither an ``OKX_CONTRACT_SIZE_BY_SYMBOL`` row nor an
            explicit ``contract_size``.
    """
    prefix, _, native = instrument_id.partition(":")
    if prefix not in INSTRUMENT_PREFIX_MAP:
        raise ValueError(
            f"Cannot determine OKX trade size units for instrument_id {instrument_id!r}: "
            f"unknown prefix {prefix!r}. Valid prefixes: {', '.join(INSTRUMENT_PREFIX_MAP)}"
        )
    if INSTRUMENT_PREFIX_MAP[prefix] == INST_TYPE_SPOT:
        return venue_size
    coin, _, rest = native.partition("-")
    if rest.split("-", 1)[0] != "USDT":
        raise OkxVolumeUnitError(
            f"No contract size for {instrument_id!r}: OKX_CONTRACT_SIZE_BY_SYMBOL covers "
            "USDT-margined coins only; add a measured row before trading this instrument"
        )
    if contract_size is not None:
        if (
            not isinstance(contract_size, Decimal)
            or not contract_size.is_finite()
            or contract_size <= 0
        ):
            raise OkxVolumeUnitError(
                f"Invalid contract size {contract_size!r} for {instrument_id!r}: must be a "
                "finite positive Decimal"
            )
        return venue_size * contract_size
    if coin not in OKX_CONTRACT_SIZE_BY_SYMBOL:
        raise OkxVolumeUnitError(
            f"No contract size for {instrument_id!r}: OKX_CONTRACT_SIZE_BY_SYMBOL covers "
            "USDT-margined coins only; add a measured row before trading this instrument"
        )
    return venue_size * Decimal(str(OKX_CONTRACT_SIZE_BY_SYMBOL[coin]))


def okx_base_unit_volumes(
    instrument_id: str,
    timestamps: Sequence[datetime],
    volumes: npt.NDArray[np.float64],
    *,
    frequency: str,
    reference: VolumeReferenceColumns,
) -> npt.NDArray[np.float64]:
    """Return stored bar ``volumes`` in BASE units.

    Cold-store OKX derivative ``volume`` is CONTRACT counts before the coin's
    ``BASE_UNIT_CUTOVER_BY_SYMBOL`` and base units from it (history is not rewritten). Later
    bars, spot and every other venue are returned unchanged. A coin outside the tables is passed
    through when the shard has no bar before ``FIRST_BASE_UNIT_BAR``.

    A row converted by contract size is checked against ``quote_volume / close`` (base units
    by definition) when both are finite and the contract size is not 1: a converted volume
    more than ``OKX_VOLUME_PLAUSIBILITY_RATIO`` away means the row was already base units.
    """
    prefix, _, native = instrument_id.partition(":")
    if prefix not in INSTRUMENT_PREFIX_MAP or INSTRUMENT_PREFIX_MAP[prefix] == INST_TYPE_SPOT:
        return volumes
    base_volumes, closes, quote_volumes = (
        reference.base_volumes,
        reference.closes,
        reference.quote_volumes,
    )
    try:
        bar_span = FREQUENCY_DELTAS[Frequency(frequency)]
    except ValueError as exc:
        raise OkxVolumeUnitError(
            f"{instrument_id!r}: frequency {frequency!r} has no bar span, so a bar straddling the "
            "base-unit cutover cannot be ruled out"
        ) from exc
    if any(t.tzinfo is None for t in timestamps):
        raise ValueError(f"okx_base_unit_volumes needs tz-aware timestamps for {instrument_id!r}")
    coin = native.split("-", 1)[0]
    listed = coin in BASE_UNIT_CUTOVER_BY_SYMBOL and coin in OKX_CONTRACT_SIZE_BY_SYMBOL
    cutover_dt = BASE_UNIT_CUTOVER_BY_SYMBOL[coin] if listed else FIRST_BASE_UNIT_BAR
    if not timestamps or all(t >= cutover_dt for t in timestamps):
        return volumes
    contract = np.fromiter((t < cutover_dt for t in timestamps), dtype=bool, count=len(timestamps))
    base_known = (
        np.isfinite(base_volumes)
        if base_volumes is not None
        else np.zeros(len(volumes), dtype=bool)
    )
    needs_ctval = contract & ~base_known
    if needs_ctval.any():
        if not listed:
            raise OkxVolumeUnitError(
                f"No volume cutover/contract size for {instrument_id!r} (coin {coin!r}) and it has "
                "bars before the base-unit cutover without base_volume; add it to "
                "BASE_UNIT_CUTOVER_BY_SYMBOL and OKX_CONTRACT_SIZE_BY_SYMBOL with a measurement"
            )
        straddle_floor = cutover_dt - bar_span
        for idx in np.flatnonzero(needs_ctval):
            bar_ts = timestamps[int(idx)]
            if bar_ts > straddle_floor:
                bar_utc = np.datetime64(bar_ts.astimezone(timezone.utc).replace(tzinfo=None), "ns")
                raise OkxVolumeUnitError(
                    f"{instrument_id!r} bar at {bar_utc} (span {bar_span}) straddles the "
                    f"{cutover_dt.isoformat()} base-unit cutover without base_volume: its volume "
                    "mixes contract and base units; read a finer frequency or a bar with "
                    "base_volume"
                )
    out = volumes.copy()
    if base_volumes is not None:
        out = np.where(contract & base_known, base_volumes, out)
    if listed:
        ct_val = OKX_CONTRACT_SIZE_BY_SYMBOL[coin]
        converted = volumes * ct_val
        if ct_val != 1.0 and closes is not None and quote_volumes is not None:
            checkable = (
                needs_ctval & np.isfinite(quote_volumes) & np.isfinite(closes) & (closes > 0)
            )
            expected = np.where(checkable, quote_volumes / np.where(closes > 0, closes, 1.0), 0.0)
            ratio = OKX_VOLUME_PLAUSIBILITY_RATIO
            implausible = checkable & (
                (converted > expected * ratio) | (converted * ratio < expected)
            )
            if implausible.any():
                i = int(np.argmax(implausible))
                bar_utc = np.datetime64(
                    timestamps[i].astimezone(timezone.utc).replace(tzinfo=None), "ns"
                )
                raise OkxVolumeUnitError(
                    f"{instrument_id!r} bar at {bar_utc}: volume {volumes[i]} x ctVal {ct_val} = "
                    f"{converted[i]} contradicts quote_volume/close = {expected[i]} by more than "
                    f"{ratio}x; the row is probably already in base units but lacks base_volume"
                )
        out = np.where(needs_ctval, converted, out)
    return out


# OKX candle row: [ts, open, high, low, close, vol, volCcy, volCcyQuote, confirm]
_OKX_CANDLE_VOL_INDEX = 5
_OKX_CANDLE_VOL_CCY_INDEX = 6
_OKX_CANDLE_VOL_CCY_QUOTE_INDEX = 7


def okx_candle_base_volume(instrument_id: str, candle: Sequence[Any]) -> float:
    """Return an OKX candle's traded volume in BASE-currency units.

    Every other quantity in this system (order sizing, tracked positions, and
    the bar-volume fill cap in ``rivus.core.trading.engine.fill.allowance``) is
    base-currency denominated — the live OKX adapter converts to and from
    contracts at the venue boundary via ``ctVal``. Reading ``vol`` for a
    derivative would mix units by the contract size (SHIB-USDT-SWAP ``ctVal=1_000_000``,
    BTC-USDT-SWAP ``ctVal=0.01``).

    Raises:
        ValueError: If the prefix is not a known OKX instrument prefix.
    SPOT: ``vol`` (index 5) is base, ``volCcy`` (6) quote. SWAP/FUTURES: ``vol`` is CONTRACTS,
    ``volCcy`` base.
    """
    prefix = instrument_id.split(":", 1)[0]
    if prefix not in INSTRUMENT_PREFIX_MAP:
        raise ValueError(
            f"Cannot determine OKX volume units for instrument_id {instrument_id!r}: "
            f"unknown prefix {prefix!r}. Valid prefixes: "
            f"{', '.join(INSTRUMENT_PREFIX_MAP)}"
        )
    if INSTRUMENT_PREFIX_MAP[prefix] == OKX_INST_TYPE_SPOT:
        return float(candle[_OKX_CANDLE_VOL_INDEX])
    return float(candle[_OKX_CANDLE_VOL_CCY_INDEX])


def okx_candle_quote_volume(candle: Sequence[Any]) -> float | None:
    """Return an OKX candle's quote-currency turnover (``volCcyQuote``), or ``None``.

    The same index means quote turnover for SPOT and SWAP/FUTURES (USDT for
    USDT-margined instruments), so unlike base volume it needs no instrument-type
    switch. ``None`` -- never 0 -- when the row is short or the field is empty: a
    missing quote volume must stay distinguishable from a genuine zero-turnover bar.
    """
    if len(candle) <= _OKX_CANDLE_VOL_CCY_QUOTE_INDEX:
        return None
    raw = candle[_OKX_CANDLE_VOL_CCY_QUOTE_INDEX]
    if raw is None or str(raw).strip() == "":
        return None
    return float(raw)


def okx_candle_vol_ccy(candle: Sequence[Any]) -> float | None:
    """Return an OKX candle's ``volCcy`` (index 6: base volume for SWAP/FUTURES, quote for SPOT),
    or ``None`` when the row is short or the cell is blank.
    """
    if len(candle) <= _OKX_CANDLE_VOL_CCY_INDEX:
        return None
    raw = candle[_OKX_CANDLE_VOL_CCY_INDEX]
    if raw is None or str(raw).strip() == "":
        return None
    return float(raw)


def okx_candle_base_volume_or_none(instrument_id: str, candle: Sequence[Any]) -> float | None:
    """Return an OKX candle's base-currency volume, or ``None`` when the cell is absent/blank.

    SPOT carries base units in ``vol`` (index 5) while ``volCcy`` (index 6) is quote turnover;
    SWAP/FUTURES carry contracts in ``vol`` (index 5) and base units in ``volCcy`` (index 6).
    """
    prefix = instrument_id.split(":", 1)[0]
    if prefix not in INSTRUMENT_PREFIX_MAP:
        raise ValueError(
            f"Cannot determine OKX volume units for instrument_id {instrument_id!r}: "
            f"unknown prefix {prefix!r}. Valid prefixes: "
            f"{', '.join(INSTRUMENT_PREFIX_MAP)}"
        )
    idx = (
        _OKX_CANDLE_VOL_INDEX
        if INSTRUMENT_PREFIX_MAP[prefix] == OKX_INST_TYPE_SPOT
        else _OKX_CANDLE_VOL_CCY_INDEX
    )
    if len(candle) <= idx:
        return None
    raw = candle[idx]
    if raw is None or str(raw).strip() == "":
        return None
    return float(raw)

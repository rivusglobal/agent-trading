from __future__ import annotations

from decimal import Decimal

import pytest

from rivus.adapters.okx.catalog_seed import (
    OKX_ALIAS_SUFFIX,
    load_okx_seed,
    load_okx_tokenized_equity_seed,
    okx_catalog_symbol,
)
from rivus.adapters.okx.market_data.bars_job import instrument_id_for
from rivus.adapters.okx.volume_units import OKX_CONTRACT_SIZE_BY_SYMBOL, okx_trade_base_size
from rivus.core.market_data.catalog.seed_data import load_us_equity_seed
from rivus.core.market_data.constant import (
    BASE_UNIT_CUTOVER_BY_SYMBOL,
    BASE_UNIT_FROM_INCEPTION_BAR,
)

# OKX public instruments `listTime` (UTC date), read 2026-12-11; bars cannot predate it.
_OKX_LIST_DATE = {
    "SOL": "2021-01-22",
    "SHIB": "2021-05-09",
    "PEPE": "2023-05-03",
    "SUI": "2023-05-05",
    "TIA": "2023-10-31",
    "POL": "2024-09-24",
}

# 84 live OKX stock perps listed 2026-09-16..2026-12-21 (UTC `listTime`, verified 2026-12-25).
_OKX_NEW_84_STOCK_PERPS: dict[str, str] = {
    "ABBV": "2026-10-22",
    "ACN": "2026-10-02",
    "ADI": "2026-11-02",
    "AGPU": "2026-11-24",
    "AMDL": "2026-11-24",
    "AMGN": "2026-10-22",
    "ANDD": "2026-12-16",
    "ANUU": "2026-12-16",
    "BAC": "2026-10-27",
    "BIDU": "2026-10-30",
    "BILI": "2026-11-30",
    "BITO": "2026-12-04",
    "BWET": "2026-10-02",
    "CATERPILLAR": "2026-12-21",
    "CEG": "2026-10-27",
    "CRML": "2026-10-20",
    "CVNA": "2026-10-20",
    "CYPH": "2026-09-23",
    "DAMD": "2026-12-16",
    "DIS": "2026-11-30",
    "DJT": "2026-11-24",
    "EIDO": "2026-11-06",
    "EQT": "2026-12-10",
    "EWZS": "2026-11-06",
    "FLEX": "2026-11-02",
    "GE": "2026-10-22",
    "GILD": "2026-10-30",
    "GS": "2026-10-16",
    "GTLB": "2026-09-23",
    "HANMI": "2026-09-16",
    "HUT": "2026-09-21",
    "IBIT": "2026-12-04",
    "IBKR": "2026-10-27",
    "ILMN": "2026-11-30",
    "INTU": "2026-12-10",
    "JD": "2026-11-25",
    "JPM": "2026-10-16",
    "KBLAMINATES": "2026-12-14",
    "KSTR": "2026-09-23",
    "KUAISHOU": "2026-11-25",
    "KWEB": "2026-11-24",
    "LENOVO": "2026-12-14",
    "LGELECTRONICS": "2026-09-16",
    "LI": "2026-11-30",
    "MCD": "2026-10-16",
    "MDB": "2026-12-10",
    "MEITUAN": "2026-11-25",
    "MELI": "2026-11-02",
    "MP": "2026-10-20",
    "MPWR": "2026-10-27",
    "MSTU": "2026-09-23",
    "MURATA": "2026-11-04",
    "NAVER": "2026-09-16",
    "NKE": "2026-10-02",
    "NVD": "2026-12-16",
    "NVO": "2026-10-22",
    "OKLO": "2026-09-21",
    "OURA": "2026-09-23",
    "OXY": "2026-11-04",
    "PANW": "2026-10-22",
    "PDD": "2026-10-30",
    "PEP": "2026-11-02",
    "PFE": "2026-10-30",
    "RUM": "2026-10-20",
    "SECZ": "2026-10-02",
    "SMR": "2026-11-04",
    "SNPS": "2026-12-10",
    "SOFI": "2026-10-14",
    "SOXX": "2026-11-18",
    "SSPC": "2026-11-18",
    "TEAM": "2026-09-21",
    "TEM": "2026-09-21",
    "TENCENT": "2026-11-25",
    "TLT": "2026-10-14",
    "TWST": "2026-10-20",
    "TXN": "2026-10-14",
    "UMC": "2026-11-02",
    "V": "2026-10-16",
    "VICR": "2026-10-14",
    "VST": "2026-10-22",
    "VT": "2026-12-21",
    "WUXIBIO": "2026-10-30",
    "XLF": "2026-11-18",
    "XLV": "2026-11-06",
}

# 177 earlier live OKX stock perps from the 2026-12-24 census (261 live stock perps total).
_OKX_EARLIER_177_STOCK_PERPS: tuple[str, ...] = tuple(
    (
        "AAOI AAPL ADBE AEHR ALAB AMAT AMC AMD AMZN ANTHROPIC APLD APP ARM ASML ASTS AVGO "
        "AXTI BB BE BMNR BOT BRKB BSP BX BYD CBRS CGNX CIEN COHR COIN COST CRCL CRDO CRM CRWD "
        "CRWV CSCO CSOPSAMSUNG2L CSOPSKHYNIX2L CXMT DDOG DELL DKNG DRAM EWJ EWT EWY EWZ FLNC "
        "FLY FWDI GEV GIGADEV GLW GME GOOGL GPRO HIMS HOOD HPE HYUNDAI IBM INFQ INTC INTW "
        "IONQ IREN ISRG IWM JNJ JP225 KIOXIA KLAC KO KORU KR200 LITE LLY LRCX LUNR LYTE MARA "
        "META MINIMAX MOONSHOT MRK MRNA MRVL MSFT MSTR MU MUU MVLL NBIS NET NFLX NIO NOK NOW "
        "NVDA NVDL OKTA ON ONDS OPENAI ORCL OSCR OUST PENG PLTR POET POPMART PURR PYPL QCOM "
        "QNT QQQ RAM RDDT RDW RIOT RIVN RKLB ROK SAMSUNG SHAZ SHEIN SHLD SHOP SIMO SKDD SKHY "
        "SKHYNIX SKUU SMCI SMH SNDK SNOW SNXX SOFTBANK SONY SOXL SOXS SPCH SPCX SPY SQQQ STRC "
        "TER TMF TQQQ TSEM TSLA TSLL TSM TTMI TTWO TWLO UNH UNITREE URNM US100 US500 USAR USO "
        "UVXY VRT WDC WEN WMT XBI XIAOMI XLE XOM ZHIPU ZHONGJI ZM"
    ).split()
)


@pytest.mark.parametrize("symbol", sorted(_OKX_LIST_DATE))
def test_curated_perp_seed_starts_on_okx_list_date(symbol: str) -> None:
    hints = {entry.symbol: entry.hint_start for entry in load_okx_seed()}
    assert hints[symbol] == _OKX_LIST_DATE[symbol]


def test_okx_tokenized_equity_seed_has_zero_bare_symbol_collision_with_us_equity() -> None:
    us_equity_symbols = {entry.symbol for entry in load_us_equity_seed()}
    tokenized_entries = load_okx_tokenized_equity_seed()
    resolved_ids: set[str] = set()
    for entry in tokenized_entries:
        canonical = okx_catalog_symbol(entry.symbol)
        if entry.symbol in us_equity_symbols:
            assert canonical == f"{entry.symbol}{OKX_ALIAS_SUFFIX}"
        else:
            assert canonical == entry.symbol
        resolved_ids.add(canonical)
    assert resolved_ids.isdisjoint(us_equity_symbols)


def test_okx_tokenized_equity_seed_covers_all_261_live_stock_perps_and_cutover_parity() -> None:
    swap_by_symbol = {
        e.symbol: e for e in load_okx_tokenized_equity_seed() if e.inst_type == "SWAP"
    }
    all_261 = set(_OKX_EARLIER_177_STOCK_PERPS) | set(_OKX_NEW_84_STOCK_PERPS)
    assert len(all_261) == 261
    assert all_261 <= set(swap_by_symbol)
    assert set(OKX_CONTRACT_SIZE_BY_SYMBOL) == set(BASE_UNIT_CUTOVER_BY_SYMBOL)

    for symbol in sorted(swap_by_symbol):
        entry = swap_by_symbol[symbol]
        assert entry.inst_id == f"{symbol}-USDT-SWAP"
        canonical = okx_catalog_symbol(symbol)
        assert instrument_id_for(canonical) == f"okx_perp:{symbol}-USDT-SWAP"
        assert OKX_CONTRACT_SIZE_BY_SYMBOL[symbol] == 1.0
        assert symbol in BASE_UNIT_CUTOVER_BY_SYMBOL
        assert okx_trade_base_size(f"okx_perp:{symbol}-USDT-SWAP", Decimal("3.5")) == Decimal("3.5")

    for symbol, expected_date in sorted(_OKX_NEW_84_STOCK_PERPS.items()):
        assert swap_by_symbol[symbol].hint_start == expected_date
        assert BASE_UNIT_CUTOVER_BY_SYMBOL[symbol] == BASE_UNIT_FROM_INCEPTION_BAR

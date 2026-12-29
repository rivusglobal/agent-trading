"""Constants, field metadata, and CSRC industry classification mapping for Tushare Pro."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, time
from typing import Final, Mapping

from rivus.core.market_data.bars.market_mirror import (
    INTERNAL_BARS_PREFIX,
    INTERNAL_TUSHARE_BARS_PREFIX,
)
from rivus.core.market_data.clients.constant import (
    INTERNAL_TUSHARE_INSTRUMENT_PREFIXES,
    TUSHARE_ASHARE_INSTRUMENT_PREFIX,
    TUSHARE_ASHARE_VENUE,
    TUSHARE_INDEX_INSTRUMENT_PREFIX,
    TUSHARE_INDEX_VENUE,
)
from rivus.core.market_data.fields.ingestion.constant import (
    HK_HOLD_QUARTERLY_PUBLICATION_LAG_NORTHBOUND_DAYS as _HK_HOLD_LAG_DAYS,
)

TUSHARE_API_URL: Final = "https://api.tushare.pro"
TUSHARE_PROVIDER_NAME: Final = "tushare"
__all__ = [
    "INTERNAL_BARS_PREFIX",
    "INTERNAL_TUSHARE_BARS_PREFIX",
    "INTERNAL_TUSHARE_INSTRUMENT_PREFIXES",
    "TUSHARE_ASHARE_INSTRUMENT_PREFIX",
    "TUSHARE_ASHARE_VENUE",
    "TUSHARE_INDEX_INSTRUMENT_PREFIX",
    "TUSHARE_INDEX_VENUE",
]
TUSHARE_TIMEOUT_SECONDS: Final = 30.0
TUSHARE_DEFAULT_PAGE_LIMIT: Final = 5000
TUSHARE_MAX_PAGES: Final = 200
TUSHARE_DEFAULT_MAX_ATTEMPTS: Final = 4
TUSHARE_DEFAULT_PAUSE_SECONDS: Final = 0.25

# Tushare Pro JSON error codes.
TUSHARE_CODE_OK: Final = 0
TUSHARE_CODE_RATE_LIMIT: Final = 40203
TUSHARE_AUTH_ERROR_CODES: Final[frozenset[int]] = frozenset({40101, 40102, 40103, 40104})
TUSHARE_RATE_LIMIT_MARKERS: Final[tuple[str, ...]] = (
    "每分钟最多访问",
    "每小时最多访问",
    "每天最多访问",
    "频繁",
    "限流",
    "rate",
    "limit",
    "too many",
)
TUSHARE_AUTH_MARKERS: Final[tuple[str, ...]] = (
    "token",
    "权限",
    "积分",
    "unauthorized",
    "forbidden",
    "invalid",
    "认证",
)

# Point-in-time availability instants (UTC).
# 16:00 CST = 08:00 UTC (after the 15:00 CST A-share close), matching ``ashare_statements``.
# A daily XSHG bar at ``D 00:00Z`` cannot see ``D 08:00Z``; the next session ``T+1 00:00Z`` can.
TUSHARE_POST_CLOSE_TIME_UTC: Final = time(8, 0)
# 08:30 CST = 00:30 UTC on the next XSHG trading day (T+1 pre-open), when SSE/SZSE publish
# prior-day margin detail and HKEX CCASS publishes northbound holdings.
TUSHARE_PREOPEN_TIME_UTC: Final = time(0, 30)

# Unit scaling: Tushare ``daily_basic`` reports ``circ_mv`` in 万元 (10,000 CNY) and
# ``float_share`` in 万股 (10,000 shares); percentage fields (``turnover_rate_f``,
# ``hk_hold.ratio``) are converted to decimal fractions (``/ 100.0``).
TUSHARE_WAN_MULTIPLIER: Final = 10_000.0
TUSHARE_PERCENT_TO_RATIO: Final = 0.01

# Effective date of HKEX quarterly-only Stock Connect northbound holdings disclosure.
HK_HOLD_QUARTERLY_CUTOVER_DATE: Final = date(2024, 8, 19)
# HKEX publishes quarterly northbound holdings on the 5th Northbound (XSHG ∩ XHKG) trading day
# after quarter-end (canonical constant owned in core ingestion constants).
HK_HOLD_QUARTERLY_PUBLICATION_LAG_NORTHBOUND_DAYS: Final[int] = _HK_HOLD_LAG_DAYS
HK_HOLD_NORTHBOUND_EXCHANGES: Final[frozenset[str]] = frozenset({"SH", "SZ"})
STOCK_BASIC_LIST_STATUSES: Final[tuple[str, ...]] = ("L", "D", "P")

# Adaptive bulk-by-trade_date thresholds for HttpTushareClient so daily maintenance across
# ~5,400 listed A-shares fetches whole-market snapshots per trading session (~4-6 calls/day)
# while single-stock calls and 10-year seed backfills stay per-ts_code.
TUSHARE_BULK_TRADE_DATE_MAX_SESSIONS: Final = 30
TUSHARE_BULK_TRADE_DATE_MIN_INSTRUMENTS: Final = 3
TUSHARE_BULK_CACHE_MAX_DATES: Final = 64

# Family 1: daily_basic
ASHARE_FLOAT_MARKET_CAP: Final = "ashare_float_market_cap"
ASHARE_FLOAT_SHARES: Final = "ashare_float_shares"
ASHARE_TURNOVER_RATE_F: Final = "ashare_turnover_rate_f"
ASHARE_PE_TTM: Final = "ashare_pe_ttm"
ASHARE_PB: Final = "ashare_pb"

DAILY_BASIC_API_NAME: Final = "daily_basic"
DAILY_BASIC_API_FIELDS: Final = "ts_code,trade_date,circ_mv,float_share,turnover_rate_f,pe_ttm,pb"
DAILY_BASIC_FIELD_NAMES: Final[tuple[str, ...]] = (
    ASHARE_FLOAT_MARKET_CAP,
    ASHARE_FLOAT_SHARES,
    ASHARE_TURNOVER_RATE_F,
    ASHARE_PE_TTM,
    ASHARE_PB,
)

# Family 2: margin_detail
ASHARE_MARGIN_BALANCE: Final = "ashare_margin_balance"
ASHARE_MARGIN_BUY: Final = "ashare_margin_buy"
ASHARE_SHORT_BALANCE: Final = "ashare_short_balance"
ASHARE_SHORT_VOLUME: Final = "ashare_short_volume"

MARGIN_DETAIL_API_NAME: Final = "margin_detail"
MARGIN_DETAIL_API_FIELDS: Final = "ts_code,trade_date,rzye,rzmre,rqye,rqyl"
MARGIN_DETAIL_FIELD_NAMES: Final[tuple[str, ...]] = (
    ASHARE_MARGIN_BALANCE,
    ASHARE_MARGIN_BUY,
    ASHARE_SHORT_BALANCE,
    ASHARE_SHORT_VOLUME,
)

# Family 3: stock_basic
ASHARE_CSRC_SECTOR: Final = "ashare_csrc_sector"
ASHARE_INDUSTRY_CODE: Final = "ashare_industry_code"

STOCK_BASIC_API_NAME: Final = "stock_basic"
STOCK_BASIC_API_FIELDS: Final = (
    "ts_code,symbol,name,area,industry,market,list_status,list_date,delist_date"
)
STOCK_BASIC_FIELD_NAMES: Final[tuple[str, ...]] = (
    ASHARE_CSRC_SECTOR,
    ASHARE_INDUSTRY_CODE,
)

# Family 4: hk_hold
ASHARE_NORTHBOUND_HOLD_RATIO: Final = "ashare_northbound_hold_ratio"
ASHARE_NORTHBOUND_HOLD_SHARES: Final = "ashare_northbound_hold_shares"

HK_HOLD_API_NAME: Final = "hk_hold"
HK_HOLD_API_FIELDS: Final = "code,ts_code,trade_date,vol,ratio,exchange"
HK_HOLD_FIELD_NAMES: Final[tuple[str, ...]] = (
    ASHARE_NORTHBOUND_HOLD_RATIO,
    ASHARE_NORTHBOUND_HOLD_SHARES,
)

# A-share ETF prefixes (non-equity funds that Tushare equity tables do not serve).
ASHARE_ETF_CODE_PREFIXES: Final[tuple[str, ...]] = ("11", "15", "51")

# Window defaults for IngestionSource manifests.
TUSHARE_SEED_LOOKBACK_DAYS: Final = 365 * 10
TUSHARE_DAILY_MAX_WINDOW_DAYS: Final = 35
TUSHARE_STOCK_BASIC_DAILY_MAX_WINDOW_DAYS: Final = 120

# Deterministic hash range for any future unrecognized Tushare industry label.
_UNKNOWN_INDUSTRY_CODE_BASE: Final = 900_000
_UNKNOWN_INDUSTRY_CODE_MOD: Final = 100_000


@dataclass(frozen=True)
class TushareIndustryClassification:
    """Numeric industry and CSRC major sector classification derived from ``stock_basic``."""

    csrc_sector: int | None
    industry_code: int
    is_mapped: bool


# CSRC official 19 top-level industry categories (A-S -> 1..19).
CSRC_SECTOR_NAMES: Final[Mapping[int, str]] = {
    1: "农、林、牧、渔业",
    2: "采矿业",
    3: "制造业",
    4: "电力、热力、燃气及水生产和供应业",
    5: "建筑业",
    6: "批发和零售业",
    7: "交通运输、仓储和邮政业",
    8: "住宿和餐饮业",
    9: "信息传输、软件和信息技术服务业",
    10: "金融业",
    11: "房地产业",
    12: "租赁和商务服务业",
    13: "科学研究和技术服务业",
    14: "水利、环境和公共设施管理业",
    15: "居民服务、修理和其他服务业",
    16: "教育",
    17: "卫生和社会工作",
    18: "文化、体育和娱乐业",
    19: "综合",
}

# Standard Tushare ``stock_basic.industry`` labels grouped under their CSRC major sector (1..19).
# Each industry gets a unique code ``sector * 100 + index`` (1-based within sector).
_INDUSTRIES_BY_CSRC_SECTOR: Final[tuple[tuple[int, tuple[str, ...]], ...]] = (
    (
        1,
        (
            "种植业",
            "渔业",
            "林业",
            "农业综合",
            "畜禽养殖",
            "饲料",
            "农产品加工",
            "农用机械",
        ),
    ),
    (
        2,
        (
            "煤炭开采",
            "焦炭加工",
            "石油开采",
            "石油加工",
            "石油贸易",
            "黄金",
            "铜",
            "铝",
            "铅锌",
            "小金属",
            "矿物制品",
            "采掘服务",
        ),
    ),
    (
        3,
        (
            "白酒",
            "啤酒",
            "红黄酒",
            "软饮料",
            "乳制品",
            "食品",
            "化学制药",
            "中成药",
            "生物制药",
            "医药商业",
            "医疗保健",
            "汽车整车",
            "汽车配件",
            "汽车服务",
            "摩托车",
            "半导体",
            "元器件",
            "电子制造",
            "通信设备",
            "IT设备",
            "电气设备",
            "家用电器",
            "普钢",
            "特种钢",
            "钢加工",
            "化工原料",
            "化工机械",
            "农药化肥",
            "化纤",
            "橡胶",
            "塑料",
            "染料涂料",
            "日用化工",
            "专用机械",
            "工程机械",
            "机械基件",
            "机床制造",
            "电器仪表",
            "电器连锁",
            "船舶",
            "航空",
            "运输设备",
            "纺织",
            "服饰",
            "纺织机械",
            "造纸",
            "包装材料",
            "文教休闲",
            "家居用品",
            "建材",
            "水泥",
            "玻璃",
            "陶瓷",
            "其他建材",
            "轻工机械",
            "广告包装",
            "商品城",
        ),
    ),
    (
        4,
        (
            "火力发电",
            "水力发电",
            "新型电力",
            "供气供热",
            "水务",
        ),
    ),
    (
        5,
        (
            "建筑工程",
            "建筑施工",
            "装修装饰",
            "钢结构",
            "园林工程",
        ),
    ),
    (
        6,
        (
            "商业连锁",
            "百货",
            "超市连锁",
            "商贸代理",
            "批发业",
            "零售业",
            "外贸",
        ),
    ),
    (
        7,
        (
            "铁路",
            "公路",
            "路桥",
            "港口",
            "机场",
            "空运",
            "水运",
            "公交",
            "仓储物流",
            "公共交通",
        ),
    ),
    (
        8,
        (
            "酒店餐饮",
            "旅游景点",
            "旅游服务",
        ),
    ),
    (
        9,
        (
            "软件服务",
            "互联网",
            "电信运营",
            "信息技术",
        ),
    ),
    (
        10,
        (
            "银行",
            "保险",
            "证券",
            "多元金融",
            "信托",
        ),
    ),
    (
        11,
        (
            "全国地产",
            "区域地产",
            "园区开发",
            "房产服务",
        ),
    ),
    (
        12,
        (
            "租赁服务",
            "商务服务",
            "综合服务",
            "展览服务",
        ),
    ),
    (
        13,
        (
            "科研服务",
            "检测服务",
            "工程咨询",
        ),
    ),
    (
        14,
        (
            "环境保护",
            "水利建设",
            "公共设施",
        ),
    ),
    (
        15,
        (
            "居民服务",
            "维修服务",
        ),
    ),
    (
        16,
        ("教育",),
    ),
    (
        17,
        (
            "医疗服务",
            "社会工作",
        ),
    ),
    (
        18,
        (
            "影视音像",
            "出版业",
            "传媒",
            "广播电视",
            "文化娱乐",
            "体育",
        ),
    ),
    (
        19,
        (
            "综合类",
            "其他商业",
        ),
    ),
)


def _build_industry_map() -> dict[str, TushareIndustryClassification]:
    mapping: dict[str, TushareIndustryClassification] = {}
    seen_codes: set[int] = set()
    for sector_code, labels in _INDUSTRIES_BY_CSRC_SECTOR:
        if sector_code not in CSRC_SECTOR_NAMES:
            raise ValueError(f"Unknown CSRC sector code {sector_code}")
        for idx, label in enumerate(labels, start=1):
            code = sector_code * 100 + idx
            if label in mapping:
                raise ValueError(f"Duplicate Tushare industry label: {label!r}")
            if code in seen_codes:
                raise ValueError(f"Duplicate Tushare industry code: {code}")
            seen_codes.add(code)
            mapping[label] = TushareIndustryClassification(
                csrc_sector=sector_code,
                industry_code=code,
                is_mapped=True,
            )
    return mapping


TUSHARE_INDUSTRY_TO_CLASSIFICATION: Final[Mapping[str, TushareIndustryClassification]] = (
    _build_industry_map()
)


def classify_tushare_industry(industry: str | None) -> TushareIndustryClassification | None:
    """Map a Tushare ``stock_basic.industry`` label to numeric codes, or ``None`` if blank.

    Known labels return ``(csrc_sector, sector * 100 + sub_index)``. Unknown non-empty labels
    receive a deterministic SHA-256-derived code in ``[900000, 999999]`` with ``is_mapped=False``
    and ``csrc_sector=None`` (never guessed).
    """
    if industry is None:
        return None
    cleaned = industry.strip()
    if not cleaned:
        return None
    mapped = TUSHARE_INDUSTRY_TO_CLASSIFICATION.get(cleaned)
    if mapped is not None:
        return mapped
    digest = hashlib.sha256(cleaned.encode("utf-8")).digest()
    fallback_code = _UNKNOWN_INDUSTRY_CODE_BASE + (
        int.from_bytes(digest[:4], "big") % _UNKNOWN_INDUSTRY_CODE_MOD
    )
    return TushareIndustryClassification(
        csrc_sector=None,
        industry_code=fallback_code,
        is_mapped=False,
    )

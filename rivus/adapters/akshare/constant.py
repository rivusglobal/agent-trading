"""AKShare vendor constants: lookback window, spot-frame cache TTL and vendor column labels."""

from __future__ import annotations

from typing import Final

# OHLCV window (calendar days) fetched so 52w_high / 52w_low / 52w_return cover ~1 year.
AKSHARE_OHLCV_LOOKBACK_DAYS: Final = 365

# ak.stock_zh_a_spot_em() column labels by logical field name.
AKSHARE_SPOT_COLUMNS: Final = {
    "code": "代码",
    "price": "最新价",
    "pe": "市盈率-动态",
    "pb": "市净率",
    "market_cap": "总市值",
    "turnover": "换手率",
}

# ak.stock_zh_a_spot_em() returns the whole A-share market in one call: download it once per TTL.
AKSHARE_SPOT_CACHE_TTL_SECONDS: Final = 300

# ak.stock_individual_info_em() is an (item, value) frame; the industry is the 行业 row.
AKSHARE_INFO_ITEM_COLUMN: Final = "item"
AKSHARE_INFO_VALUE_COLUMN: Final = "value"
AKSHARE_INFO_INDUSTRY_LABEL: Final = "行业"

# ak.stock_board_industry_hist_em(): 日k requests daily bars, 收盘 is the close column.
AKSHARE_BOARD_HIST_PERIOD: Final = "日k"
AKSHARE_BOARD_HIST_CLOSE_COLUMN: Final = "收盘"

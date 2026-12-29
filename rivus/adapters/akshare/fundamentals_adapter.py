"""AKShareFundamentalsAdapter — China A-share fundamentals via AKShare.

Scope is research only — no execution / sizing / pricing path. ``akshare`` is
imported lazily so the package imports without it; on ``ImportError`` (caught by
the API-boundary try/except) ``get_fundamentals`` returns ``{}``.
"""

import math
import numbers
import re
import threading
import time
from datetime import datetime, timedelta
from decimal import Decimal
from types import ModuleType
from typing import TYPE_CHECKING, Never, Optional

from rivus.adapters.akshare.bars import AKShareLoader
from rivus.adapters.akshare.constant import (
    AKSHARE_BOARD_HIST_CLOSE_COLUMN,
    AKSHARE_BOARD_HIST_PERIOD,
    AKSHARE_INFO_INDUSTRY_LABEL,
    AKSHARE_INFO_ITEM_COLUMN,
    AKSHARE_INFO_VALUE_COLUMN,
    AKSHARE_OHLCV_LOOKBACK_DAYS,
    AKSHARE_SPOT_CACHE_TTL_SECONDS,
    AKSHARE_SPOT_COLUMNS,
)
from rivus.core.infra.log.constant import get_logger
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.fundamentals.constant import CellValue
from rivus.core.market_data.fundamentals.vendor_errors import vendor_errors

logger = get_logger(__name__)

if TYPE_CHECKING:
    import pandas as pd


_FLOAT_RE = re.compile(r"^[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?)$", re.I)


def _to_float_or_none(value: CellValue) -> Optional[float]:
    """Coerce a spot_em cell to float, returning None for NaN / non-numeric."""
    if value is None:
        return None
    if isinstance(value, Decimal):
        return None if value.is_nan() else float(value)
    if isinstance(value, numbers.Real):
        f = float(value)
        return None if math.isnan(f) else f
    if isinstance(value, str):
        text = value.strip()
        if _FLOAT_RE.fullmatch(text) is None:
            return None
        return float(text)
    return None


def _window_return_pct(df: "Optional[pd.DataFrame]", close_col: str = "close") -> Optional[float]:
    """Percent return over a window: last_close / first_close - 1, x100."""
    if df is None or df.empty:
        return None
    first_close = float(df[close_col].iloc[0])
    last_close = float(df[close_col].iloc[-1])
    return (last_close / first_close - 1) * 100


class AKShareFundamentalsAdapter:
    """AKShare-backed ``FundamentalsProvider`` for Chinese A-shares."""

    # ``ak.stock_zh_a_spot_em()`` returns the entire ~5000-row A-share market in
    # one call; the per-symbol filter is local. Cache the frame at class level
    # with a short TTL so researching N A-shares triggers one market download,
    # not N. Guarded by a lock because research runs symbols in parallel threads.
    _spot_cache: "Optional[pd.DataFrame]" = None
    _spot_cache_time: float = 0.0
    _spot_cache_lock = threading.Lock()

    @classmethod
    def _get_spot_frame(cls, ak: ModuleType) -> "pd.DataFrame":
        """Return the cached spot_em frame, refreshing it past the TTL."""
        with cls._spot_cache_lock:
            age = time.monotonic() - cls._spot_cache_time
            if cls._spot_cache is None or age > AKSHARE_SPOT_CACHE_TTL_SECONDS:
                cls._spot_cache = ak.stock_zh_a_spot_em()
                cls._spot_cache_time = time.monotonic()
            return cls._spot_cache

    def get_fundamentals(self, symbol: str) -> dict[str, JsonValue]:
        """Return fundamentals for an A-share symbol (e.g. ``600519.SH``).

        Keys: current_price, market_cap, pe_ratio, pb_ratio, roe,
        turnover_rate, 52w_high, 52w_low, volume, 52w_return.
        ``None`` is used for any field whose source row/frame is absent.
        On ImportError / vendor-API failure returns ``{}``; a structural break
        (e.g. a renamed spot_em column) fails loudly rather than silently.
        """
        # Everything inside this try is a network / vendor call. Parsing and
        # math below run OUTSIDE so a renamed column or logic bug fails loudly.
        try:
            import akshare as ak

            today = datetime.now()
            start = (today - timedelta(days=AKSHARE_OHLCV_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
            end = today.strftime("%Y-%m-%d")
            # The loader routes by the suffixed symbol and keys the result by it.
            ohlcv = AKShareLoader().fetch(
                codes=[symbol],
                start_date=start,
                end_date=end,
                interval="1D",
            )
            spot = self._get_spot_frame(ak)
        except vendor_errors() as exc:
            logger.warning(
                "AKShareFundamentalsAdapter: fundamentals fetch failed for %s: %s", symbol, exc
            )
            return {}

        df = ohlcv.get(symbol)
        week52_high: Optional[float] = None
        week52_low: Optional[float] = None
        volume: Optional[float] = None
        week52_return: Optional[float] = _window_return_pct(df)
        if df is not None and not df.empty:
            week52_high = float(df["high"].max())
            week52_low = float(df["low"].min())
            volume = float(df["volume"].iloc[-1])

        # Bare 6-digit code used to filter the spot_em frame.
        code = symbol.split(".")[0]
        row = spot[spot[AKSHARE_SPOT_COLUMNS["code"]] == code]
        if not row.empty:
            first = row.iloc[0]
            current_price = _to_float_or_none(first[AKSHARE_SPOT_COLUMNS["price"]])
            pe_ratio = _to_float_or_none(first[AKSHARE_SPOT_COLUMNS["pe"]])
            pb_ratio = _to_float_or_none(first[AKSHARE_SPOT_COLUMNS["pb"]])
            market_cap = _to_float_or_none(first[AKSHARE_SPOT_COLUMNS["market_cap"]])
            turnover_rate = _to_float_or_none(first[AKSHARE_SPOT_COLUMNS["turnover"]])
        else:
            current_price = None
            pe_ratio = None
            pb_ratio = None
            market_cap = None
            turnover_rate = None

        return {
            "current_price": current_price,
            "market_cap": market_cap,
            "pe_ratio": pe_ratio,
            "pb_ratio": pb_ratio,
            "roe": None,  # not available from spot_em
            "turnover_rate": turnover_rate,
            "52w_high": week52_high,
            "52w_low": week52_low,
            "volume": volume,
            "52w_return": week52_return,
        }

    def get_institutional(self, symbol: str) -> dict[str, Never]:
        """Institutional holdings not available from free A-share sources."""
        return {}

    def get_sector(self, symbol: str) -> dict[str, JsonValue]:
        """Return the A-share's industry and its strength relative to its board.

        ``ak.stock_individual_info_em`` is the primary call — if it (or the lazy
        ``import akshare``) fails, returns ``{}``. The optional board sub-metrics
        (size / return) degrade to ``None`` independently without failing the
        whole method, so a missing board never loses the industry name.
        """
        code = symbol.split(".")[0]
        today = datetime.now()
        start = (today - timedelta(days=AKSHARE_OHLCV_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
        end = today.strftime("%Y-%m-%d")

        # Failure here (ImportError or vendor break) is fatal → {}.
        try:
            import akshare as ak

            info = ak.stock_individual_info_em(symbol=code)
        except vendor_errors() as exc:
            logger.warning(
                "AKShareFundamentalsAdapter: sector info fetch failed for %s: %s", symbol, exc
            )
            return {}

        industry_rows = info[info[AKSHARE_INFO_ITEM_COLUMN] == AKSHARE_INFO_INDUSTRY_LABEL]
        sector: Optional[str] = None
        if not industry_rows.empty:
            sector = str(industry_rows.iloc[0][AKSHARE_INFO_VALUE_COLUMN])

        # Reuses the get_fundamentals OHLCV pattern. Network call → try/except;
        # the close-window math runs outside so a logic bug fails loudly.
        stock_return: Optional[float] = None
        try:
            ohlcv = AKShareLoader().fetch(
                codes=[symbol],
                start_date=start,
                end_date=end,
                interval="1D",
            )
        except vendor_errors() as exc:
            logger.warning(
                "AKShareFundamentalsAdapter: sector stock OHLCV failed for %s: %s", symbol, exc
            )
            ohlcv = None
        if ohlcv is not None:
            stock_return = _window_return_pct(ohlcv.get(symbol))

        sector_return: Optional[float] = None
        sector_size: Optional[int] = None
        if sector is not None:
            try:
                board_hist = ak.stock_board_industry_hist_em(
                    symbol=sector,
                    start_date=start.replace("-", ""),
                    end_date=end.replace("-", ""),
                    period=AKSHARE_BOARD_HIST_PERIOD,
                    adjust="",
                )
            except vendor_errors() as exc:
                logger.warning(
                    "AKShareFundamentalsAdapter: board hist failed for %s: %s", sector, exc
                )
                board_hist = None
            sector_return = _window_return_pct(
                board_hist, close_col=AKSHARE_BOARD_HIST_CLOSE_COLUMN
            )

            try:
                board_cons = ak.stock_board_industry_cons_em(symbol=sector)
            except vendor_errors() as exc:
                logger.warning(
                    "AKShareFundamentalsAdapter: board cons failed for %s: %s", sector, exc
                )
                board_cons = None
            if board_cons is not None:
                sector_size = int(len(board_cons))

        relative_strength: Optional[float] = None
        if stock_return is not None and sector_return is not None:
            relative_strength = stock_return - sector_return

        return {
            "sector": sector,
            "sector_size": sector_size,
            "stock_return": stock_return,
            "sector_return": sector_return,
            "relative_strength": relative_strength,
        }

"""YFinanceFundamentalsAdapter — yfinance .info / .financials / .balance_sheet."""

import time
from types import ModuleType
from typing import TYPE_CHECKING, Literal, Optional, TypedDict

import numpy as np

from rivus.core.infra.log.constant import get_logger
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.fundamentals.constants import (
    ENRICHER_CACHE_TTL_SECONDS,
    ENRICHER_PRICE_HISTORY_PERIOD,
    ENRICHER_SECTOR_ETF_MAP,
    ENRICHER_TIMEOUT_SECONDS,
    PANDAS_COMPUTE_ERRORS,
)
from rivus.core.market_data.fundamentals.vendor_errors import (
    YFINANCE_EXCEPTION_NAMES,
    vendor_errors,
)

logger = get_logger(__name__)

if TYPE_CHECKING:
    import pandas as pd


class TechnicalIndicators(TypedDict, total=False):
    """Indicators computed from price history; a key is absent when it could not be computed."""

    rsi_14: float
    sma_20: float
    sma_50: float
    macd: float
    macd_histogram: float
    macd_signal: float
    bb_lower: float
    bb_middle: float
    bb_upper: float
    volume_trend_pct: float
    current_price: float
    adx: float
    di_plus: float
    di_minus: float
    mfi_14: float
    stoch_k: float
    cmf_20: float
    obv_trend: str
    vol_ratio_20d: float
    ret_5d_pct: float
    ret_20d_pct: float
    tech_score: float


# A "1y" history starts on the first session inside the window, so a full year can span less than
# 365 days by a holiday weekend.
_FULL_YEAR_SPAN_DAYS = 358


def _pct_change(start: float, end: float) -> float:
    return round((float(end) / float(start) - 1) * 100, 2)


def _calendar_return_pct(close: "pd.Series", days: int) -> Optional[float]:
    """Return since the last close on or before ``days`` calendar days before the newest one.

    ``None`` when the history does not reach back that far.
    """
    import pandas as pd

    dates = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    base = close[dates <= dates[-1] - pd.Timedelta(days=days)]
    return None if base.empty else _pct_change(base.iloc[-1], close.iloc[-1])


def _with_close(df: Optional["pd.DataFrame"]) -> Optional["pd.DataFrame"]:
    """Drop rows the vendor sent without a closing price; ``None`` when nothing is left."""
    if df is None or df.empty or "Close" not in df.columns:
        return None
    rows = df[df["Close"].notna()]
    return None if rows.empty else rows


def _store_ta_col(
    ta_df: "pd.DataFrame",
    col_prefix: str,
    key: Literal["adx", "di_plus", "di_minus", "stoch_k"],
    indicators: TechnicalIndicators,
    decimals: int = 2,
) -> None:
    """Extract the last non-null value from the first column matching col_prefix."""
    cols = [c for c in ta_df.columns if str(c).startswith(col_prefix)]
    if cols:
        val = ta_df[cols[0]].dropna()
        if not val.empty:
            indicators[key] = round(float(val.iloc[-1]), decimals)


def _classify_obv_trend(obv_change: float, price_change: float) -> str:
    """Return 'confirming', 'diverging', or 'neutral' based on OBV vs price direction."""
    if (obv_change > 0 and price_change > 0) or (obv_change < 0 and price_change < 0):
        return "confirming"
    if (obv_change > 0 and price_change < 0) or (obv_change < 0 and price_change > 0):
        return "diverging"
    return "neutral"


def _compute_tech_score(indicators: TechnicalIndicators) -> float:
    """Return a 0-10 composite buy-signal score from computed indicators."""
    score = 0.0
    possible = 0.0

    # RSI: room to run scores higher than overbought
    rsi = indicators.get("rsi_14")
    if rsi is not None:
        possible += 2.0
        score += 2.0 if rsi < 60 else (1.0 if rsi < 70 else 0.0)

    # MACD histogram positive = bullish momentum
    macd_hist = indicators.get("macd_histogram")
    if macd_hist is not None:
        possible += 1.5
        score += 1.5 if macd_hist > 0 else 0.0

    # ADX trend strength + directional bias
    adx = indicators.get("adx")
    di_plus = indicators.get("di_plus")
    di_minus = indicators.get("di_minus")
    if adx is not None and di_plus is not None and di_minus is not None:
        possible += 2.0
        if adx > 25 and di_plus > di_minus:
            score += 2.0
        elif adx > 20 and di_plus > di_minus:
            score += 1.0

    # MFI: money flow not yet exhausted
    mfi = indicators.get("mfi_14")
    if mfi is not None:
        possible += 1.5
        score += 1.5 if mfi < 60 else (0.5 if mfi < 75 else 0.0)

    # OBV: volume confirming price direction
    obv_trend = indicators.get("obv_trend")
    if obv_trend is not None:
        possible += 1.5
        if obv_trend == "confirming":
            score += 1.5
        elif obv_trend == "diverging":
            score -= 1.0

    # CMF: Chaikin Money Flow direction
    cmf = indicators.get("cmf_20")
    if cmf is not None:
        possible += 0.5
        score += 0.5 if cmf > 0.1 else (-0.5 if cmf < -0.05 else 0.0)

    return round(max(0.0, min(10.0, score / possible * 10)) if possible > 0 else 0.0, 2)


def _add_trend_indicators(
    ta: ModuleType, df: "pd.DataFrame", indicators: TechnicalIndicators
) -> None:
    """RSI, SMA 20/50, MACD and Bollinger Bands from the close series."""
    # Relative strength index, 14 periods
    rsi = ta.rsi(df["Close"], length=14)
    if rsi is not None and not rsi.empty:
        indicators["rsi_14"] = round(float(rsi.iloc[-1]), 2)

    # Simple moving averages, 20 and 50 periods
    sma20 = ta.sma(df["Close"], length=20)
    if sma20 is not None and not sma20.empty:
        indicators["sma_20"] = round(float(sma20.iloc[-1]), 4)
    sma50 = ta.sma(df["Close"], length=50)
    if sma50 is not None and len(sma50.dropna()) > 0:
        indicators["sma_50"] = round(float(sma50.dropna().iloc[-1]), 4)

    # MACD - use dropna to skip warm-up NaN rows
    macd_df = ta.macd(df["Close"])
    if macd_df is not None and not macd_df.empty:
        macd_clean = macd_df.dropna()
        if not macd_clean.empty:
            # pandas-ta col order: MACD line (0), histogram (1), signal line (2)
            indicators["macd"] = round(float(macd_clean.iloc[-1, 0]), 4)
            indicators["macd_histogram"] = round(float(macd_clean.iloc[-1, 1]), 4)
            indicators["macd_signal"] = round(float(macd_clean.iloc[-1, 2]), 4)

    # Bollinger Bands
    bb = ta.bbands(df["Close"], length=20)
    if bb is not None and not bb.empty:
        # pandas-ta col order: BBL lower (0), BBM middle (1), BBU upper (2)
        indicators["bb_lower"] = round(float(bb.iloc[-1, 0]), 4)
        indicators["bb_middle"] = round(float(bb.iloc[-1, 1]), 4)
        indicators["bb_upper"] = round(float(bb.iloc[-1, 2]), 4)


def _add_volume_trend_and_price(df: "pd.DataFrame", indicators: TechnicalIndicators) -> None:
    # Volume trend (last 5 days avg vs prior 5 days avg)
    if len(df) >= 10:
        recent_vol = df["Volume"].iloc[-5:].mean()
        prior_vol = df["Volume"].iloc[-10:-5].mean()
        if prior_vol > 0:
            vol_change = (recent_vol / prior_vol - 1) * 100
            indicators["volume_trend_pct"] = round(float(vol_change), 2)

    # 52-week position (approx from 30d data - just show where price sits)
    indicators["current_price"] = round(float(df["Close"].iloc[-1]), 4)


def _add_adx(ta: ModuleType, df: "pd.DataFrame", indicators: TechnicalIndicators) -> None:
    """ADX(14), DI+, DI-."""
    adx_df = ta.adx(df["High"], df["Low"], df["Close"], length=14)
    if adx_df is not None and not adx_df.empty:
        _store_ta_col(adx_df, "ADX_", "adx", indicators)
        _store_ta_col(adx_df, "DMP_", "di_plus", indicators)
        _store_ta_col(adx_df, "DMN_", "di_minus", indicators)


def _add_mfi(ta: ModuleType, df: "pd.DataFrame", indicators: TechnicalIndicators) -> None:
    """Money flow index, 14 periods."""
    mfi = ta.mfi(df["High"], df["Low"], df["Close"], df["Volume"], length=14)
    if mfi is not None and not mfi.empty:
        val = mfi.dropna()
        if not val.empty:
            indicators["mfi_14"] = round(float(val.iloc[-1]), 2)


def _add_stoch(ta: ModuleType, df: "pd.DataFrame", indicators: TechnicalIndicators) -> None:
    """Stochastic oscillator %K, 14 periods smoothed by 3."""
    stoch_df = ta.stoch(df["High"], df["Low"], df["Close"], k=14, d=3)
    if stoch_df is not None and not stoch_df.empty:
        _store_ta_col(stoch_df, "STOCHk_", "stoch_k", indicators)


def _add_cmf(ta: ModuleType, df: "pd.DataFrame", indicators: TechnicalIndicators) -> None:
    """Chaikin money flow, 20 periods."""
    cmf = ta.cmf(df["High"], df["Low"], df["Close"], df["Volume"], length=20)
    if cmf is not None and not cmf.empty:
        val = cmf.dropna()
        if not val.empty:
            indicators["cmf_20"] = round(float(val.iloc[-1]), 4)


def _add_obv_trend(ta: ModuleType, df: "pd.DataFrame", indicators: TechnicalIndicators) -> None:
    """OBV trend: compare 10d window change vs price."""
    close = df["Close"]
    obv = (np.sign(close.diff()).fillna(0) * df["Volume"]).cumsum()
    if len(obv) >= 10:
        indicators["obv_trend"] = _classify_obv_trend(
            obv.iloc[-1] - obv.iloc[-10],
            close.iloc[-1] - close.iloc[-10],
        )


def _add_vol_ratio_20d(ta: ModuleType, df: "pd.DataFrame", indicators: TechnicalIndicators) -> None:
    if len(df) >= 20:
        vol_mean_20 = df["Volume"].rolling(20).mean().iloc[-1]
        if vol_mean_20 > 0:
            indicators["vol_ratio_20d"] = round(float(df["Volume"].iloc[-1] / vol_mean_20), 4)


def _add_returns(ta: ModuleType, df: "pd.DataFrame", indicators: TechnicalIndicators) -> None:
    """ret_5d_pct / ret_20d_pct, over trading days like the other indicators."""
    close = df["Close"]
    if len(close) > 5:
        indicators["ret_5d_pct"] = _pct_change(close.iloc[-6], close.iloc[-1])
    if len(close) > 20:
        indicators["ret_20d_pct"] = _pct_change(close.iloc[-21], close.iloc[-1])


def _add_tech_score(ta: ModuleType, df: "pd.DataFrame", indicators: TechnicalIndicators) -> None:
    """tech_score: 0-10 composite of everything computed before it."""
    indicators["tech_score"] = _compute_tech_score(indicators)


# Each indicator that may fail on its own without losing the others; order is result order and
# tech_score stays last because it reads the rest.
_GUARDED_INDICATORS = (
    ("ADX", _add_adx),
    ("MFI", _add_mfi),
    ("Stochastic", _add_stoch),
    ("CMF", _add_cmf),
    ("OBV trend", _add_obv_trend),
    ("vol_ratio_20d", _add_vol_ratio_20d),
    ("Return", _add_returns),
    ("tech_score", _add_tech_score),
)


class YFinanceFundamentalsAdapter:
    """yfinance-backed ``FundamentalsProvider`` implementation."""

    # Class-level cache of sector-ETF returns as (stored at, returns), shared by every instance.
    _sector_etf_cache: dict[str, tuple[float, dict[str, float]]] = {}

    def __init__(self, timeout: int = ENRICHER_TIMEOUT_SECONDS) -> None:
        self._timeout = timeout

    def get_fundamentals(self, symbol: str) -> dict[str, JsonValue]:
        """Fetch key financial stats via yfinance ``.info`` + statements."""
        try:
            import yfinance as yf

            ticker = yf.Ticker(symbol)
            info = ticker.info or {}

            financial_data: dict[str, JsonValue] = {
                "current_price": info.get("currentPrice") or info.get("regularMarketPrice"),
                "market_cap": info.get("marketCap"),
                "pe_ratio": info.get("trailingPE"),
                "forward_pe": info.get("forwardPE"),
                "eps": info.get("trailingEps"),
                "beta": info.get("beta"),
                "dividend_yield": info.get("dividendYield"),
                "52w_high": info.get("fiftyTwoWeekHigh"),
                "52w_low": info.get("fiftyTwoWeekLow"),
                "50d_avg": info.get("fiftyDayAverage"),
                "200d_avg": info.get("twoHundredDayAverage"),
                "volume": info.get("volume"),
                "avg_volume": info.get("averageVolume"),
                # Gap 2: Extended valuation metrics
                "price_to_book": info.get("priceToBook"),
                "ev_to_ebitda": info.get("enterpriseToEbitda"),
                "peg_ratio": info.get("pegRatio"),
                "profit_margin": info.get("profitMargins"),
                "operating_margin": info.get("operatingMargins"),
                "gross_margin": info.get("grossMargins"),
                "roe": info.get("returnOnEquity"),
                "roa": info.get("returnOnAssets"),
                "debt_to_equity": info.get("debtToEquity"),
                "current_ratio": info.get("currentRatio"),
                "free_cash_flow": info.get("freeCashflow"),
                "revenue_growth": info.get("revenueGrowth"),
                "earnings_growth": info.get("earningsGrowth"),
                # Gap 4: Short interest
                "short_percent_of_float": info.get("shortPercentOfFloat"),
            }

            # Income statement summary - annual
            try:
                fin = ticker.financials
                if fin is not None and not fin.empty:
                    latest = fin.iloc[:, 0]
                    financial_data["annual_period_end"] = str(fin.columns[0].date())
                    financial_data["annual_revenue"] = latest.get("Total Revenue")
                    financial_data["annual_net_income"] = latest.get("Net Income")
                    financial_data["annual_gross_profit"] = latest.get("Gross Profit")
                    financial_data["annual_operating_income"] = latest.get("Operating Income")
            except vendor_errors(*YFINANCE_EXCEPTION_NAMES) as exc:
                logger.debug("Annual income statement fetch failed for %s: %s", symbol, exc)

            # Income statement summary - quarterly
            try:
                qfin = ticker.quarterly_financials
                if qfin is not None and not qfin.empty:
                    latest_q = qfin.iloc[:, 0]
                    financial_data["quarterly_period_end"] = str(qfin.columns[0].date())
                    financial_data["quarterly_revenue"] = latest_q.get("Total Revenue")
                    financial_data["quarterly_net_income"] = latest_q.get("Net Income")
                    financial_data["quarterly_gross_profit"] = latest_q.get("Gross Profit")
                    financial_data["quarterly_operating_income"] = latest_q.get("Operating Income")
            except vendor_errors(*YFINANCE_EXCEPTION_NAMES) as exc:
                logger.debug("Quarterly income statement fetch failed for %s: %s", symbol, exc)

            # Balance sheet highlights - annual
            try:
                bs = ticker.balance_sheet
                if bs is not None and not bs.empty:
                    latest_bs = bs.iloc[:, 0]
                    financial_data["annual_bs_period_end"] = str(bs.columns[0].date())
                    financial_data["annual_total_assets"] = latest_bs.get("Total Assets")
                    financial_data["annual_total_debt"] = latest_bs.get("Total Debt")
                    financial_data["annual_cash"] = latest_bs.get("Cash And Cash Equivalents")
            except vendor_errors(*YFINANCE_EXCEPTION_NAMES) as exc:
                logger.debug("Annual balance sheet fetch failed for %s: %s", symbol, exc)

            # Balance sheet highlights - quarterly
            try:
                qbs = ticker.quarterly_balance_sheet
                if qbs is not None and not qbs.empty:
                    latest_qbs = qbs.iloc[:, 0]
                    financial_data["quarterly_bs_period_end"] = str(qbs.columns[0].date())
                    financial_data["quarterly_total_assets"] = latest_qbs.get("Total Assets")
                    financial_data["quarterly_total_debt"] = latest_qbs.get("Total Debt")
                    financial_data["quarterly_cash"] = latest_qbs.get("Cash And Cash Equivalents")
            except vendor_errors(*YFINANCE_EXCEPTION_NAMES) as exc:
                logger.debug("Quarterly balance sheet fetch failed for %s: %s", symbol, exc)

            return financial_data
        except vendor_errors(*YFINANCE_EXCEPTION_NAMES) as exc:
            logger.warning("WebDataEnricher: financial data failed for %s: %s", symbol, exc)
            return {}

    def get_price_history(self, symbol: str) -> Optional["pd.DataFrame"]:
        """Fetch price history via yfinance (period from constants, default 1y)."""
        try:
            import yfinance as yf

            ticker = yf.Ticker(symbol)
            df = ticker.history(period=ENRICHER_PRICE_HISTORY_PERIOD, timeout=self._timeout)
            return _with_close(df)
        except vendor_errors(*YFINANCE_EXCEPTION_NAMES) as exc:
            logger.warning("WebDataEnricher: price history failed for %s: %s", symbol, exc)
            return None

    @staticmethod
    def summarize_price_history(
        df: Optional["pd.DataFrame"], days_per_year: int = 252
    ) -> dict[str, JsonValue]:
        """Summarize price history into a compact dict.

        ``days_per_year`` is how many daily closes a year of this market has.
        """
        df = _with_close(df)
        if df is None:
            return {}
        try:
            close = df["Close"]
            summary: dict[str, JsonValue] = {
                "period_start": str(df.index[0].date()),
                "period_end": str(df.index[-1].date()),
                "open": round(float(close.iloc[0]), 4),
                "close": round(float(close.iloc[-1]), 4),
                "high": round(float(df["High"].max()), 4),
                "low": round(float(df["Low"].min()), 4),
                "avg_volume": int(df["Volume"].mean()),
            }

            # Return from period_start to period_end
            summary["period_return_pct"] = _pct_change(close.iloc[0], close.iloc[-1])

            return_90d = _calendar_return_pct(close, 90)
            if return_90d is not None:
                summary["return_90d_pct"] = return_90d

            # A shorter history (new listing, as-of cut) has no 1y return
            if (close.index[-1].date() - close.index[0].date()).days >= _FULL_YEAR_SPAN_DAYS:
                summary["return_1y_pct"] = summary["period_return_pct"]

            # Annualized volatility
            daily_returns = close.pct_change().dropna()
            if len(daily_returns) > 1:
                annual_vol = float(daily_returns.std() * np.sqrt(days_per_year) * 100)
                summary["annualized_volatility_pct"] = round(annual_vol, 2)

            # Max drawdown
            cummax = close.cummax()
            drawdown = (close - cummax) / cummax
            summary["max_drawdown_pct"] = round(float(drawdown.min() * 100), 2)

            # Monthly returns (last 6 months)
            try:
                monthly = close.resample("ME").last().pct_change().dropna()
                if len(monthly) > 0:
                    recent_months = monthly.tail(6)
                    summary["monthly_returns"] = {
                        str(dt.date()): round(float(v * 100), 2) for dt, v in recent_months.items()
                    }
            except PANDAS_COMPUTE_ERRORS:
                pass

            return summary
        except PANDAS_COMPUTE_ERRORS:
            return {}

    def get_technical_indicators(self, df: Optional["pd.DataFrame"]) -> TechnicalIndicators:
        """Compute technical indicators via pandas-ta on price history."""
        df = _with_close(df)
        if df is None:
            return {}
        try:
            import pandas_ta as ta

            indicators: TechnicalIndicators = {}
            _add_trend_indicators(ta, df, indicators)
            _add_volume_trend_and_price(df, indicators)
            for label, add_indicator in _GUARDED_INDICATORS:
                try:
                    add_indicator(ta, df, indicators)
                except PANDAS_COMPUTE_ERRORS as exc:
                    logger.debug("%s computation failed: %s", label, exc)

            return indicators
        except ImportError as exc:
            logger.warning("WebDataEnricher: technical indicators failed: %s", exc)
            return {}
        except PANDAS_COMPUTE_ERRORS as exc:
            logger.warning("WebDataEnricher: technical indicators failed: %s", exc)
            return {}

    def get_sector(self, symbol: str) -> dict[str, JsonValue]:
        """Fetch sector momentum data: sector ETF vs S&P 500 relative strength."""
        try:
            import yfinance as yf

            ticker = yf.Ticker(symbol)
            info = ticker.info or {}
            sector = info.get("sector")
            industry = info.get("industry")
            if not sector:
                return {}

            sector_etf = ENRICHER_SECTOR_ETF_MAP.get(sector)
            if not sector_etf:
                logger.debug("No sector ETF mapping for sector: %s", sector)
                return {"sector": sector, "industry": industry}

            result: dict[str, JsonValue] = {
                "sector": sector,
                "industry": industry,
                "sector_etf": sector_etf,
            }

            # Fetch sector ETF returns (cached)
            etf_data = self.get_sector_etf_returns(sector_etf)
            result.update(etf_data)

            # Fetch S&P 500 returns (cached under "^GSPC")
            sp_data = self.get_sector_etf_returns("^GSPC")
            if sp_data:
                result["sp500_30d_return"] = sp_data.get("sector_30d_return")
                result["sp500_90d_return"] = sp_data.get("sector_90d_return")

                # Relative strength = sector - S&P
                s30 = etf_data.get("sector_30d_return")
                sp30 = sp_data.get("sector_30d_return")
                if s30 is not None and sp30 is not None:
                    result["relative_strength_30d"] = round(s30 - sp30, 2)

                s90 = etf_data.get("sector_90d_return")
                sp90 = sp_data.get("sector_90d_return")
                if s90 is not None and sp90 is not None:
                    result["relative_strength_90d"] = round(s90 - sp90, 2)

            return result
        except vendor_errors(*YFINANCE_EXCEPTION_NAMES) as exc:
            logger.warning("WebDataEnricher: sector data failed for %s: %s", symbol, exc)
            return {}

    def get_sector_etf_returns(self, etf_symbol: str) -> dict[str, float]:
        """Fetch 30d and 90d returns for an ETF, with class-level caching."""
        cached = YFinanceFundamentalsAdapter._sector_etf_cache.get(etf_symbol)
        if cached is not None and time.monotonic() - cached[0] <= ENRICHER_CACHE_TTL_SECONDS:
            return cached[1]

        try:
            import yfinance as yf

            ticker = yf.Ticker(etf_symbol)
            df = _with_close(ticker.history(period="6mo", timeout=self._timeout))
            data: dict[str, float] = {}
            if df is not None:
                for days in (30, 90):
                    value = _calendar_return_pct(df["Close"], days)
                    if value is not None:
                        data[f"sector_{days}d_return"] = value

            YFinanceFundamentalsAdapter._sector_etf_cache[etf_symbol] = (time.monotonic(), data)
            return data
        except vendor_errors(*YFINANCE_EXCEPTION_NAMES) as exc:
            logger.warning("WebDataEnricher: sector ETF returns failed for %s: %s", etf_symbol, exc)
            return {}

    def get_institutional(self, symbol: str) -> dict[str, JsonValue]:
        """Fetch institutional holdings and ownership data from yfinance."""
        try:
            import yfinance as yf

            ticker = yf.Ticker(symbol)
            info = ticker.info or {}

            result: dict[str, JsonValue] = {
                "institutional_ownership_pct": info.get("heldPercentInstitutions"),
                "insider_ownership_pct": info.get("heldPercentInsiders"),
                "short_interest_pct": info.get("shortPercentOfFloat"),
            }

            # Top 5 institutional holders
            try:
                holders_df = ticker.institutional_holders
                if holders_df is not None and not holders_df.empty:
                    top_holders: list[JsonValue] = []
                    for _, row in holders_df.head(5).iterrows():
                        holder: dict[str, JsonValue] = {
                            "name": str(row.get("Holder", "")),
                            "shares": int(row.get("Shares", 0)),
                        }
                        pct = row.get("% Out")
                        if pct is not None:
                            holder["pct_held"] = round(float(pct), 4)
                        date_reported = row.get("Date Reported")
                        if date_reported is not None:
                            holder["date_reported"] = str(date_reported)
                        top_holders.append(holder)
                    result["top_holders"] = top_holders
            except vendor_errors(*YFINANCE_EXCEPTION_NAMES) as exc:
                logger.debug("Institutional holders fetch failed for %s: %s", symbol, exc)

            return result
        except vendor_errors(*YFINANCE_EXCEPTION_NAMES) as exc:
            logger.warning("WebDataEnricher: institutional data failed for %s: %s", symbol, exc)
            return {}

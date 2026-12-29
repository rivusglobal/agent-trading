"""Thin per-dataset vendor calls (akshare lazy-imported; EM datacenter over HTTP), all
throttled. Each fetcher returns a DataFrame with the normalised English columns the
store/PIT readers use.

Research-only: vendor terms forbid redistribution. EM push2/push2his endpoints are
blocked from the runner, so ``stock_zh_a_hist`` / spot_em are not used.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from rivus.adapters.akshare.ashare_pit.constant import (
    EXCHANGE_PREFIX,
    PQ_AS_ANNOUNCED,
    PQ_FIRST_NOTICE,
)
from rivus.adapters.akshare.ashare_pit.throttle import Throttle

EM_DATACENTER_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
EM_DIVIDEND_COLUMNS = (
    "SECURITY_CODE,REPORT_DATE,NOTICE_DATE,PLAN_NOTICE_DATE,EX_DIVIDEND_DATE,"
    "PRETAX_BONUS_RMB,BONUS_RATIO,IT_RATIO,ASSIGN_PROGRESS"
)
EM_EPS_COLUMNS = (
    "SECURITY_CODE,REPORTDATE,NOTICE_DATE,UPDATE_DATE,BASIC_EPS,PARENT_NETPROFIT,SJLTZ,YSTZ"
)


def split_symbol(symbol: str) -> tuple[str, str]:
    code, exchange = symbol.split(".")
    return code, exchange


def sina_symbol(symbol: str) -> str:
    code, exchange = split_symbol(symbol)
    return f"{EXCHANGE_PREFIX[exchange]}{code}"


def _date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.strftime("%Y-%m-%d")


def _numeric(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Vendors return some numbers as strings; unparseable cells become NaN."""
    for col in cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def _pick(frame: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Rename vendor columns to ours; a missing vendor column fails loudly (KeyError)."""
    return frame[list(mapping)].rename(columns=mapping)


def _with_symbol(codes: pd.Series, exchange: str) -> pd.Series:
    return codes.astype(str).str.zfill(6) + "." + exchange


class Vendors:
    def __init__(
        self,
        throttle: Throttle | None = None,
        ak: object | None = None,
        http_get: Callable[..., Any] | None = None,
    ) -> None:
        self.throttle = throttle or Throttle()
        self._ak = ak
        self._http_get = http_get

    def _akshare(self) -> object:
        if self._ak is None:
            import akshare  # optional dependency: absent in prod images

            self._ak = akshare
        return self._ak

    def _call(self, name: str, **kwargs: str) -> pd.DataFrame:
        return self.throttle.call(getattr(self._akshare(), name), **kwargs)

    def fetch(self, dataset: str, key: str, start: str, end: str) -> pd.DataFrame:
        return getattr(self, f"_{dataset}")(key, start, end)

    def _listing_sh(self, key: str, start: str, end: str) -> pd.DataFrame:
        raw = self._call("stock_info_sh_name_code")
        out = _pick(raw, {"证券代码": "symbol", "上市日期": "list_date"})
        out["symbol"] = _with_symbol(out["symbol"], "SH")
        out["list_date"] = _date(out["list_date"])
        return out

    def _listing_sz(self, key: str, start: str, end: str) -> pd.DataFrame:
        raw = self._call("stock_info_sz_name_code", symbol="A股列表")
        out = _pick(raw, {"A股代码": "symbol", "A股上市日期": "list_date"})
        out["symbol"] = _with_symbol(out["symbol"], "SZ")
        out["list_date"] = _date(out["list_date"])
        return out

    def _delist_sh(self, key: str, start: str, end: str) -> pd.DataFrame:
        raw = self._call("stock_info_sh_delist")
        # akshare's SSE delist table has only 暂停上市日期 (no 终止上市日期); it is used as the
        # delist date. Suspension of listing is not termination, so coverage flags
        # ``sh_delist_date_before_last_bar`` whenever a raw bar exists on/after it.
        out = _pick(
            raw, {"公司代码": "symbol", "上市日期": "list_date", "暂停上市日期": "delist_date"}
        )
        out["symbol"] = _with_symbol(out["symbol"], "SH")
        out["list_date"] = _date(out["list_date"])
        out["delist_date"] = _date(out["delist_date"])
        return out.drop_duplicates()

    def _delist_sz(self, key: str, start: str, end: str) -> pd.DataFrame:
        raw = self._call("stock_info_sz_delist", symbol="终止上市公司")
        out = _pick(
            raw, {"证券代码": "symbol", "上市日期": "list_date", "终止上市日期": "delist_date"}
        )
        out["symbol"] = _with_symbol(out["symbol"], "SZ")
        out["list_date"] = _date(out["list_date"])
        out["delist_date"] = _date(out["delist_date"])
        return out.drop_duplicates()

    def _names_sz(self, key: str, start: str, end: str) -> pd.DataFrame:
        raw = self._call("stock_info_sz_change_name", symbol="简称变更")
        after = [c for c in raw.columns if "变更后" in c]
        if not after:
            raise KeyError(f"no 变更后 name column in {list(raw.columns)}")
        out = raw.rename(
            columns={"证券代码": "symbol", "变更日期": "change_date", after[0]: "name"}
        )
        out = out[["symbol", "change_date", "name"]].copy()
        out["symbol"] = _with_symbol(out["symbol"], "SZ")
        out["change_date"] = _date(out["change_date"])
        return out

    def _names_sh(self, key: str, start: str, end: str) -> pd.DataFrame:
        code, _ = split_symbol(key)
        raw = self._call("stock_info_change_name", symbol=code)
        if raw.shape[1] == 0 or raw.empty:  # no former names: ingest records reason "empty"
            return pd.DataFrame()
        return pd.DataFrame({"symbol": key, "name": raw.iloc[:, 0].astype(str)})  # undated

    def _suspensions(self, key: str, start: str, end: str) -> pd.DataFrame:
        # stock_tfp_em(date=D) returns suspension EVENTS whose period reaches D or later (not
        # "suspended on D"), so one call with date=start yields every event relevant to the window.
        raw = self._call("stock_tfp_em", date=start.replace("-", ""))
        out = _pick(
            raw,
            {
                "代码": "code",
                "名称": "name",
                "停牌时间": "start_date",
                "停牌截止时间": "end_date",
                "停牌期限": "duration",
                "停牌原因": "reason",
                "预计复牌时间": "expected_resume",
            },
        )
        out["code"] = out["code"].astype(str).str.zfill(6)
        for col in ("start_date", "end_date", "expected_resume"):
            out[col] = _date(out[col])  # NaT/None -> NaN: end_date NaN = open-ended
        return out

    def _raw_price(self, key: str, start: str, end: str) -> pd.DataFrame:
        raw = self._call("stock_zh_a_hist_sina", symbol=sina_symbol(key), adjust="")
        out = raw[
            [
                "date",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "amount",
                "outstanding_share",
                "turnover",
            ]
        ].copy()
        out["date"] = _date(out["date"])
        return _numeric(
            out,
            ["open", "high", "low", "close", "volume", "amount", "outstanding_share", "turnover"],
        )

    def _hfq_factor(self, key: str, start: str, end: str) -> pd.DataFrame:
        raw = self._call("stock_zh_a_hist_sina", symbol=sina_symbol(key), adjust="hfq-factor")
        out = raw[["date", "hfq_factor"]].copy()
        out["date"] = _date(out["date"])
        return _numeric(out, ["hfq_factor"])  # Sina returns the factor as a string

    def _qfq_xcheck(self, key: str, start: str, end: str) -> pd.DataFrame:
        raw = self._call(
            "stock_zh_a_hist_tx",
            symbol=sina_symbol(key),
            start_date=start.replace("-", ""),
            end_date=end.replace("-", ""),
            adjust="qfq",
        )
        out = raw[["date", "close"]].copy()
        out["date"] = _date(out["date"])
        return _numeric(out, ["close"])

    def _valuation(self, key: str, start: str, end: str) -> pd.DataFrame:
        raw = self._call("stock_value_em", symbol=split_symbol(key)[0])
        out = _pick(
            raw,
            {
                "数据日期": "date",
                "当日收盘价": "close",
                "总市值": "total_mv",
                "流通市值": "float_mv",
                "总股本": "total_shares",
                "流通股本": "float_shares",
                "PE(TTM)": "pe_ttm",
                "PEG值": "peg",
            },
        )
        out["date"] = _date(out["date"])
        return _numeric(
            out, ["close", "total_mv", "float_mv", "total_shares", "float_shares", "pe_ttm", "peg"]
        )

    def _em_rows(self, report: str, columns: str, key: str, sort: str) -> pd.DataFrame:
        """EM datacenter report rows for one SECURITY_CODE (empty frame when none)."""
        params = {
            "reportName": report,
            "columns": columns,
            "filter": f'(SECURITY_CODE="{split_symbol(key)[0]}")',
            "pageNumber": 1,
            "pageSize": 500,
            "sortColumns": sort,
            "sortTypes": -1,
        }
        payload = self.throttle.call(self._get_json, EM_DATACENTER_URL, params)
        result = payload.get("result")
        return pd.DataFrame(result["data"]) if result else pd.DataFrame()

    def _dividends(self, key: str, start: str, end: str) -> pd.DataFrame:
        """EM RPT_SHAREBONUS_DET: one row per fiscal-period distribution, implemented rows only."""
        raw = self._em_rows("RPT_SHAREBONUS_DET", EM_DIVIDEND_COLUMNS, key, "REPORT_DATE")
        if raw.empty:
            return raw
        out = _pick(
            raw,
            {
                "REPORT_DATE": "report_date",
                "NOTICE_DATE": "notice_date",
                "PLAN_NOTICE_DATE": "plan_notice_date",
                "EX_DIVIDEND_DATE": "ex_date",
                "PRETAX_BONUS_RMB": "cash_per_10",
                "BONUS_RATIO": "bonus_per_10",
                "IT_RATIO": "transfer_per_10",
                "ASSIGN_PROGRESS": "progress",
            },
        )
        out = out[out["progress"] == "实施分配"].copy()  # plans (预案) have no ex-date / cash yet
        for col in ("report_date", "notice_date", "plan_notice_date", "ex_date"):
            out[col] = _date(out[col])
        out = _numeric(out, ["cash_per_10", "bonus_per_10", "transfer_per_10"])
        out[["bonus_per_10", "transfer_per_10"]] = out[["bonus_per_10", "transfer_per_10"]].fillna(
            0.0
        )
        return out

    def _eps(self, key: str, start: str, end: str) -> pd.DataFrame:
        raw = self._em_rows("RPT_LICO_FN_CPD", EM_EPS_COLUMNS, key, "REPORTDATE")
        if raw.empty:
            return raw
        out = _pick(
            raw,
            {
                "REPORTDATE": "report_date",
                "NOTICE_DATE": "notice_date",
                "UPDATE_DATE": "update_date",
                "BASIC_EPS": "basic_eps",
                "PARENT_NETPROFIT": "parent_netprofit",
                "SJLTZ": "sjltz",
                "YSTZ": "ystz",
            },
        )
        for col in ("report_date", "notice_date", "update_date"):
            out[col] = _date(out[col])  # NOTICE_DATE is the first announcement
        # EM serves the latest value under the first notice date: may be restated (update_date
        # later)
        out["pit_quality"] = (out["update_date"] > out["notice_date"]).map(
            {True: PQ_FIRST_NOTICE, False: PQ_AS_ANNOUNCED}
        )
        return _numeric(out, ["basic_eps", "parent_netprofit", "sjltz", "ystz"])

    def _get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        if self._http_get is None:
            import requests  # lazy: only the live EM call needs it

            self._http_get = requests.get
        response = self._http_get(
            url, params=params, timeout=15, headers={"User-Agent": "Mozilla/5.0"}
        )
        response.raise_for_status()
        return response.json()

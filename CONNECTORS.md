# Connectors

Everything under `rivus/adapters/`. The state comes from the code and the offline
tests, not from promises. Only Binance.US price bars and Yahoo Finance US equity
daily bars (`YFinanceEquityBarFetchSource`) were run against the real service while
preparing this release; the other connectors have offline tests at most. Most
connectors need `pip install -e '.[adapters]'`. Start a script with `compose_local()`
(from `rivus_sdk.local`) before using one.

| State | Meaning |
|---|---|
| Works | Run against the real service for this release |
| Partly done | Part is missing or has a known fault, named in the row |
| Untested by us | Not run against the real service by us; offline tests only unless the row says none |

Every trading connector implements one interface, `ExchangeAdapter` in `rivus/core/trading/live/execution_engine.py` (`submit_order`, `cancel_order`, `get_order_status`, `get_positions`, `get_fills`), so you or your AI agent have a clear contract to follow when adding one.

## Exchanges and brokers

| Connector | Covers | Key | State |
|---|---|---|---|
| `binance` | Spot and futures market data | No | Works for Binance.US spot bars; the rest untested by us |
| `okx` | Market data, history, funding, live orders, tokenized stock perps seed (361 symbols) | Orders only (`OKX_API_KEY`, `OKX_SECRET_KEY`, `OKX_PASSPHRASE`) | Partly done: a live feed used on its own does not backfill missed events without a gap-recovery callback; opt-in `simulated=True` header support for demo mode is not yet verified against a live OKX demo key |
| `coinbase` | Market data, live orders | Yes (`COINBASE_API_KEY`, `COINBASE_API_SECRET`) | Untested by us |
| `alpaca` | US stock data, account, orders | Yes (`ALPACA_KEY`, `ALPACA_SECRET`) | Untested by us |
| `robinhood` | Market data, account view, orders | Your account token | Untested by us |
| `bybit` | Venue rules only | No | Partly done: no data or orders |
| `gate` | Perpetual bars and funding | No | Untested by us; no tests of bars or funding |
| `hyperliquid` | Perpetual bars and funding | No | Untested by us; no tests of bars or funding |
| `lighter` | Perpetual bars and funding | No | Untested by us; no tests of bars or funding |
| `deribit` | Options and volatility index | No | Untested by us; no tests of options |
| `trading` | Connection checks for the above | The venue's | Untested by us |

## Prediction markets and sports

| Connector | Covers | Key | State |
|---|---|---|---|
| `polymarket` | Market data, history, orders | Orders only (`POLY_PRIVATE_KEY`, `POLY_FUNDER_ADDRESS`, optional `POLY_SIGNATURE_TYPE`) | Untested by us; `POLY_*` env vars must be exported in the process environment |
| `polymarket_us` | Market data, orders | Orders only | Untested by us |
| `kalshi` | Sports odds data only | Orders only | Partly done: the order connector is unfinished and does not work; data untested by us |
| `espn` | Scores, odds, play by play | No | Untested by us |
| `nflverse` | NFL injury reports | No | Untested by us |
| `open_meteo` | Game-day weather forecasts | Optional (`OPEN_METEO_API_KEY`) | Untested by us |

## Stocks, filings and the economy

| Connector | Covers | Key | State |
|---|---|---|---|
| `sec` | Filings, insider trades, fund holdings | Your own contact (`SEC_XBRL_USER_AGENT`) | Partly done: no fund holdings before 2019; untested by us |
| `fred` | US economic series | Yes (`FRED_API_KEY`) | Untested by us; `get_macro` defaults to `strict=False` (empty/partial result with warnings on series errors), pass `strict=True` to raise `FredMacroError` |
| `macro` | Releases from BLS, BEA, Census, the Federal Reserve | No | Untested by us |
| `tiingo` | US stock prices and statements | Yes (`TIINGO_KEY`) | Untested by us |
| `polygon` | US stock reference and fundamentals | Yes (`POLYGON_API_KEY`) | Untested by us |
| `massive` | US stock bars | Yes | Untested by us |
| `twelve_data` | US stock bars | Yes | Untested by us |
| `databento` | Trades and depth history | Yes (`DATABENTO_KEY`), paid | Untested by us |
| `yfinance` | Stock prices and fundamentals | No | Works for US equity daily bars (`YFinanceEquityBarFetchSource`); intraday and fundamentals untested by us |
| `finnhub` | Company data and news | Yes (`FINNHUB_API_KEY`) | Untested by us |
| `fmp` | Earnings call transcripts | Yes (`FMP_API_KEY`) | Untested by us |
| `intrinio` | News sentiment | Yes (`INTRINIO_API_KEY`) | Untested by us |
| `finra` | Short interest | No | Partly done: build the symbol history first (`scripts/build_finra_symbol_history.py`); untested by us |
| `openfigi` | Instrument identifiers | Optional (`OPENFIGI_API_KEY`) | Untested by us |
| `orats` | Options implied volatility | Yes (`ORATS_TOKEN`) | Partly done: the download is not written |

## China

| Connector | Covers | Key | State |
|---|---|---|---|
| `akshare` | China A-share bars and fundamentals | No | Partly done: does not run from the declared install; no tests of bars or fundamentals |
| `tencent` | China A-share bars and statements | No | Untested by us |
| `tushare` | China A-share data | Yes (`TUSHARE_TOKEN`) | Untested by us |

## Social, crypto wallets and storage

| Connector | Covers | Key | State |
|---|---|---|---|
| `reddit` | Posts | Yes | Partly done: does not run from the declared install; no tests |
| `twitter` | Posts | Yes (`TWITTER_BEARER_TOKEN`) | Partly done: does not run from the declared install; no tests |
| `gnews` | News headlines | No | Partly done: does not run from the declared install; no tests |
| `fear_greed` | Crypto fear and greed index | No | Untested by us; no tests |
| `walletexplorer` | Exchange wallet flows | No | Untested by us; no tests |
| `aws` | S3 storage | AWS credentials | Untested by us; no tests |
| `azure` | Blob storage | Azure credentials | Untested by us |
| `nats` | Publishing bars between processes | A NATS server | Partly done: does not run from the declared install |

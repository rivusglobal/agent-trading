"""Add US listings from the SEC's company list to ``us_equity_seed.csv``.

Download https://www.sec.gov/files/company_tickers_exchange.json yourself (the SEC asks for a
``User-Agent`` that names you), then:

    python -m rivus.adapters.sec.build_us_equity_seed company_tickers_exchange.json

Rows already in the seed are kept. The SEC list has no security type and no listing dates: added
rows are ``STOCK`` (mark ETFs by hand) and cannot support a survivorship-safe backtest.
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Final

from pydantic import BaseModel

from rivus.core.infra.log.third_party import quiet_third_party_loggers
from rivus.core.market_data.catalog.seed_data import _US_EQUITY_SEED_CSV

logger = logging.getLogger(__name__)

# The seed's one-letter codes. Over-the-counter and unlisted companies are left out.
_EXCHANGE_CODES: Final[dict[str | None, str]] = {"Nasdaq": "Q", "NYSE": "N", "CBOE": "Z"}


class _SecCompanyList(BaseModel):
    fields: tuple[str, str, str, str]
    data: list[tuple[int, str, str, str | None]]


def add_sec_listings(source: Path, seed: Path) -> int:
    """Append to ``seed`` every exchange-listed ticker of ``source`` it lacks; return the count."""
    listing = _SecCompanyList.model_validate_json(source.read_bytes())
    if listing.fields != ("cik", "name", "ticker", "exchange"):
        raise ValueError(f"{source} is not the SEC company_tickers_exchange.json: {listing.fields}")
    with seed.open(newline="", encoding="utf-8") as current:
        held = {row["symbol"] for row in csv.DictReader(current)}
    added = 0
    with seed.open("a", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        for _cik, name, ticker, exchange in listing.data:
            code = _EXCHANGE_CODES.get(exchange)
            if code is None or ticker in held or "." in ticker or ":" in ticker:
                continue
            held.add(ticker)
            writer.writerow((ticker, ticker, name, "STOCK", code, "", ""))
            added += 1
    return added


def main() -> None:
    quiet_third_party_loggers()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="company_tickers_exchange.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    added = add_sec_listings(args.source, _US_EQUITY_SEED_CSV)
    logger.info("added %d symbols to %s", added, _US_EQUITY_SEED_CSV)


if __name__ == "__main__":
    main()

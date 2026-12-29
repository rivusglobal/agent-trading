"""How a user supplies the two data files that the public copy does not carry."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from rivus.adapters.finra import symbol_history
from rivus.adapters.sec.build_us_equity_seed import add_sec_listings

_HEADER = "symbol,fetch_symbol,name,security_type,exchange,listing_date,delisting_date\n"
_HELD = "AAA,AAA,Held by hand,ETF,P,,\n"


def test_sec_list_adds_only_new_exchange_listed_tickers(tmp_path: Path) -> None:
    seed = tmp_path / "seed.csv"
    seed.write_text(_HEADER + _HELD)
    source = tmp_path / "company_tickers_exchange.json"
    source.write_text(
        json.dumps(
            {
                "fields": ["cik", "name", "ticker", "exchange"],
                "data": [
                    [1, "Already held", "AAA", "NYSE"],
                    [2, "Example, Inc.", "BBB", "Nasdaq"],
                    [3, "Over the counter", "CCC", "OTC"],
                    [4, "Unlisted", "DDD", None],
                    [2, "Example, Inc.", "BBB", "Nasdaq"],
                ],
            }
        )
    )

    assert add_sec_listings(source, seed) == 1
    assert seed.read_text() == _HEADER + _HELD + 'BBB,BBB,"Example, Inc.",STOCK,Q,,\n'


def test_a_missing_finra_history_says_how_to_build_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(symbol_history, "HISTORY_PATH", tmp_path / "finra_symbol_history.csv")
    symbol_history._holds.cache_clear()

    with pytest.raises(FileNotFoundError, match="build_finra_symbol_history.py"):
        symbol_history.finra_symbol_on("AAA", date(2026, 1, 15))

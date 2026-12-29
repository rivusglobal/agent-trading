"""Check, or rebuild, the Bitcoin prices shipped for ``rivus-judge demo``.

    python scripts/check_demo_prices.py           # compare the shipped file with Binance.US
    python scripts/check_demo_prices.py --write   # rewrite the shipped file from Binance.US

Run it by hand: it needs the network, which the test suite never uses. It exits 1 and names
the first rows that differ when the shipped prices do not match the exchange.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import requests

from rivus.adapters.local.judge_demo import FIRST_BAR_OPEN, LAST_BAR_OPEN, prices_path

KLINES_URL = "https://api.binance.us/api/v3/klines"
HEADER = "open_time,open,high,low,close,volume"
SHOWN_DIFFERENCES = 5


def _plain(number: str) -> str:
    return format(Decimal(number).normalize(), "f")


def exchange_rows() -> list[str]:
    start = int(FIRST_BAR_OPEN.timestamp() * 1000)
    end = int((LAST_BAR_OPEN + timedelta(days=1)).timestamp() * 1000) - 1
    response = requests.get(
        KLINES_URL,
        params={
            "symbol": "BTCUSDT",
            "interval": "1d",
            "startTime": start,
            "endTime": end,
            "limit": 1000,
        },
        timeout=30,
    )
    response.raise_for_status()
    rows = []
    for kline in response.json():
        opened = datetime.fromtimestamp(kline[0] / 1000, tz=timezone.utc)
        rows.append(",".join([f"{opened:%Y-%m-%dT%H:%M:%SZ}", *(_plain(v) for v in kline[1:6])]))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="rewrite the shipped file")
    args = parser.parse_args()
    path = Path(prices_path())
    live = [HEADER, *exchange_rows()]
    if args.write:
        path.write_text("\n".join(live) + "\n", encoding="utf-8")
        sys.stdout.write(f"wrote {len(live) - 1} rows to {path}\n")
        return 0
    shipped = path.read_text(encoding="utf-8").splitlines()
    different = [
        (number, mine, theirs)
        for number, (mine, theirs) in enumerate(zip(shipped, live, strict=False), start=1)
        if mine != theirs
    ]
    if len(shipped) != len(live) or different:
        sys.stdout.write(f"MISMATCH: shipped {len(shipped) - 1} rows, Binance.US {len(live) - 1}\n")
        for number, mine, theirs in different[:SHOWN_DIFFERENCES]:
            sys.stdout.write(f"  line {number}: shipped {mine}\n          exchange {theirs}\n")
        return 1
    sys.stdout.write(f"OK: all {len(live) - 1} shipped daily bars match Binance.US\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

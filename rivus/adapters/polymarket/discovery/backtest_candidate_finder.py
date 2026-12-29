"""Helpers for discovering runnable historical NBA backtest candidates."""

from __future__ import annotations

from datetime import datetime


def infer_season_from_date(backtest_date: str) -> str:
    """Infer NBA season string from YYYY-MM-DD date."""
    parsed = datetime.strptime(backtest_date, "%Y-%m-%d")
    year = parsed.year
    if parsed.month >= 10:
        return f"{year}-{str(year + 1)[2:]}"
    return f"{year - 1}-{str(year)[2:]}"

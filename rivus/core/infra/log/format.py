"""Formatting utilities for log output."""


def fmt_price(v: float) -> str:
    """Format a price or price-derived value with magnitude-appropriate precision."""
    a = abs(v)
    if a >= 100:
        return f"{v:.2f}"
    elif a >= 1:
        return f"{v:.4f}"
    elif a >= 0.01:
        return f"{v:.6f}"
    else:
        return f"{v:.8f}"


def fmt_qty(v: float) -> str:
    """Format an asset quantity (always 4 dp — quantities are rarely sub-unit)."""
    return f"{v:.4f}"


def fmt_usd(v: float) -> str:
    """Format a USD dollar amount (equity, P&L, fees — always 2 dp with comma sep)."""
    return f"{v:,.2f}"


def fmt_pct(v: float) -> str:
    """Format a ratio as a percentage (e.g. 0.034 → '3.40%')."""
    return f"{v * 100:.2f}%"

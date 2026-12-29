"""Portfolio totals are Decimal money, also on an empty book (unit data)."""

from datetime import datetime, timezone
from decimal import Decimal

from rivus.core.contracts.portfolio import Portfolio


def test_empty_book_totals_are_decimal():
    book = Portfolio(timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc), cash=Decimal("100"))
    for total in (book.total_unrealized_pnl, book.total_realized_pnl, book.total_pnl):
        assert isinstance(total, Decimal)
        assert total.quantize(Decimal("0.01")) == Decimal("0.00")
    assert book.total_equity == Decimal("100")

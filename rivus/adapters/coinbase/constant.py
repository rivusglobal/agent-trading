"""Coinbase endpoints and level2 book normalizer limits."""

from typing import Final

# Live order books. Coinbase level2 keeps the full book (tens of thousands of levels); each event
# carries the top ones, well past OrderBookBuilder's depth of 10 (emitting all of BTC-USD cost
# 80 ms per event, the top 50 cost 0.5 ms).
COINBASE_BOOK_EMIT_DEPTH: Final[int] = 50

# How long a sequence hole may stay open before the books are dropped and re-requested (the longest
# message gap measured in a 150 s capture was 301 ms).
COINBASE_GAP_MAX_WAIT_SECONDS: Final[float] = 1.0

COINBASE_GAP_MAX_HELD_MESSAGES: Final[int] = 500

# A subscribed product still without a book after this is resubscribed, with the wait doubling to
# the cap while it stays missing (the same schedule as Polymarket's; not a measured venue figure).
COINBASE_FIRST_BOOK_TIMEOUT_SECONDS: Final[float] = 10.0

COINBASE_MAX_RESUBSCRIBE_DELAY_SECONDS: Final[float] = 300.0

# Bounded per-product trade-id dedup window across reconnect snapshots and overlapping batches.
COINBASE_SEEN_TRADES_MAX_PER_PRODUCT: Final[int] = 10_000

# The account list (250 per page) is a failed read if it does not end within this many pages.
COINBASE_ACCOUNTS_MAX_PAGES: Final[int] = 40

# The order list (100 per page) is a failed read if it does not end within this many pages: the
# place-order settle reads it under the engine's state lock.
COINBASE_LIST_ORDERS_MAX_PAGES: Final[int] = 50

# Advanced Trade endpoints; the engine egress allowlist reads them too.
COINBASE_WEBSOCKET_URL: Final[str] = "wss://advanced-trade-ws.coinbase.com"
COINBASE_REST_API_URL: Final[str] = "https://api.coinbase.com"

"""Constants of ``rivus.core.trading.execution``."""

from decimal import Decimal

# Size thresholds the two callers pass. Seeding only cares about positions large
# enough to be a real holding; verification must see its own 2-share test order.
#
# Decision: the seed threshold stays "1", so a holding under one share
# is invisible to reconciliation and reconciles flat in both routing and ledger.
# It is a known, documented blind spot (dust is typically below the venue's
# minimum order size and unclosable anyway; not measured). The verify CLI reads
# down to ".01" because it must see its own 2-share test order.
POSITIONS_SIZE_THRESHOLD_SEED = Decimal("1")
POSITIONS_SIZE_THRESHOLD_VERIFY = Decimal("0.01")

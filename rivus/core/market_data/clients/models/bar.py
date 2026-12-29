"""Bar model — re-export from rivus.core.market_data.client.

This module deliberately re-exports the canonical ``Bar`` class instead of
duplicating it. The v3 ``Bar`` (float OHLCV) is
already imported by 20+ call sites; duplicating the type would fork identity
across the system and force a risky migration. Re-exporting keeps identity
intact: ``from rivus.core.market_data.clients.models.bar import Bar`` and
``from rivus.core.market_data.client import Bar`` yield the exact
same class object.
"""

from rivus.core.market_data.client import Bar

__all__ = ["Bar"]

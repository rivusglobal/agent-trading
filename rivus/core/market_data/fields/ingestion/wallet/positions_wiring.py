"""What an engine installs for its wallet-positions snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from rivus.core.market_data.fields.ingestion.wallet.types import WalletPositionsSnapshot


@dataclass(frozen=True)
class WalletPositionsWiring:
    """``discover``: one clock-tick hook per declared wallet (the engine's
    ``set_field_discoverers`` shape). ``snapshot_of``: ``(wallet, now) ->`` the wallet's latest
    FRESH snapshot, ``None`` when none is fresh (a consumer buys nothing); it raises for a
    wallet the engine does not produce."""

    discover: tuple[Callable[[datetime], None], ...]
    snapshot_of: Callable[[str, datetime], WalletPositionsSnapshot | None]

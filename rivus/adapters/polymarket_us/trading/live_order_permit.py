"""The only key to ``PolymarketUsRestClient.create_order``."""

from __future__ import annotations

from dataclasses import dataclass

from rivus.adapters.local.brokers.trading_authorization import TradingAuthorization
from rivus.adapters.polymarket_us.descriptor import POLYMARKET_US_VENUE_ID


@dataclass(frozen=True)
class PolymarketUsLiveOrderPermit:
    """Proof that the user authorized live Polymarket US orders.

    Minted only by :meth:`from_authorization`, from the owner's stored trading authorization
    (which cannot exist without notional caps). No environment-variable path and no default; an
    architecture test pins that nothing outside this module and ``tests/`` constructs it.
    """

    authorization_id: str
    issued_to: str

    def __post_init__(self) -> None:
        for name in ("authorization_id", "issued_to"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")

    @classmethod
    def from_authorization(cls, authorization: TradingAuthorization) -> PolymarketUsLiveOrderPermit:
        if authorization.venue != POLYMARKET_US_VENUE_ID:
            raise ValueError(
                f"a {authorization.venue!r} trading authorization cannot permit Polymarket US"
            )
        return cls(
            authorization_id=f"{authorization.venue}@{authorization.authorized_at}",
            issued_to=authorization.user_id,
        )

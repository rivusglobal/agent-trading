"""The prediction-venue reads the wallet-follow producers need, as ports the entry point fills.

The concrete Data API client and the Gamma spec discovery are adapters; the framework and
application code that follows a wallet sees only these protocols and calls the connectors the
entry point installed on the ingestion ports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.data.wallet_holdings import WalletHoldings
from rivus.core.prediction_markets.data.wallet_position import WalletPosition
from rivus.core.prediction_markets.data.wallet_position_event import WalletPositionEvent
from rivus.core.prediction_markets.data.wallet_trade import WalletTrade
from rivus.core.prediction_markets.discovery.types import ConditionSpecs


class WalletActivityClient(Protocol):
    """The connected Data API reads of one wallet."""

    async def get_wallet_trade_activity(
        self, wallet: str, start_ts: int, end_ts: int
    ) -> list[WalletTrade]: ...

    async def get_wallet_positions(
        self, wallet: str, condition_ids: frozenset[str]
    ) -> list[WalletPosition]: ...

    async def get_wallet_redeemed_conditions(
        self, wallet: str, condition_ids: frozenset[str]
    ) -> frozenset[str]: ...

    async def get_wallet_holdings(self, wallet: str) -> WalletHoldings: ...

    async def get_wallet_position_events(
        self, wallet: str, start_ts: int, end_ts: int
    ) -> list[WalletPositionEvent]: ...

    async def get_condition_id_of_token(self, token_id: str) -> str: ...

    async def disconnect(self) -> None: ...


class ConditionSpecResolver(Protocol):
    """Gamma spec discovery over a connected client."""

    def fetch_specs_for_conditions(self, condition_ids: frozenset[str]) -> ConditionSpecs: ...

    def resolve_specs_without_capture(self, condition_ids: frozenset[str]) -> ConditionSpecs: ...

    def merge_new_specs(self, specs: list[PredictionContractSpec]) -> None: ...


@dataclass(frozen=True)
class WalletFollowConnectors:
    """Constructors of NEW connected prediction-venue sessions (each owns its HTTP session)."""

    spec_io: Callable[[], tuple[WalletActivityClient, ConditionSpecResolver]]
    wallet_fill_fetcher: Callable[
        [str], tuple[Callable[[int, int], list[WalletTrade]], Callable[[], None]]
    ]
    spec_resolver: Callable[
        [], tuple[Callable[[frozenset[str]], ConditionSpecs], Callable[[], None]]
    ]

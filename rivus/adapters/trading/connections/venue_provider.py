"""A venue's contribution to live-launch eligibility, keyed by who owns its credentials.

A platform-owned venue has one fixed account Rivus holds, so nothing is onboarded by the user.
A user-owned venue exposes every distinct, non-empty account the user connected: the read can fail
for reasons outside the launch, which drops the venue from the eligible list (logged, other venues
unaffected) and refuses a launch that declares it with a typed reason. A blank or duplicated
account id in the broker response fails closed (returns no eligible pairs). Launching on a
user-owned venue still requires an explicit ``execution_account_id`` declaration (never chosen
automatically). The read happens at most once per provider instance, and
``apply_venue_declaration`` builds one instance per launch.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

from rivus.core.contracts.constant import RIVUS_MANAGED_ACCOUNT
from rivus.core.contracts.types import EligibleVenue
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.types import CredentialOwner, VenueAssetClass, VenueDeclaration
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.trading.brokers.errors import BrokerError

logger = logging.getLogger(__name__)


def platform_accounts(user_id: str) -> tuple[str, ...]:
    return (RIVUS_MANAGED_ACCOUNT,)


class VenueProvider:
    def __init__(
        self,
        venue_id: VenueId,
        credential_owner: CredentialOwner,
        read_accounts: Callable[[str], tuple[str, ...]],
    ) -> None:
        self._venue_id = venue_id
        self._credential_owner = credential_owner
        self._read_accounts = read_accounts
        self._accounts: dict[str, tuple[str, ...]] = {}
        self._unavailable: dict[str, str] = {}

    @property
    def venue_id(self) -> VenueId:
        return self._venue_id

    @property
    def fixed_account_id(self) -> str | None:
        if self._credential_owner is CredentialOwner.PLATFORM:
            return RIVUS_MANAGED_ACCOUNT
        return None

    def _read(self, user_id: str) -> None:
        if user_id in self._accounts or user_id in self._unavailable:
            return
        # Broker API call: BrokerError is its failure type, RuntimeError the credential
        # read's (``load_user_robinhood_creds`` / token refresh).
        try:
            self._accounts[user_id] = self._read_accounts(user_id)
        except (BrokerError, RuntimeError) as exc:
            self._unavailable[user_id] = stored_class_name(exc)
            logger.warning(
                "venue_eligibility_unavailable",
                extra={"venue": self._venue_id, "reason": stored_class_name(exc)},
            )

    def unavailable_reason(self, user_id: str) -> str | None:
        self._read(user_id)
        return self._unavailable.get(user_id)

    def eligible(
        self, user_id: str, asset_classes: frozenset[VenueAssetClass]
    ) -> tuple[EligibleVenue, ...]:
        self._read(user_id)
        if user_id in self._unavailable:
            return ()
        accounts = self._accounts[user_id]
        if not accounts:
            return ()
        cleaned = tuple(account.strip() for account in accounts)
        if any(not account for account in cleaned) or len(set(cleaned)) != len(cleaned):
            return ()
        return tuple(EligibleVenue(self._venue_id, account) for account in cleaned)

    def validate_declared(
        self, *, declaration: VenueDeclaration, user_id: str, instruments: Sequence[str]
    ) -> None:
        return None

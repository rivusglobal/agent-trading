"""The exchange credential probe the entry point installs for user-credential verification."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from rivus.core.trading.brokers.types import BrokerAccountRegion


class ExchangeProbeVerdict(Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    NO_VERDICT = "no_verdict"


@dataclass(frozen=True)
class ExchangeProbeResult:
    """``detail``: the exchange rejection message, or the transport failure text for NO_VERDICT."""

    verdict: ExchangeProbeVerdict
    detail: str
    error_type: str


class ExchangeCredentialProbe(Protocol):
    def __call__(
        self,
        api_key: str,
        api_secret: str,
        passphrase: str,
        region: BrokerAccountRegion = BrokerAccountRegion.GLOBAL,
    ) -> ExchangeProbeResult: ...


_probe: ExchangeCredentialProbe | None = None


def set_exchange_credential_probe(probe: ExchangeCredentialProbe) -> None:
    """Install the process's authenticated exchange call (api key, secret, passphrase, region)."""
    global _probe
    _probe = probe


def require_exchange_credential_probe() -> ExchangeCredentialProbe:
    """The installed probe; raises when this process never installed one."""
    if _probe is None:
        raise RuntimeError(
            "exchange credential probe is not installed; "
            "the program's start-up code must install it"
        )
    return _probe

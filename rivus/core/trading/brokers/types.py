"""Small value types and enums of ``rivus.core.trading.brokers``."""

from __future__ import annotations

from enum import IntEnum, StrEnum


class ConnectionTestStatus(StrEnum):
    OK = "ok"
    FAILED = "failed"
    UNREACHABLE = "unreachable"
    NOT_CONNECTED = "not_connected"
    UNSUPPORTED = "unsupported"


# Env name of the stored broker account region; required for regional exchange bots and checks.
BROKER_REGION_ENV_VAR = "OKX_REGION"


class BrokerAccountRegion(StrEnum):
    """Regional exchange account domain: determines the sole REST and WebSocket hosts used."""

    GLOBAL = "global"
    EEA = "eea"
    US = "us"

    @classmethod
    def parse(cls, text: str | None) -> BrokerAccountRegion | None:
        """Parse a stored account region: absent/blank (pre-region legacy record) is GLOBAL;
        unrecognised non-blank text is None."""
        stripped = (text or "").strip().lower()
        if not stripped:
            return cls.GLOBAL
        for member in cls:
            if member.value == stripped:
                return member
        return None

    @classmethod
    def from_stored(cls, text: str | None) -> BrokerAccountRegion:
        """Resolve a stored region (absent/blank legacy record -> GLOBAL); refuse unknown."""
        parsed = cls.parse(text)
        if parsed is not None:
            return parsed
        allowed = ", ".join(repr(member.value) for member in cls)
        raise ValueError(
            f"Unknown OKX region {text!r}; expected one of {allowed}. Open Settings -> Brokers -> "
            "OKX, choose your account region (Global, Europe/EEA, or United States/Australia), "
            "and save."
        )


# Env name of the funder wallet's signature type; unset means PROXY.
FUNDER_SIGNATURE_TYPE_ENV_VAR = "POLY_SIGNATURE_TYPE"


class FunderSignatureType(IntEnum):
    """How the Polymarket funder wallet is controlled; the CLOB order signature depends on it."""

    PROXY = 1
    SAFE = 2
    DEPOSIT_WALLET = 3

    @classmethod
    def parse(cls, text: str | None) -> FunderSignatureType | None:
        """Parse a stored value: none (a record saved before this option) is PROXY, junk is None."""
        stripped = (text or "").strip()
        if not stripped:
            return cls.PROXY
        return next((member for member in cls if str(member.value) == stripped), None)

    @classmethod
    def from_stored(cls, text: str | None) -> FunderSignatureType:
        parsed = cls.parse(text)
        if parsed is None:
            raise ValueError("Polymarket signature type must be 1, 2 or 3")
        return parsed

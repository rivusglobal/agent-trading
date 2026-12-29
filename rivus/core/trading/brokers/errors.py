"""Errors of ``rivus.core.trading.brokers``."""


class BrokerError(Exception):
    """Base exception for all broker integration errors."""

    def __init__(self, message: str, provider: str = "unknown"):
        self.provider = provider
        super().__init__(f"[{provider}] {message}")


class BrokerConnectionError(BrokerError):
    """Raised when a connection to the broker API fails."""

    pass


class BrokerAuthError(BrokerError):
    """Raised when authentication or authorization fails."""

    pass


class BrokerReauthRequiredError(BrokerAuthError):
    """The stored credential is definitively unusable: only a fresh connect fixes it.

    Never raised for a transient failure (network error, timeout, HTTP 5xx).
    """

    pass


class BrokerRateLimitError(BrokerError):
    """Raised when the broker API rate limit is exceeded."""

    def __init__(self, message: str, provider: str = "unknown", retry_after: float = 0.0):
        self.retry_after = retry_after
        super().__init__(message, provider)


class BrokerAccountNotFoundError(BrokerError):
    """Raised when the requested account does not exist or is not accessible."""

    pass


class BrokerNotConnectedError(BrokerError):
    """Raised when the user has no stored credentials for the broker."""

    pass


class BrokerTooManySymbolsError(BrokerError):
    """Raised when a quote request names more symbols than the broker accepts."""

    pass


class BrokerDataError(BrokerError):
    """Raised when broker returns unexpected or malformed data."""

    pass


class TradingNotAuthorizedError(BrokerError):
    """No trading authorization for this user and venue, or it was revoked.

    Absence always means not authorized; no caller may opt a user in.
    """

    pass


class TradingAuthorizationUnavailableError(BrokerError):
    """The authorization record could not be read (storage outage, unreadable row).

    Distinct from not-authorised: nothing is known, so the order path fails
    closed for new risk while the engine keeps running.
    """

    pass

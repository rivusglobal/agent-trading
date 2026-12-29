"""ORATS vendor client protocol and a credential-gated HTTP stub.

Without ``ORATS_TOKEN`` it raises :class:`CredentialsNotConfiguredError`; it never
returns fixture data.
"""

from __future__ import annotations

import os
from datetime import date
from typing import Protocol, runtime_checkable

from rivus.adapters.orats.constant import CLIENT_ORATS, ORATS_TOKEN_ENV
from rivus.core.market_data.fields.ingestion.errors import CredentialsNotConfiguredError
from rivus.core.market_data.fields.ingestion.types import OratsIvRecord


@runtime_checkable
class OratsClient(Protocol):
    """Fetches ORATS daily IV snapshots for an instrument over a date range."""

    def fetch_iv_history(self, instrument_id: str, start: date, end: date) -> list[OratsIvRecord]:
        """Return one :class:`OratsIvRecord` per publish date in ``[start, end]``.

        Oldest first by ``publish_date``. An empty list is a vendor coverage gap the caller
        surfaces, never substituted.
        """
        ...


class HttpOratsClient:
    """Real ORATS HTTP client; raises :class:`CredentialsNotConfiguredError` without
    ``ORATS_TOKEN``. The fetch itself is not implemented.
    """

    def __init__(self, token: str | None = None) -> None:
        resolved = token if token is not None else os.environ.get(ORATS_TOKEN_ENV)
        if not resolved:
            raise CredentialsNotConfiguredError(vendor=CLIENT_ORATS, env_var=ORATS_TOKEN_ENV)
        self._token = resolved

    def fetch_iv_history(self, instrument_id: str, start: date, end: date) -> list[OratsIvRecord]:
        raise NotImplementedError(
            "HttpOratsClient.fetch_iv_history is not implemented: the live ORATS "
            "integration is blocked on vendor sign-up. Once "
            "credentials exist, implement the HTTP fetch here behind the ORATS_TOKEN gate."
        )

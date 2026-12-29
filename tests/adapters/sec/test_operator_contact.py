"""SEC and BLS requests carry the operator's own contact, and none is built in."""

from __future__ import annotations

import pytest
import requests

from rivus.adapters.macro import http as macro_http
from rivus.adapters.sec import sec_13f_client
from rivus.core.market_data.fields.ingestion.errors import (
    CredentialsNotConfiguredError,
    SecUserAgentNotConfiguredError,
)


def test_sec_request_sends_the_configured_contact_and_refuses_without_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[dict[str, str]] = []
    monkeypatch.setattr(
        requests, "get", lambda url, *, headers, timeout: sent.append(headers) or None
    )

    monkeypatch.delenv("SEC_XBRL_USER_AGENT", raising=False)
    with pytest.raises(SecUserAgentNotConfiguredError):
        sec_13f_client._get("https://www.sec.gov/x.zip")
    assert sent == []

    monkeypatch.setenv("SEC_XBRL_USER_AGENT", "Test Operator ops@test-operator.org")
    sec_13f_client._get("https://www.sec.gov/x.zip")
    assert sent == [{"User-Agent": "Test Operator ops@test-operator.org"}]


def test_bls_request_refuses_without_a_contact(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BLS_USER_AGENT", raising=False)
    monkeypatch.setattr(macro_http.time, "sleep", lambda _seconds: None)

    with pytest.raises(CredentialsNotConfiguredError, match="BLS_USER_AGENT"):
        macro_http.publisher_get(f"{macro_http.BLS_ROOT_URL}/bls/news-release/cpi.htm")

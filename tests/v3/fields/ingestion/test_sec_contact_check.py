"""The one check of the contact every SEC request must declare."""

from __future__ import annotations

import pytest

from rivus.core.market_data.fields.ingestion.errors import (
    SecUserAgentNotConfiguredError,
    require_sec_contact,
)


def test_a_real_contact_is_returned_without_surrounding_space() -> None:
    assert require_sec_contact("  Test Operator ops@test-operator.org \n") == (
        "Test Operator ops@test-operator.org"
    )


@pytest.mark.parametrize(
    "value", [None, "", "   ", "Test Operator", "ops@localhost", "Operator ops@example.com"]
)
def test_an_unusable_contact_is_refused(value: str | None) -> None:
    with pytest.raises(SecUserAgentNotConfiguredError):
        require_sec_contact(value)

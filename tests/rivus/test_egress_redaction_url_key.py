"""Unit tests for bare URL ``key=`` query-parameter egress redaction."""

from __future__ import annotations

import pytest

from rivus.core.infra.failures.capture import redacted_failure_summary
from rivus.core.infra.failures.egress_redaction import (
    redact_and_cap_log_tail,
    redact_job_error_text,
    redact_log_text,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "https://example.com/trades?key=SECRET",
            "https://example.com/trades?key=[REDACTED]",
        ),
        (
            "https://example.com/trades?symbol=BTC&key=SECRET&limit=10",
            "https://example.com/trades?symbol=BTC&key=[REDACTED]&limit=10",
        ),
        (
            "https://example.com/trades?KEY=SECRET",
            "https://example.com/trades?KEY=[REDACTED]",
        ),
        (
            "https://example.com/trades?symbol=BTC&Key=SECRET&limit=10",
            "https://example.com/trades?symbol=BTC&Key=[REDACTED]&limit=10",
        ),
        (
            "https://example.com/trades?key=SECRET#frag",
            "https://example.com/trades?key=[REDACTED]#frag",
        ),
        (
            '"https://example.com/trades?key=SECRET"',
            '"https://example.com/trades?key=[REDACTED]"',
        ),
        (
            "'https://example.com/trades?key=SECRET'",
            "'https://example.com/trades?key=[REDACTED]'",
        ),
        (
            "(https://example.com/trades?key=SECRET)",
            "(https://example.com/trades?key=[REDACTED])",
        ),
        (
            "[https://example.com/trades?key=SECRET]",
            "[https://example.com/trades?key=[REDACTED]]",
        ),
        (
            "https://example.com/trades?key=abc123==&limit=1",
            "https://example.com/trades?key=[REDACTED]&limit=1",
        ),
        (
            "https://example.com/trades?key%3DSECRET&limit=1",
            "https://example.com/trades?key=[REDACTED]&limit=1",
        ),
        (
            "https://example.com/trades?key=[REDACTED]tail&limit=1",
            "https://example.com/trades?key=[REDACTED]&limit=1",
        ),
        (
            "https://example.com/trades?key=[REDACTED-PRIVATE-KEY]&limit=1",
            "https://example.com/trades?key=[REDACTED-PRIVATE-KEY]&limit=1",
        ),
        (
            "https://example.com/trades?key=[redacted]&limit=1",
            "https://example.com/trades?key=[REDACTED]&limit=1",
        ),
        (
            "https://example.com/trades?key=[redacted]REAL_SECRET",
            "https://example.com/trades?key=[REDACTED]",
        ),
        (
            "https://example.com/trades?key=[Redacted]REAL_SECRET",
            "https://example.com/trades?key=[REDACTED]",
        ),
        (
            "https://example.com/trades?key=[REDACTED_1]REAL_SECRET",
            "https://example.com/trades?key=[REDACTED]",
        ),
        (
            "https://example.com/trades?key=[REDACTED:a]REAL_SECRET",
            "https://example.com/trades?key=[REDACTED]",
        ),
        (
            "https://example.com/trades?key=[REDACTED][REDACTED]",
            "https://example.com/trades?key=[REDACTED]",
        ),
        (
            "https://example.com/trades?key=[REDACTED][REDACTED]REAL_SECRET&limit=1",
            "https://example.com/trades?key=[REDACTED]&limit=1",
        ),
        (
            "https://example.com/trades?key=SECRET\nnext line",
            "https://example.com/trades?key=[REDACTED]\nnext line",
        ),
    ],
)
def test_bare_url_key_query_param_is_redacted(raw: str, expected: str) -> None:
    assert redact_log_text(raw) == expected
    assert redact_job_error_text(raw) == expected
    assert redact_and_cap_log_tail(raw) == expected
    assert "SECRET" not in redact_log_text(raw)


def test_bare_url_key_in_exception_summary_is_redacted() -> None:
    exc = RuntimeError("GET https://example.com/trades?symbol=BTC&key=s3cr3t99&limit=5 failed")
    summary = redacted_failure_summary(exc)
    assert "s3cr3t99" not in summary
    assert "https://example.com/trades?symbol=BTC&key=[REDACTED]&limit=5 failed" in summary


@pytest.mark.parametrize(
    "text",
    [
        "https://example.com/trades?monkey=1&limit=10",
        "https://example.com/trades?public_key_id=abc&limit=10",
        "https://example.com/trades?public_key=PUB123&limit=10",
        "https://example.com/trades?hotkey=xyz&limit=10",
        "https://example.com/trades?key=&limit=10",
        "dict key=foo bar",
        "key=plain_label",
    ],
)
def test_non_matching_key_prefixes_and_plain_text_stay_intact(text: str) -> None:
    assert redact_log_text(text) == text
    assert redact_job_error_text(text) == text


@pytest.mark.parametrize(
    ("raw", "secret"),
    [
        ("https://example.com/trades?api_key=api_secret_1&limit=10", "api_secret_1"),
        ("https://example.com/trades?apiKey=api_secret_2&limit=10", "api_secret_2"),
        ("https://example.com/trades?sig=sig_secret_3&limit=10", "sig_secret_3"),
        ("https://example.com/trades?token=tok_secret_4&limit=10", "tok_secret_4"),
        ("https://example.com/trades?access_token=acc_secret_5&limit=10", "acc_secret_5"),
        ("Authorization: Bearer eyJ.token.value123", "eyJ.token.value123"),
    ],
)
def test_existing_secret_params_continue_to_redact(raw: str, secret: str) -> None:
    redacted = redact_log_text(raw)
    assert secret not in redacted
    assert "[REDACTED]" in redacted


def test_bare_url_key_redaction_is_idempotent() -> None:
    once = redact_log_text("https://example.com/trades?key=SECRET&limit=10")
    assert once == "https://example.com/trades?key=[REDACTED]&limit=10"
    assert redact_log_text(once) == once
    assert redact_job_error_text(once) == once

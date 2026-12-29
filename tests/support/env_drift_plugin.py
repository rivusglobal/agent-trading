"""Per-test AWS/storage environment drift detector.

A test that mutates ``os.environ`` without an undo leaks into whichever test
runs next in the same worker process. Under ``pytest-xdist --dist load`` the
victim is scheduled independently of the leaker, so the failure surfaces as an
unrelated test failing intermittently — the exact shape of the AWS 403 that
motivated this module.

The classic mechanism is silent: ``monkeypatch.delenv(key, raising=False)`` on
a key that is *absent* records no undo entry at all (pytest only records one in
the ``else:`` branch), so a raw ``os.environ[key] = ...`` performed by the code
under test survives teardown.

This plugin diffs the AWS/storage-relevant environment across each test and
warns ``ENV_DRIFT after <nodeid>`` naming the leaker. Secret material is
reported as set/unset only, never by value.
"""

from __future__ import annotations

import os
import warnings
from typing import Final

import pytest

TRACKED_ENV_KEYS: Final[tuple[str, ...]] = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_PROFILE",
    "AWS_ENDPOINT_URL",
    "S3_BUCKET",
    "RIVUS_S3_BUCKET",
)

_REDACTED_ENV_KEYS: Final[frozenset[str]] = frozenset(
    {"AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"}
)

_before: dict[str, str | None] = {}


def _snapshot() -> dict[str, str | None]:
    return {key: os.environ.get(key) for key in TRACKED_ENV_KEYS}


def _render(key: str, value: str | None) -> str:
    if value is None:
        return "None"
    if key in _REDACTED_ENV_KEYS:
        return "<set>"
    return repr(value)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    _before.update(_snapshot())


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item) -> None:
    """Runs last in the teardown chain, i.e. after every fixture finalizer."""
    after = _snapshot()
    drifted = [
        f"{key}: {_render(key, _before[key])} -> {_render(key, after[key])}"
        for key in TRACKED_ENV_KEYS
        if _before[key] != after[key]
    ]
    if drifted:
        warnings.warn(
            f"ENV_DRIFT after {item.nodeid}: " + ", ".join(drifted),
            stacklevel=1,
        )

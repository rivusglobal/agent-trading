"""Behavioral contract for ``rivus.adapters.local.bootstrap.compose_local``."""

from __future__ import annotations

import pytest

from rivus.adapters.local import bootstrap
from rivus.core.infra.process.state import reset_process_caches


def _noop(*_args: object, **_kwargs: object) -> None:
    return None


def _stub_hooks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    for name in dir(bootstrap):
        if name.startswith("set_"):
            monkeypatch.setattr(bootstrap, name, _noop)
    monkeypatch.setattr(
        bootstrap, "quiet_third_party_loggers", lambda: calls.append("quiet_third_party_loggers")
    )
    monkeypatch.setattr(
        bootstrap,
        "set_warmup_cause_readers",
        lambda _readers: calls.append("set_warmup_cause_readers"),
    )
    return calls


def test_compose_local_runs_once_per_cycle_and_resets_with_process_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stub_hooks(monkeypatch)
    reset_process_caches()

    bootstrap.compose_local()
    bootstrap.compose_local()
    assert calls == ["quiet_third_party_loggers", "set_warmup_cause_readers"]

    reset_process_caches()
    bootstrap.compose_local()
    bootstrap.compose_local()
    assert calls == [
        "quiet_third_party_loggers",
        "set_warmup_cause_readers",
        "quiet_third_party_loggers",
        "set_warmup_cause_readers",
    ]


def test_compose_local_retries_cleanly_after_mid_bootstrap_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stub_hooks(monkeypatch)
    reset_process_caches()

    attempts = 0

    orig_seed = bootstrap.load_okx_catalog_seed

    def _flaky_seed() -> object:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("seed load failed")
        return orig_seed()

    monkeypatch.setattr(bootstrap, "load_okx_catalog_seed", _flaky_seed)

    with pytest.raises(RuntimeError, match="seed load failed"):
        bootstrap.compose_local()
    assert calls == ["quiet_third_party_loggers"]

    bootstrap.compose_local()
    bootstrap.compose_local()
    assert attempts == 2
    assert calls == [
        "quiet_third_party_loggers",
        "quiet_third_party_loggers",
        "set_warmup_cause_readers",
    ]

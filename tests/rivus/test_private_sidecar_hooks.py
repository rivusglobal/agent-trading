"""Optional private sidecar hooks for egress redaction and event-field freshness bounds."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import types
from pathlib import Path
from types import MappingProxyType

import pytest

from rivus.core.infra.failures.egress_redaction import (
    _extra_internal_rules,
    redact_job_error_text,
)
from rivus.core.infra.process.state import reset_process_caches
from rivus.core.market_data.fields.constant import (
    EVENT_FIELD_MAX_AGE_DAYS,
    FUNDING_RATE,
    _load_private_event_field_max_age_days,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EGRESS_SIDECAR = "rivus.core.infra.failures.private_egress_patterns"
_FIELDS_SIDECAR = "rivus.core.market_data.fields.private_constants"
_SHARED_SPACE_HOST = ".".join(("100", "64", "0", "7"))


def _subprocess_env(extra_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    parts = [str(extra_root), str(_REPO_ROOT)]
    if existing:
        parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def test_extra_internal_rules_returns_empty_tuple_when_sidecar_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, _EGRESS_SIDECAR, None)
    _extra_internal_rules.cache_clear()
    try:
        assert _extra_internal_rules() == ()
        assert redact_job_error_text("ordinary error text") == "ordinary error text"
    finally:
        _extra_internal_rules.cache_clear()


def test_extra_internal_rules_applies_injected_sidecar_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = types.ModuleType(_EGRESS_SIDECAR)
    fake.__dict__["EXTRA_INTERNAL_PATTERNS"] = (
        (re.compile(r"\bprivate-cluster-[0-9]+\b"), "[INTERNAL-HOST]"),
    )
    monkeypatch.setitem(sys.modules, _EGRESS_SIDECAR, fake)
    _extra_internal_rules.cache_clear()
    try:
        rules = _extra_internal_rules()
        assert len(rules) == 1
        redacted = redact_job_error_text("failed reaching private-cluster-42")
        assert "private-cluster-42" not in redacted
        assert redacted == "failed reaching [INTERNAL-HOST]"
    finally:
        _extra_internal_rules.cache_clear()


def test_reset_process_caches_clears_extra_internal_rules_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = types.ModuleType(_EGRESS_SIDECAR)
    fake.__dict__["EXTRA_INTERNAL_PATTERNS"] = (
        (re.compile(r"\breset-cluster-[0-9]+\b"), "[INTERNAL-HOST]"),
    )
    monkeypatch.setitem(sys.modules, _EGRESS_SIDECAR, fake)
    reset_process_caches()
    try:
        assert redact_job_error_text("lost reset-cluster-7") == "lost [INTERNAL-HOST]"
        monkeypatch.setitem(sys.modules, _EGRESS_SIDECAR, None)
        assert redact_job_error_text("lost reset-cluster-7") == "lost [INTERNAL-HOST]"
        reset_process_caches()
        assert _extra_internal_rules() == ()
        assert redact_job_error_text("lost reset-cluster-7") == "lost reset-cluster-7"
    finally:
        reset_process_caches()


@pytest.mark.parametrize(
    ("setup_code", "expected_exc"),
    [
        ("", AttributeError),
        ("fake.EXTRA_INTERNAL_PATTERNS = None", TypeError),
    ],
)
def test_extra_internal_rules_fails_closed_when_injected_sidecar_is_broken(
    monkeypatch: pytest.MonkeyPatch,
    setup_code: str,
    expected_exc: type[Exception],
) -> None:
    fake = types.ModuleType(_EGRESS_SIDECAR)
    if setup_code:
        fake.__dict__["EXTRA_INTERNAL_PATTERNS"] = None
    monkeypatch.setitem(sys.modules, _EGRESS_SIDECAR, fake)
    _extra_internal_rules.cache_clear()
    try:
        with pytest.raises(expected_exc):
            redact_job_error_text("failed reaching private-cluster-42")
    finally:
        _extra_internal_rules.cache_clear()


def test_extra_internal_rules_discovers_sidecar_on_extended_path_and_fails_closed_if_broken(
    tmp_path: Path,
) -> None:
    pkg_dir = tmp_path / "rivus" / "core" / "infra" / "failures"
    pkg_dir.mkdir(parents=True)
    sidecar = pkg_dir / "private_egress_patterns.py"
    sidecar.write_text(
        "import re\n"
        "EXTRA_INTERNAL_PATTERNS = (\n"
        "    (re.compile(r'\\bsidecar-node-[0-9]+\\b'), '[INTERNAL-HOST]'),\n"
        ")\n",
        encoding="utf-8",
    )

    ok_script = (
        "from rivus.core.infra.failures.egress_redaction import redact_job_error_text\n"
        "out = redact_job_error_text('lost sidecar-node-99')\n"
        "assert out == 'lost [INTERNAL-HOST]', out\n"
    )
    ok_proc = subprocess.run(
        [sys.executable, "-c", ok_script],
        env=_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr

    sidecar.write_text("raise RuntimeError('broken private egress patterns')\n", encoding="utf-8")
    broken_proc = subprocess.run(
        [sys.executable, "-c", ok_script],
        env=_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
    )
    assert broken_proc.returncode != 0
    assert "broken private egress patterns" in broken_proc.stderr


@pytest.mark.parametrize(
    ("stored", "internal"),
    [
        ("POSTGRES_DSN is not set", "POSTGRES_DSN"),
        ("postgres_dsn is empty", "postgres_dsn"),
        ("POSTGRES_DSN_DIRECT is not set", "POSTGRES_DSN"),
        ("KeyError: 'postgres_dsn'", "postgres_dsn"),
        ("cannot reach db.c.proj.internal", "proj.internal"),
        ("cannot reach db.internal:5432", "db.internal"),
        ("cannot reach trading-worker.internal", "trading-worker"),
        ("cannot reach db%2Einternal:5432", "internal:5432"),
        (f'server at "x" ({_SHARED_SPACE_HOST}), port 6432 failed', _SHARED_SPACE_HOST),
    ],
)
def test_generic_internal_patterns_are_redacted_without_sidecar(
    monkeypatch: pytest.MonkeyPatch,
    stored: str,
    internal: str,
) -> None:
    monkeypatch.setitem(sys.modules, _EGRESS_SIDECAR, None)
    _extra_internal_rules.cache_clear()
    try:
        shown = redact_job_error_text(f"backtest failed: {stored}")
        assert internal not in shown
        assert shown.startswith("backtest failed: ")
        assert "[INTERNAL-" in shown
    finally:
        _extra_internal_rules.cache_clear()


@pytest.mark.parametrize(
    "text",
    [
        "No module named 'rivus.core.strategies'",
        "pandas._libs.internals raised ValueError",
        "AttributeError: self.internal is None",
        "see https://docs.internalrevenue.example.com/x",
        "set SENTRY_DSN in your environment",
    ],
)
def test_ordinary_diagnostics_are_unchanged_without_sidecar(
    monkeypatch: pytest.MonkeyPatch,
    text: str,
) -> None:
    monkeypatch.setitem(sys.modules, _EGRESS_SIDECAR, None)
    _extra_internal_rules.cache_clear()
    try:
        assert redact_job_error_text(text) == text
    finally:
        _extra_internal_rules.cache_clear()


def test_internal_url_loses_path_and_query_without_sidecar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, _EGRESS_SIDECAR, None)
    _extra_internal_rules.cache_clear()
    try:
        shown = redact_job_error_text("GET http://x.internal/private/path?tenant=1 failed")
        assert "internal/" not in shown
        assert "private/path" not in shown
        assert shown.endswith(" failed")
    finally:
        _extra_internal_rules.cache_clear()


def test_event_field_max_age_days_is_immutable_and_keeps_public_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(EVENT_FIELD_MAX_AGE_DAYS, MappingProxyType)
    assert FUNDING_RATE in EVENT_FIELD_MAX_AGE_DAYS

    monkeypatch.setitem(sys.modules, _FIELDS_SIDECAR, None)
    assert _load_private_event_field_max_age_days() == {}


def test_private_event_field_max_age_days_loads_from_injected_module_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = types.ModuleType(_FIELDS_SIDECAR)
    fake.__dict__["PRIVATE_EVENT_FIELD_MAX_AGE_DAYS"] = {
        "private_event_alpha": None,
        "private_event_bounded": 14,
    }
    monkeypatch.setitem(sys.modules, _FIELDS_SIDECAR, fake)
    loaded = _load_private_event_field_max_age_days()
    assert loaded == {"private_event_alpha": None, "private_event_bounded": 14}

    broken = types.ModuleType(_FIELDS_SIDECAR)
    monkeypatch.setitem(sys.modules, _FIELDS_SIDECAR, broken)
    with pytest.raises(AttributeError):
        _load_private_event_field_max_age_days()


def test_private_constants_merge_via_extended_path_and_fail_closed_if_broken(
    tmp_path: Path,
) -> None:
    pkg_dir = tmp_path / "rivus" / "core" / "market_data" / "fields"
    pkg_dir.mkdir(parents=True)
    sidecar = pkg_dir / "private_constants.py"
    sidecar.write_text(
        "PRIVATE_EVENT_FIELD_MAX_AGE_DAYS = {\n"
        "    'private_alpha_event': None,\n"
        "    'private_bounded_event': 7,\n"
        "}\n",
        encoding="utf-8",
    )

    ok_script = (
        "from types import MappingProxyType\n"
        "from rivus.core.market_data.fields.constant import EVENT_FIELD_MAX_AGE_DAYS\n"
        "assert isinstance(EVENT_FIELD_MAX_AGE_DAYS, MappingProxyType)\n"
        "assert 'funding_rate' in EVENT_FIELD_MAX_AGE_DAYS\n"
        "assert EVENT_FIELD_MAX_AGE_DAYS['private_alpha_event'] is None\n"
        "assert EVENT_FIELD_MAX_AGE_DAYS['private_bounded_event'] == 7\n"
        "try:\n"
        "    EVENT_FIELD_MAX_AGE_DAYS['mutated'] = 1\n"
        "    raise AssertionError('expected MappingProxyType immutability')\n"
        "except TypeError:\n"
        "    pass\n"
    )
    ok_proc = subprocess.run(
        [sys.executable, "-c", ok_script],
        env=_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr

    sidecar.write_text("raise RuntimeError('broken private constants')\n", encoding="utf-8")
    broken_proc = subprocess.run(
        [sys.executable, "-c", ok_script],
        env=_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
    )
    assert broken_proc.returncode != 0
    assert "broken private constants" in broken_proc.stderr

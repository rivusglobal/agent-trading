"""A failing inline signal names itself, the bar and a safe reason in one sentence."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from rivus.core.research.features.formula.engine import FormulaEngine
from rivus.core.strategies.pipeline.alpha.errors import AlphaInlineComputeError
from rivus.core.strategies.pipeline.alpha.types import AlphaSourcePins
from rivus.core.strategies.pipeline.alpha_source_loader import AlphaSourceLoader
from rivus.core.strategies.pipeline.alpha_source_staging import write_inline_alpha_sources
from rivus.core.strategies.pipeline.inline.types import InlineAlphaSource
from rivus.core.strategies.pipeline.inline_alpha_scores import InlineScores

BAR = datetime(2026, 12, 24, 15, tzinfo=timezone.utc)
LEAD = "Signal alpha-1 failed on the bar at 2026-12-24T15:00:00+00:00: "
SECRET = "sk-ant-api03-ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdef"
DATA = {"close": np.arange(1.0, 9.0).reshape(2, 4)}


def _message_of(compute: Callable[[object], object]) -> str:
    """The error of an inline blend whose one signal runs ``compute``."""
    scores = InlineScores(alpha_ids=("alpha-1",))
    families: dict[str, Any] = {"alpha-1": SimpleNamespace(compute=compute)}
    scores._families.update(families)
    scores._hashes["alpha-1"] = "9f2c0a1b"
    ctx: Any = SimpleNamespace(universe=SimpleNamespace(active=lambda: ("A",)), timestamp=BAR)
    with pytest.raises(AlphaInlineComputeError) as raised:
        scores.scores_at(ctx)
    return str(raised.value)


def _message_for(error: Exception) -> str:
    def compute(_ctx: object) -> None:
        raise error

    return _message_of(compute)


def test_the_message_says_which_signal_failed_on_which_bar_and_why() -> None:
    assert _message_for(ValueError("window must be positive, got 0")) == (
        LEAD + "ValueError: window must be positive, got 0"
    )


def test_a_signal_that_fails_to_load_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = "raise RuntimeError('no such operator')\n"
    code_hash = hashlib.sha256(code.encode()).hexdigest()
    write_inline_alpha_sources(
        [InlineAlphaSource("alpha-1", "X", code, code_hash, 5, ())], tmp_path
    )
    monkeypatch.setenv("RIVUS_ALPHA_SOURCE_ROOT", str(tmp_path))
    loader = AlphaSourceLoader(AlphaSourcePins.from_environment())

    with pytest.raises(AlphaInlineComputeError) as raised:
        loader.load("alpha-1", BAR)

    assert str(raised.value) == LEAD + "RuntimeError: no such operator"


@pytest.mark.parametrize(
    ("raw", "hidden"),
    [
        (f"api_key={SECRET} rejected", SECRET),
        (f"the password is hunter2 for {SECRET}", "hunter2"),
        ("cannot read /Users/someone/private/ideas.py", "ideas"),
        ("cannot read /srv/rivus/pool/9f2c0a1b.bin", "srv"),
        ("cannot read '/etc/passwd'", "passwd"),
        ("cannot read rivus/core/ops.py line 3", "core"),
        ("cannot read ideas.py line 3", "ideas"),
        ("bad value\nTraceback (most recent call last):\n  x = 1", "Traceback"),
        ("Traceback (most recent call last):\n  secret_line = 1", "Traceback"),
        ("invalid\n    zscore($close) * 2", "zscore"),
    ],
)
def test_no_secret_path_or_traceback_reaches_the_owner(raw: str, hidden: str) -> None:
    message = _message_for(ValueError(raw))

    assert message.startswith(LEAD + "ValueError")
    assert hidden not in message
    assert "\n" not in message


@pytest.mark.parametrize(
    ("formula", "reason"),
    [
        ("field('close') - lag(field('close'), 1)", "mixes a 2D lookback window"),
        ("field('close') * 2.0", "returned array with shape (2, 4)"),
    ],
)
def test_the_formula_itself_is_left_out_but_its_fault_is_named(formula: str, reason: str) -> None:
    message = _message_of(lambda _ctx: FormulaEngine().evaluate(formula, DATA))

    assert f"ValueError: the formula {reason}" in message
    assert formula not in message


def test_an_unknown_text_around_a_formula_leaves_only_the_kind_of_error() -> None:
    message = _message_for(ValueError("Formula \"field('close')\" went wrong"))

    assert message == LEAD + "ValueError"


class _TextlessError(Exception):
    def __str__(self) -> str:
        raise RuntimeError("no text")


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (_TextlessError(), "_TextlessError: <unprintable '_TextlessError'>"),
        (ValueError(), "ValueError"),
    ],
)
def test_an_error_without_a_readable_text_is_named(error: Exception, reason: str) -> None:
    assert _message_for(error) == LEAD + reason


def test_a_long_reason_keeps_its_start() -> None:
    message = _message_for(ValueError("first " + "word " * 500))

    assert message.startswith(LEAD + "ValueError: first word")
    assert message.endswith("…")
    assert len(message) < 400

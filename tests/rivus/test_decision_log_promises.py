"""What the decision log promises, using only ``rivus.core`` and the local store."""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from rivus.adapters.local.storage.decision_log_store import AppendOnlyDecisionLog
from rivus.core.contracts.decision_log import (
    AgentDecision,
    DecisionAction,
    DecisionLog,
    DecisionLogError,
    DecisionProvenance,
    HoldPolicy,
    TornDecisionLogError,
    hash_prompt,
)
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.strategies.pipeline.decision_log_scores import (
    DecisionLogScoreSource,
    StaleDecisionError,
)

_T0 = datetime(2026, 1, 5, 12, 0, tzinfo=timezone.utc)
_HOUR = timedelta(hours=1)
_AAPL = "us_equity:AAPL"


def _decision(weight: str = "0.5") -> AgentDecision:
    return AgentDecision(
        instrument_id=_AAPL,
        model_id="model",
        prompt_hash=hash_prompt("prompt"),
        run_id="run",
        target_weight=Decimal(weight),
    )


def _log(path: Path, now: datetime = _T0) -> AppendOnlyDecisionLog:
    return AppendOnlyDecisionLog(path, clock=lambda: now)


def _score(
    log: DecisionLog,
    at: datetime,
    hold_policy: HoldPolicy = HoldPolicy.HOLD_UNTIL_NEXT_DECISION,
    max_hold_duration: timedelta | None = None,
) -> float:
    ctx = SimpleNamespace(
        timestamp=at,
        universe=SimpleNamespace(active=lambda: (_AAPL,)),
        bar_grid=SimpleNamespace(bar_frequency=Frequency.H_1),
    )
    source = DecisionLogScoreSource(
        log, hold_policy=hold_policy, max_hold_duration=max_hold_duration
    )
    return float(source.scores_at(cast(DataContext, ctx)).values[_AAPL][0])


def test_replay_shows_a_decision_only_from_the_moment_it_was_recorded(tmp_path: Path) -> None:
    store = _log(tmp_path / "log.jsonl")
    store.record_forward(_decision(), decision_instant=_T0 - timedelta(minutes=4))
    log = store.read()
    assert math.isnan(_score(log, _T0 - timedelta(seconds=1)))
    assert _score(log, _T0) == 0.5


def test_a_live_record_cannot_be_dated_ahead_of_the_clock(tmp_path: Path) -> None:
    store = _log(tmp_path / "log.jsonl")
    with pytest.raises(DecisionLogError, match="ahead of recorder clock"):
        store.record_forward(_decision(), decision_instant=_T0 + timedelta(seconds=1))
    assert store.read().entries == ()


def test_appending_keeps_every_earlier_byte(tmp_path: Path) -> None:
    store = _log(tmp_path / "log.jsonl")
    store.record_forward(_decision("0.5"))
    first = store.path.read_bytes()
    store.record_forward(_decision("-0.5"))
    assert store.path.read_bytes().startswith(first)
    assert [e.target_weight for e in store.read().entries] == [Decimal("0.5"), Decimal("-0.5")]


def test_a_log_written_after_the_fact_is_never_called_live(tmp_path: Path) -> None:
    store = _log(tmp_path / "log.jsonl")
    store.record_forward(_decision())
    assert store.read().is_verified_forward
    store.append_retrospective(_decision(), decision_instant=_T0 - timedelta(days=30))
    assert store.read().provenance is DecisionProvenance.UNVERIFIED
    assert not store.read().is_verified_forward


def test_a_decision_older_than_its_hold_limit_is_reported_stale(tmp_path: Path) -> None:
    store = _log(tmp_path / "log.jsonl")
    store.record_forward(_decision())
    with pytest.raises(StaleDecisionError):
        _score(
            store.read(),
            _T0 + 2 * _HOUR,
            hold_policy=HoldPolicy.EXPIRE_AFTER_DURATION,
            max_hold_duration=_HOUR,
        )


def test_the_prompt_hash_identifies_the_prompt() -> None:
    assert hash_prompt("buy") == hashlib.sha256(b"buy").hexdigest()
    assert hash_prompt("buy") != hash_prompt("sell")


@pytest.mark.parametrize("cut", [1, 40])
def test_a_half_written_last_line_is_named_and_never_dropped_silently(
    tmp_path: Path, cut: int
) -> None:
    store = _log(tmp_path / "log.jsonl")
    store.record_forward(_decision("0.5"))
    store.record_forward(_decision("-0.5"))
    whole = store.path.read_bytes()
    # ``cut=1`` loses only the newline: the record is whole and still reads.
    store.path.write_bytes(whole[:-cut])

    with pytest.raises(TornDecisionLogError, match="line 2"):
        store.record_forward(_decision())
    assert store.path.read_bytes() == whole[:-cut]

    log, torn = store.read_complete_lines()
    if cut == 1:
        assert (len(store.read().entries), len(log.entries), torn) == (2, 2, None)
    else:
        with pytest.raises(TornDecisionLogError, match="line 2"):
            store.read()
        assert [e.target_weight for e in log.entries] == [Decimal("0.5")]
        assert torn is not None
        assert whole[:-cut].decode().endswith(torn)


def test_a_live_record_cannot_be_older_than_the_recording_lag(tmp_path: Path) -> None:
    store = _log(tmp_path / "log.jsonl")
    with pytest.raises(DecisionLogError, match="max_recording_lag"):
        store.record_forward(_decision(), decision_instant=_T0 - timedelta(minutes=6))
    assert store.read().entries == ()


@pytest.mark.parametrize(
    ("action", "score"),
    [(DecisionAction.BUY, 1.0), (DecisionAction.SELL, -1.0), (DecisionAction.EXIT, 0.0)],
)
def test_replay_scores_each_action(tmp_path: Path, action: DecisionAction, score: float) -> None:
    store = _log(tmp_path / "log.jsonl")
    store.record_forward(
        AgentDecision(
            instrument_id=_AAPL,
            model_id="model",
            prompt_hash=hash_prompt("prompt"),
            run_id="run",
            action=action,
        )
    )
    assert _score(store.read(), _T0) == score


def test_replay_orders_by_visibility_not_file_position(tmp_path: Path) -> None:
    store = _log(tmp_path / "log.jsonl")
    store.append_retrospective(_decision("0.125"), decision_instant=_T0)
    store.append_retrospective(_decision("-0.5"), decision_instant=_T0 - _HOUR)
    assert _score(store.read(), _T0) == 0.125


def test_an_invalid_earlier_line_is_not_read_past(tmp_path: Path) -> None:
    store = _log(tmp_path / "log.jsonl")
    store.record_forward(_decision())
    store.path.write_bytes(b"{}\n" + store.path.read_bytes())
    with pytest.raises(DecisionLogError, match="line 1"):
        store.read_complete_lines()


def test_a_whole_but_invalid_last_line_reports_its_own_error(tmp_path: Path) -> None:
    store = _log(tmp_path / "log.jsonl")
    store.path.write_text("{}")
    with pytest.raises(DecisionLogError, match="schema_version") as error:
        store.read()
    assert not isinstance(error.value, TornDecisionLogError)


def test_a_missing_log_reads_as_empty(tmp_path: Path) -> None:
    store = _log(tmp_path / "log.jsonl")
    assert store.read_complete_lines() == (DecisionLog(entries=()), None)
    assert store.read().entries == ()

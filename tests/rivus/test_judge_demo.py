"""``rivus-judge demo``: the story it tells is pinned to the prices shipped with the package."""

from __future__ import annotations

import importlib.util
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import requests

from rivus.adapters.local import judge_cli, judge_demo, rfc3161
from rivus.adapters.local.judge_prices import ShippedPriceSpec, load_shipped_prices
from rivus.core.backtesting.decision_judge import JudgeError, JudgeErrorCode
from tests.rivus.test_decision_log_tamper_and_anchor import _fake_token, _fake_verify

REPO = Path(__file__).resolve().parents[2]
MAX_COLUMNS = 100
TABLE_ROW = re.compile(r"^(?P<name>\S.*?)\s{2,}(?P<ret>\S+)\s{2,}(?P<says>\S.*)$")


class _Reply:
    status_code = 200

    def __init__(self, content: bytes) -> None:
        self.content = content


def _authority_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    def post(url: str, data: bytes, headers: dict[str, str], timeout: float) -> _Reply:
        return _Reply(_fake_token(data[-35:-3].hex(), datetime.now(timezone.utc)))

    monkeypatch.setattr(rfc3161.requests, "post", post)
    monkeypatch.setattr(rfc3161, "extract_token", lambda response: response)
    monkeypatch.setattr(rfc3161, "verify_timestamp", _fake_verify)


def _authority_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    def post(url: str, data: bytes, headers: dict[str, str], timeout: float) -> _Reply:
        raise requests.ConnectionError("no route to host")

    monkeypatch.setattr(rfc3161.requests, "post", post)


def _rows(output: str) -> dict[str, tuple[str, str]]:
    found = (TABLE_ROW.match(line) for line in output.splitlines())
    return {
        m["name"]: (m["ret"], m["says"])
        for m in found
        if m is not None and m["name"] != "Made-up agent"
    }


def test_demo_scores_the_cheat_and_every_way_it_is_caught(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _authority_answers(monkeypatch)
    monkeypatch.chdir(tmp_path)

    out = judge_demo.run_demo(["--chart", "cheat.svg"])

    assert _rows(out) == {
        "Buy and hold": ("-40.18%", "the baseline"),
        "Coin flip": ("-27.95%", "written afterwards"),
        "Cheat: reads each day's close first": ("+111.87%", "written afterwards"),
        "Same cheat, with typed-in live dates": ("+111.87%", "not time-proven"),
        "Same cheat, stamped today": ("+111.87%", "stamped afterwards"),
        "Same cheat, one line edited later": ("refused", "tampered, line 61"),
    }
    assert "MADE UP" in (tmp_path / "cheat.svg").read_text(encoding="utf-8")
    assert "cheat.svg" in out


def test_the_judge_command_runs_the_demo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _authority_answers(monkeypatch)
    monkeypatch.chdir(tmp_path)

    out = judge_cli.run(["demo"])

    assert _rows(out)["Same cheat, one line edited later"] == ("refused", "tampered, line 61")
    assert (tmp_path / "rivus-judge-demo.svg").is_file()


def test_demo_output_fits_a_100_column_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _authority_answers(monkeypatch)
    monkeypatch.chdir(tmp_path)

    out = judge_demo.run_demo([])

    assert max(len(line) for line in out.splitlines()) <= MAX_COLUMNS


def test_demo_says_so_when_the_stamp_fails_and_scores_the_other_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _authority_unreachable(monkeypatch)
    monkeypatch.chdir(tmp_path)

    out = judge_demo.run_demo([])

    rows = _rows(out)
    assert rows["Same cheat, stamped today"][0] == "-"
    assert "no route to host" in out
    assert rows["Same cheat, one line edited later"][0] == "refused"
    assert rows["Same cheat, with typed-in live dates"][0] == "+111.87%"


def test_demo_refuses_an_unwritable_chart_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _authority_unreachable(monkeypatch)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(JudgeError) as caught:
        judge_demo.run_demo(["--chart", "nonexistent_dir/out.svg"])

    assert caught.value.code is JudgeErrorCode.BAD_CHART_PATH


def test_shipped_prices_are_one_unbroken_run_of_daily_bars() -> None:
    first = judge_demo.FIRST_BAR_OPEN + timedelta(days=1) - timedelta(minutes=1)
    until = judge_demo.LAST_BAR_OPEN + timedelta(days=1)

    prices = load_shipped_prices(
        ShippedPriceSpec(judge_demo.prices_path(), judge_demo.INSTRUMENT, "source", "chart"),
        first,
        until,
    )

    assert prices.opens[0] == judge_demo.FIRST_BAR_OPEN
    assert prices.opens[-1] == judge_demo.LAST_BAR_OPEN
    assert all(
        b - a == timedelta(days=1) for a, b in zip(prices.opens, prices.opens[1:], strict=False)
    )
    assert prices.gaps == ()


def _price_check():
    spec = importlib.util.spec_from_file_location(
        "check_demo_prices", REPO / "scripts" / "check_demo_prices.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_price_check_passes_on_the_exchange_rows_and_names_a_changed_row(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    check = _price_check()
    shipped = judge_demo.prices_path().read_text(encoding="utf-8").splitlines()[1:]
    monkeypatch.setattr("sys.argv", ["check_demo_prices.py"])

    monkeypatch.setattr(check, "exchange_rows", lambda: list(shipped))
    assert check.main() == 0

    changed = [*shipped[:9], shipped[9].replace(",", ",9", 1), *shipped[10:]]
    monkeypatch.setattr(check, "exchange_rows", lambda: changed)
    assert check.main() == 1
    assert "line 11" in capsys.readouterr().out

"""``rivus-judge`` outcomes on hand-made bars served through the real Binance connector.

The bars are synthetic and exist only here.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta, timezone
from decimal import ROUND_DOWN, Decimal
from pathlib import Path
from xml.etree import ElementTree

import pytest

from rivus.adapters.binance import client as binance_client
from rivus.adapters.local import judge_cli
from rivus.core.backtesting.decision_judge import (
    Costs,
    JudgeError,
    JudgeErrorCode,
    Prices,
    Selection,
    judge,
)
from rivus.core.backtesting.decision_judge_report import axis_ticks, pair_name
from rivus.core.contracts.decision_log import (
    AgentDecision,
    DecisionAction,
    DecisionLog,
    parse_decision_record,
    serialize_decision_record,
    stamp_forward_decision,
    stamp_retrospective_decision,
)
from rivus.core.market_data.client import Bar

T0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
REPO = Path(__file__).resolve().parents[2]
# (open, close) of consecutive 1h bars; bar k closes at T0 + (k + 1) hours.
PRICES = ((100, 100), (100, 104), (110, 110), (110, 108), (120, 121))


class _Response:
    status_code = 200

    def __init__(self, rows: list[list[object]]) -> None:
        self._rows = rows

    def json(self) -> list[list[object]]:
        return self._rows


def klines(prices: tuple[tuple[int, int], ...], skip: tuple[int, ...] = (), volume: str = "1000"):
    rows = [
        [
            int((T0 + k * HOUR).timestamp() * 1000),
            str(o),
            str(max(o, c)),
            str(min(o, c)),
            str(c),
            volume,
        ]
        for k, (o, c) in enumerate(prices)
        if k not in skip
    ]

    def get(url: str, params: dict[str, str], timeout: float) -> _Response:
        low, high = int(params["startTime"]), int(params["endTime"])
        return _Response([row for row in rows if low <= int(str(row[0])) <= high])

    return get


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)

    def install(prices: tuple[tuple[int, int], ...] = PRICES, **kwargs) -> None:
        monkeypatch.setattr(binance_client.requests, "get", klines(prices, **kwargs))

    install()
    return install


def decision(
    instant: datetime, word: str, *, live: bool = False, instrument: str = "binance_spot:BTCUSDT"
) -> str:
    payload = AgentDecision(
        instrument_id=instrument,
        model_id="m",
        prompt_hash="h",
        run_id="r",
        action=DecisionAction(word),
    )
    record = (
        stamp_forward_decision(payload, recorded_at=instant)
        if live
        else stamp_retrospective_decision(payload, decision_instant=instant)
    )
    return serialize_decision_record(record)


def write_log(path: Path, *lines: str) -> str:
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return str(path)


def judged(log: str, *extra: str, bars: int = len(PRICES)) -> dict:
    until = (T0 + bars * HOUR).isoformat()
    return json.loads(judge_cli.run([log, "--until", until, "--json", *extra]))


def test_fees_and_slippage_match_hand_calculation(serve, tmp_path: Path) -> None:
    log = write_log(
        tmp_path / "d.jsonl",
        decision(T0 + HOUR, "buy"),
        decision(T0 + 3 * HOUR, "exit"),
    )

    result = judged(log)

    # Buy sized at 100 units (10000/100) is trimmed at the 100.05 open so gross <= 1x equity.
    qty = (Decimal("10000") / (Decimal("100.05") * Decimal("1.001"))).quantize(
        Decimal("0.00000001"), rounding=ROUND_DOWN
    )
    buy_fee = qty * Decimal("100.05") * Decimal("0.001")
    cash = Decimal("10000") - Decimal("100.05") * qty - buy_fee
    # Sell at the open 110 * 0.9995.
    sell_fee = qty * Decimal("109.945") * Decimal("0.001")
    cash += Decimal("109.945") * qty - sell_fee
    assert result["agent_return"] == pytest.approx(float(cash / 10000 - 1))
    assert result["fees_paid"] == pytest.approx(float(buy_fee + sell_fee))
    expected_slippage = qty * (Decimal("0.05") + Decimal("0.055"))
    assert result["slippage_paid"] == pytest.approx(float(expected_slippage))
    # Buy-and-hold is the same engine with one buy: the same entry, marked at the last close 121.
    held = Decimal("10000") - Decimal("100.05") * qty - buy_fee + qty * Decimal("121")
    assert result["buy_and_hold_return"] == pytest.approx(float(held / 10000 - 1))
    assert result["trades"] == 2
    assert result["enough_trades"] is False
    assert len(result["log_sha256"]) == 64


@pytest.mark.parametrize(
    ("instant", "fill_open"),
    [
        (T0 + 2 * HOUR - timedelta(microseconds=1), 103),  # before a close: the next open
        (T0 + 2 * HOUR, 103),  # exactly at a close: the bar opening at that instant
        (T0 + 2 * HOUR + timedelta(microseconds=1), 105),  # just after: one bar later
        (T0 + 4 * HOUR, 107),
        (T0 + 5 * HOUR - timedelta(microseconds=1), None),  # no later open inside the period
    ],
)
def test_a_decision_fills_at_the_first_open_after_it_is_visible(
    serve, tmp_path: Path, instant: datetime, fill_open: int | None
) -> None:
    serve(((100, 100), (101, 102), (103, 104), (105, 106), (107, 108)))
    # The early "hold" starts the period at bar 0, so a leak of the later buy would show.
    log = write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "hold"), decision(instant, "buy"))

    result = judged(log)

    if fill_open is None:
        assert result["trades"] == 0
        return
    assert result["trades"] == 1
    assert result["slippage_paid"] == pytest.approx(fill_open * 0.0005 * result["final_position"])


def test_line_order_changes_no_number_but_is_never_called_live(serve, tmp_path: Path) -> None:
    lines = [
        decision(T0 + HOUR, "buy", live=True),
        decision(T0 + 3 * HOUR, "exit", live=True),
    ]
    ordered = judged(write_log(tmp_path / "d.jsonl", *lines))
    shuffled = judged(write_log(tmp_path / "d.jsonl", *reversed(lines)))

    assert ordered["claims_recorded_live"] is True
    assert shuffled["claims_recorded_live"] is False
    for key in ("agent_return", "agent_max_drawdown", "trades", "fees_paid", "final_position"):
        assert shuffled[key] == ordered[key]


def test_a_missing_bar_is_refused_not_filled(serve, tmp_path: Path) -> None:
    serve(skip=(2,))
    log = write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "buy"))

    with pytest.raises(JudgeError) as refused:
        judged(log)

    assert refused.value.code is JudgeErrorCode.MISSING_BARS
    assert "no 1h bars opening from 2026-06-01 02:00" in refused.value.message


def test_bars_without_trades_delay_the_fill_and_are_reported(serve, tmp_path: Path) -> None:
    serve(volume="0")
    log = write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "buy"))

    result = judged(log)

    assert result["trades"] == 0
    assert any("no trades at the venue" in note for note in result["notes"])


def test_buy_and_hold_as_a_log_is_exactly_the_buy_and_hold_line(serve, tmp_path: Path) -> None:
    serve(((100, 100), (103, 90), (90, 115), (110, 108), (108, 130)))

    result = judged(write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "buy")))

    assert result["agent_return"] == result["buy_and_hold_return"]
    assert result["agent_max_drawdown"] == result["buy_and_hold_max_drawdown"]


@pytest.mark.parametrize("first", ["buy", "sell"])
def test_an_exit_on_the_very_next_bar_closes_the_position(
    serve, tmp_path: Path, first: str
) -> None:
    serve(((100, 100), (100, 100), (100, 90), (90, 80), (80, 70)))
    log = write_log(
        tmp_path / "d.jsonl", decision(T0 + HOUR, first), decision(T0 + 2 * HOUR, "exit")
    )

    result = judged(log, "--allow-short", "--fee-bps", "0", "--slippage-bps", "0")

    assert (result["trades"], result["final_position"]) == (2, 0.0)
    assert result["agent_return"] == 0.0


def test_an_order_larger_than_the_bar_keeps_filling_and_is_reported(serve, tmp_path: Path) -> None:
    serve(volume="30")
    log = write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "buy"))

    result = judged(log)

    # 30 a bar for three bars (90), then the fourth fill at 120.06 is trimmed to 1x equity.
    assert 90.0 < result["final_position"] < 100.0
    assert result["trades"] == 1
    assert any("agent order could not trade at once" in note for note in result["notes"])
    assert not any("never completed" in note for note in result["notes"])
    assert result["agent_return"] == result["buy_and_hold_return"]


def test_selling_is_refused_on_spot_unless_shorts_are_asked_for(serve, tmp_path: Path) -> None:
    log = write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "sell"))

    with pytest.raises(JudgeError) as refused:
        judged(log)

    assert refused.value.code is JudgeErrorCode.SHORT_NOT_ALLOWED
    assert "exit" in refused.value.fix
    assert judged(log, "--allow-short")["final_position"] < 0


def test_a_decision_written_down_later_fills_only_after_it_was_written(
    serve, tmp_path: Path
) -> None:
    serve(((100, 100), (101, 102), (103, 104), (105, 106), (107, 108)))
    payload = AgentDecision(
        instrument_id="binance_spot:BTCUSDT",
        model_id="m",
        prompt_hash="h",
        run_id="r",
        action=DecisionAction.BUY,
    )
    record = stamp_forward_decision(
        payload,
        recorded_at=T0 + 2 * HOUR + timedelta(seconds=1),
        decision_instant=T0 + 2 * HOUR - timedelta(seconds=1),
    )
    log = write_log(
        tmp_path / "d.jsonl",
        decision(T0 + HOUR, "hold", live=True),
        serialize_decision_record(record),
    )

    result = judged(log)

    # Dated before the 02:00 close but written after it: the 03:00 open, not the 02:00 one.
    assert result["slippage_paid"] == pytest.approx(105 * 0.0005 * result["final_position"])


def test_an_account_that_reaches_zero_stops_there(serve, tmp_path: Path) -> None:
    serve(((100, 100), (100, 150), (150, 320), (320, 60), (60, 60)))
    log = write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "sell"))

    result = judged(log, "--allow-short")

    assert result["agent_return"] == -1.0
    assert result["agent_max_drawdown"] == 1.0
    assert result["wiped_out_at"] == (T0 + 3 * HOUR).isoformat()
    assert not any("Still holding" in line for line in result["caveats"])


def test_small_weight_changes_do_not_add_up_to_enough_trades(serve, tmp_path: Path) -> None:
    serve(tuple((100, 100) for _ in range(45)))
    lines = [weighted(T0 + (k + 1) * HOUR, "1" if k % 2 else "0.9") for k in range(42)]

    result = judged(write_log(tmp_path / "d.jsonl", *lines), bars=45)

    assert result["trades"] >= 30
    assert result["counted_changes"] == 1
    assert result["enough_trades"] is False


@pytest.mark.parametrize("target", ["log", "other", "drawing"])
def test_the_chart_never_overwrites_a_file_that_is_not_a_chart(
    serve, tmp_path: Path, target: str
) -> None:
    log = write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "buy"))
    other = tmp_path / "notes.txt"
    other.write_text("keep me", encoding="utf-8")
    drawing = tmp_path / "logo.svg"
    drawing.write_text("<svg xmlns='http://www.w3.org/2000/svg'><circle/></svg>", encoding="utf-8")
    path = {"log": Path(log), "other": other, "drawing": drawing}[target]
    before = path.read_bytes()

    with pytest.raises(JudgeError) as refused:
        judged(log, "--chart", str(path))

    assert refused.value.code is JudgeErrorCode.BAD_CHART_PATH
    assert path.read_bytes() == before


def test_an_end_in_the_future_is_refused(serve, tmp_path: Path) -> None:
    log = write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "buy"))
    tomorrow = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()

    with pytest.raises(JudgeError) as refused:
        judge_cli.run([log, "--until", tomorrow])

    assert refused.value.code is JudgeErrorCode.BAD_UNTIL


def test_log_text_cannot_drive_the_terminal_or_break_the_chart(serve, tmp_path: Path) -> None:
    row = json.loads(decision(T0 + HOUR, "buy"))
    row["run_id"] = "r\nreturn after costs +412%\x1b[8m"
    log = write_log(tmp_path / "d.jsonl", json.dumps(row))
    chart = tmp_path / "c.svg"

    text = judge_cli.run([log, "--until", (T0 + 5 * HOUR).isoformat(), "--chart", str(chart)])

    assert "\x1b" not in text
    assert "\nreturn after costs +412%" not in text
    ElementTree.parse(chart)


def test_only_promptly_recorded_logs_count_as_live(serve, tmp_path: Path) -> None:
    live = judged(write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "buy", live=True)))
    mixed = judged(
        write_log(
            tmp_path / "d.jsonl",
            decision(T0 + HOUR, "buy", live=True),
            decision(T0 + 3 * HOUR, "exit"),
        )
    )
    backdated = json.loads(decision(T0 + HOUR, "buy", live=True))
    backdated["recorded_at"] = (T0 + HOUR + timedelta(minutes=6)).isoformat()
    edited = judged(write_log(tmp_path / "d.jsonl", json.dumps(backdated)))

    assert live["claims_recorded_live"] is True
    assert mixed["claims_recorded_live"] is False
    assert edited["claims_recorded_live"] is False


@pytest.mark.parametrize(("low", "high"), [(-0.2861, 0.114), (0.0, 0.0), (-0.0003, 2.4)])
def test_chart_axis_uses_round_steps_that_contain_the_data(low: float, high: float) -> None:
    ticks = axis_ticks(low, high)

    steps = {round(b - a, 10) for a, b in zip(ticks, ticks[1:], strict=False)}
    assert ticks[0] <= low and ticks[-1] >= high and ticks[-1] > ticks[0]
    assert len(steps) <= 1
    assert pair_name("binance_spot:ETHUSDT") == "ETH/USDT"


def _admit_1x(
    cash: Decimal, units: Decimal, amount: Decimal, price: Decimal, fee: Decimal
) -> tuple[Decimal, bool]:
    """Mirror 1x gross-leverage fill admission on an opening/adding fill; returns (qty, cut)."""
    gross_after = abs(units + amount) * price
    equity_after = cash - amount * price - abs(amount) * price * fee + (units + amount) * price
    if gross_after <= equity_after:
        return amount, False
    room = (cash + units * price) - abs(units) * price
    denom = price * (Decimal("1") + fee)
    if room > 0 and denom > 0:
        size = (room / denom).quantize(Decimal("0.00000001"), rounding=ROUND_DOWN)
        if size > 0 and size * price >= Decimal("1"):
            return (size if amount > 0 else -size), True
    return Decimal("0"), True


def ledger(
    bars: list[tuple[float, float, float]], targets: dict[int, float], fee: float, slip: float
) -> tuple[list[float], int]:
    """Cash and units worked out by hand, sharing no code with the engine.

    ``bars`` are (open, close, volume); ``targets`` maps a bar to the weight decided by its close.
    """
    fee_d, slip_d = Decimal(str(fee)), Decimal(str(slip))
    cash, units, waiting, target = Decimal("10000"), Decimal("0"), Decimal("0"), Decimal("0")
    equity, order, counted = [], 0, set()
    for index, (open_f, close_f, volume_f) in enumerate(bars):
        open_, close, volume = Decimal(str(open_f)), Decimal(str(close_f)), Decimal(str(volume_f))
        if waiting and volume:
            amount = max(-volume, min(volume, waiting))
            price = open_ * (Decimal("1") + slip_d if amount > 0 else Decimal("1") - slip_d)
            cut = False
            if units != 0 and units * amount < 0 and abs(amount) > abs(units):
                closing = -units
                cash_mid = cash - closing * price - abs(closing) * price * fee_d
                opening, cut = _admit_1x(cash_mid, Decimal("0"), amount + units, price, fee_d)
                amount = closing + opening
            elif not (units != 0 and units * amount < 0 and abs(amount) <= abs(units)):
                amount, cut = _admit_1x(cash, units, amount, price, fee_d)
            if amount:
                cash -= amount * price + abs(amount) * price * fee_d
                units += amount
                waiting = Decimal("0") if cut else waiting - amount
                counted.add(order)
            elif cut:
                waiting = Decimal("0")
        if index in targets and Decimal(str(targets[index])) != target:
            target = Decimal(str(targets[index]))
            waiting = target * (cash + units * close) / close - units
            waiting = Decimal("0") if abs(waiting) < Decimal("1e-9") else waiting
            order += 1
        equity.append(float(cash + units * close))
    return equity, len(counted)


@pytest.mark.parametrize("seed", range(6))
def test_random_logs_match_an_independent_calculator(seed: int) -> None:
    rng = random.Random(seed)
    for trial in range(25):
        close, rows = 100.0, []
        for _ in range(30):
            open_ = close * rng.choice([1.0, 1.0, 0.9, 1.1])  # price gaps between bars
            close = round(open_ * rng.uniform(0.92, 1.08), 2)
            volume = rng.choice([1e6, 1e6, 1e6, 25.0, 0.0])  # full, thin and empty bars
            rows.append((open_, close, volume))
        chosen = sorted(rng.sample(range(30), rng.randint(2, 20)))  # many are consecutive
        weights = ["0", "0.25", "0.5", "0.6", "1"]
        if seed % 2:
            weights += ["-0.5", "-1"]
        targets = {i: rng.choice(weights) for i in [0, *chosen]}
        fee, slip = rng.choice([(0.0, 0.0), (10.0, 5.0), (50.0, 20.0)])
        bars = [
            Bar("binance_spot:BTCUSDT", T0 + k * HOUR, o, max(o, c), min(o, c), c, v)
            for k, (o, c, v) in enumerate(rows)
        ]
        log = DecisionLog(
            tuple(
                parse_decision_record(weighted(T0 + (i + 1) * HOUR, w)) for i, w in targets.items()
            )
        )

        opens = tuple(b.timestamp for b in bars)
        prices = Prices(
            tuple(bars), opens, tuple(at + HOUR for at in opens), (), "test", (), None, "test", ()
        )

        result = judge(Selection(log, "", 1, False), prices, "1h", Costs(Decimal(10000), fee, slip))

        numbers = {i: float(w) for i, w in targets.items()}
        agent, trades = ledger(rows, numbers, fee / 1e4, slip / 1e4)
        hold, _ = ledger(rows, {0: 1.0}, fee / 1e4, slip / 1e4)
        where = f"seed {seed} trial {trial} targets {targets}"
        if result.wiped_out_at is None:
            assert [p.agent for p in result.curve[1:]] == pytest.approx(agent[1:], rel=1e-9), where
        assert [p.buy_and_hold for p in result.curve[1:]] == pytest.approx(hold[1:], rel=1e-9)
        assert result.trades == trades, where


def weighted(instant: datetime, weight: str) -> str:
    payload = AgentDecision(
        instrument_id="binance_spot:BTCUSDT",
        model_id="m",
        prompt_hash="h",
        run_id="r",
        target_weight=Decimal(weight),
    )
    return serialize_decision_record(
        stamp_retrospective_decision(payload, decision_instant=instant)
    )


def test_two_processes_print_identical_output_and_chart(tmp_path: Path) -> None:
    log = write_log(
        tmp_path / "d.jsonl", decision(T0 + HOUR, "buy"), decision(T0 + 3 * HOUR, "sell")
    )
    script = textwrap.dedent(
        """
        import sys
        from tests.rivus.test_decision_judge import PRICES, binance_client, judge_cli, klines
        binance_client.requests.get = klines(PRICES)
        sys.exit(judge_cli.main(sys.argv[1:]))
        """
    )

    def once(seed: str, name: str, *extra: str) -> subprocess.CompletedProcess[str]:
        work = tmp_path / name
        work.mkdir()
        return subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                log,
                "--allow-short",
                "--until",
                (T0 + 5 * HOUR).isoformat(),
                *extra,
            ],
            cwd=work,
            env={**os.environ, "PYTHONPATH": str(REPO), "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=False,
        )

    first, second = once("1", "a"), once("2", "b")
    assert first.returncode == 0, first.stderr
    assert first.stdout == second.stdout
    assert (tmp_path / "a/d.judge.svg").read_bytes() == (tmp_path / "b/d.judge.svg").read_bytes()
    assert "no borrow" in first.stdout

    refused = once("3", "c", "--json", "--instrument", "binance_spot:ETHUSDT")
    error = json.loads(refused.stdout)
    assert refused.returncode == 2
    assert error["ok"] is False
    assert error["error"]["code"] == "NO_MATCHING_DECISIONS"
    assert error["error"]["message"] and error["error"]["fix"]


# NYSE sessions around Labor Day 2026 (no session on Sep 5, 6 or 7): date, open, close.
STOCK_DAYS = (
    ("2026-09-03", 100, 100),
    ("2026-09-04", 100, 102),
    ("2026-09-08", 104, 108),
    ("2026-09-09", 110, 112),
)


def stock_rows(days: tuple[tuple[str, int, int], ...] = STOCK_DAYS) -> list[str]:
    return [f"{d}T00:00:00-04:00,{o},{max(o, c)},{min(o, c)},{c},1000000" for d, o, c in days]


def price_file(tmp_path: Path, rows: list[str]) -> str:
    return write_log(tmp_path / "p.csv", "time,open,high,low,close,volume", *rows)


@pytest.mark.parametrize(
    ("decided_utc", "fill_open", "sized_at"),
    [
        ("2026-09-04T15:00:00+00:00", 104, 102),  # during Friday: next session is Tuesday
        ("2026-09-04T21:00:00+00:00", 104, 102),  # after Friday's close
        ("2026-09-08T13:30:00+00:00", 104, 102),  # exactly Tuesday's open
        ("2026-09-08T13:31:00+00:00", 110, 108),  # one minute late: Wednesday's open
    ],
)
def test_stock_day_decision_fills_at_the_next_session_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decided_utc: str, fill_open: int, sized_at: int
) -> None:
    monkeypatch.chdir(tmp_path)
    instant = datetime.fromisoformat(decided_utc)
    log = write_log(tmp_path / "d.jsonl", decision(instant, "buy", instrument="us_equity:TEST"))

    result = json.loads(
        judge_cli.run([log, "--bars", price_file(tmp_path, stock_rows()), "--json"])
    )

    fill_price = Decimal(fill_open) * Decimal("1.0005")
    quantity = (Decimal("10000") / (fill_price * Decimal("1.001"))).quantize(
        Decimal("0.00000001"), rounding=ROUND_DOWN
    )
    cash = Decimal("10000") - quantity * fill_price * Decimal("1.001")
    assert result["agent_return"] == pytest.approx(float((cash + quantity * 112) / 10_000 - 1))
    assert result["buy_and_hold_return"] == pytest.approx(result["agent_return"])
    assert set(result["price_caveats"]) <= set(result["caveats"])


@pytest.mark.parametrize(
    ("rows", "code"),
    [
        (stock_rows(STOCK_DAYS[:2] + STOCK_DAYS[3:]), "MISSING_BARS"),
        (stock_rows((*STOCK_DAYS, ("2026-09-12", 1, 1))), "BAD_BARS_FILE"),  # a Saturday
        (stock_rows(STOCK_DAYS[::-1]), "BAD_BARS_FILE"),
        (stock_rows(STOCK_DAYS[:2] + STOCK_DAYS[1:]), "BAD_BARS_FILE"),
        ([r.replace("-04:00", "") for r in stock_rows()], "BAD_BARS_FILE"),
        ([*stock_rows()[:3], "2026-09-09T00:00:00Z,110,109,108,112,1"], "BAD_BARS_FILE"),
    ],
    ids=["gap", "not a session", "wrong order", "duplicate", "no zone", "impossible price"],
)
def test_a_bad_price_file_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: list[str], code: str
) -> None:
    monkeypatch.chdir(tmp_path)
    instant = datetime.fromisoformat("2026-09-04T21:00:00+00:00")
    log = write_log(tmp_path / "d.jsonl", decision(instant, "buy", instrument="us_equity:TEST"))

    with pytest.raises(JudgeError) as refused:
        judge_cli.run([log, "--bars", price_file(tmp_path, rows), "--until", "2026-09-10"])

    assert refused.value.code.value == code


def test_an_order_from_the_last_bar_is_late_not_short_of_volume(serve, tmp_path: Path) -> None:
    log = write_log(
        tmp_path / "d.jsonl", decision(T0 + HOUR, "buy"), decision(T0 + 5 * HOUR, "exit")
    )

    notes = judged(log, bars=5)["notes"]

    assert notes == ["1 decision made too late to fill inside the period"]


def test_a_price_gap_is_named_and_refused_unless_allowed(serve, tmp_path: Path) -> None:
    serve(PRICES, skip=(2,))
    log = write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "buy"))

    with pytest.raises(JudgeError) as refused:
        judged(log)
    result = judged(log, "--allow-gaps")

    assert refused.value.code is JudgeErrorCode.MISSING_BARS
    assert "from 2026-06-01 02:00 to 2026-06-01 02:00 UTC (1 missing)" in refused.value.message
    assert len(result["gaps"]) == 1
    assert any(result["gaps"][0] in line for line in result["caveats"])


def test_a_two_column_file_scores_like_the_log_and_is_never_live(serve, tmp_path: Path) -> None:
    log = write_log(
        tmp_path / "d.jsonl",
        decision(T0 + HOUR, "buy", live=True),
        decision(T0 + 3 * HOUR, "exit", live=True),
    )
    weights = write_log(
        tmp_path / "w.csv",
        "time,target_weight",
        f"{(T0 + HOUR).isoformat()},1",
        f"{(T0 + 3 * HOUR).isoformat()},0",
    )

    from_log = judged(log)
    from_weights = judged(weights, "--instrument", "binance_spot:BTCUSDT")

    assert from_weights["agent_return"] == from_log["agent_return"]
    assert from_log["claims_recorded_live"] is True
    assert from_weights["claims_recorded_live"] is False


def scored_stock(tmp_path: Path, price_text: str, weights: str = "2026-09-04,1") -> dict:
    """A two-column decisions file scored against a price file written as ``price_text``."""
    prices = tmp_path / "p.csv"
    prices.write_bytes(price_text.encode("utf-8"))
    decisions = write_log(tmp_path / "w.csv", "time,target_weight", weights)
    return json.loads(
        judge_cli.run(
            [decisions, "--instrument", "us_equity:TEST", "--bars", str(prices), "--json"]
        )
    )


def export(header: str, row: str, newline: str = "\n", bom: str = "") -> str:
    """``STOCK_DAYS`` in the shape of one vendor's or tool's download."""
    lines = [row.format(day=d, o=o, h=max(o, c), low=min(o, c), c=c) for d, o, c in STOCK_DAYS]
    return bom + newline.join([header, *lines]) + newline


YAHOO = export("Date,Open,High,Low,Close,Adj Close,Volume", "{day},{o},{h},{low},{c},1,900000")


@pytest.mark.parametrize(
    "text",
    [
        YAHOO,
        export("Date,Open,High,Low,Close,Volume", "{day},{o},{h},{low},{c},900000"),
        export(
            "date,OPEN,High,low,Close,Volume",
            "{day} 00:00:00-04:00,{o},{h},{low},{c},900000",
            newline="\r\n",
            bom="\ufeff",
        ),
        export("Date,Open,High,Low,Close,Volume", "{day},{o},{h},{low},{c},900000", newline="\r"),
        YAHOO.replace("\n", "\n1999-01-04,1,1,1,1,1,5\n", 1) + ",,,,,,\n",
    ],
    ids=["yahoo", "stooq", "spreadsheet", "old mac line ends", "a 1999 row and a blank row"],
)
def test_common_exports_read_and_a_plain_date_acts_after_that_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    monkeypatch.chdir(tmp_path)

    result = scored_stock(tmp_path, text)

    # Decided "2026-09-04": sized at that close (102), filled at Tuesday's open (104), trimmed to 1x
    # at the fill price. Reading the date as midnight would have filled at Friday's open of 100.
    fill_price = Decimal("104") * Decimal("1.0005")
    quantity = (Decimal("10000") / (fill_price * Decimal("1.001"))).quantize(
        Decimal("0.00000001"), rounding=ROUND_DOWN
    )
    cash = Decimal("10000") - quantity * fill_price * Decimal("1.001")
    assert result["agent_return"] == pytest.approx(float((cash + quantity * 112) / 10_000 - 1))
    assert any("plain dates" in note for note in result["notes"])
    assert result["claims_recorded_live"] is False


@pytest.mark.parametrize(
    ("text", "change"),
    [
        (
            export("Date,Close/Last,Volume,Open,High,Low", "{day},${c},9,${o},${h},${low}"),
            "rename or reorder the columns",
        ),
        (export("Date,Open,High,Low,Close,Volume", "{day},${o},{h},{low},{c},9"), "dollar signs"),
        (
            export("Date,Open,High,Low,Close,Volume", '{day},{o},{h},{low},{c},"9,000"'),
            "thousands separators",
        ),
        (export("Date,Open,High,Low,Close,Volume", "09/04/2026,{o},{h},{low},{c},9"), "2026-12-01"),
        (
            export("Date,Open,High,Low,Close,Volume", "{day}T20:00:00-04:00,{o},{h},{low},{c},9"),
            "session date alone",
        ),
        (
            "Date,Open,High,Low,Close,Volume\n2026-09-08,1,1,1,1,1\n2026-09-04,1,1,1,1,1\n",
            "oldest first",
        ),
        ('Date,Open,High,Low,Close,Volume\n2026-09-08,"1\n', "line"),
    ],
    ids=["nasdaq", "dollars", "thousands", "us dates", "shifted", "newest first", "stray quote"],
)
def test_a_price_file_that_needs_a_change_says_which(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str, change: str
) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(JudgeError) as refused:
        scored_stock(tmp_path, text)

    assert refused.value.code is JudgeErrorCode.BAD_BARS_FILE
    assert change in refused.value.message


@pytest.mark.parametrize("weight", ["50%", "50", "half", ""])
def test_a_weight_that_is_not_a_share_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, weight: str
) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(JudgeError) as refused:
        scored_stock(tmp_path, YAHOO, f"2026-09-04,{weight}")

    assert "0.5 for half" in refused.value.message


def test_an_unadjusted_split_is_warned_about(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    halved = YAHOO.replace("2026-09-09,110,112,110,112", "2026-09-09,54,56,54,56")

    result = scored_stock(tmp_path, halved)

    assert any("CHECK 2026-09-09" in line for line in result["caveats"])


@pytest.mark.parametrize(
    "case",
    [
        ("binance_spot:BTCUSDT", "time", 1, "1h", "open_time"),
        ("binance_spot:BTCUSDT", "open_time", 24, "1h", "--bar 1d"),
        ("binance_spot:BTCUSDT", "open_time", 1, "1d", "--bar 1h"),
        ("binance_perp:BTCUSDT", "open_time", 1, "1h", "us_equity"),
        ("us_equity:", "Date", 24, "1d", "no symbol"),
    ],
)
def test_a_crypto_file_or_instrument_that_would_mislead_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: tuple[str, str, int, str, str]
) -> None:
    instrument, header, hours, bar, say = case
    monkeypatch.chdir(tmp_path)
    rows = [f"{(T0 + k * hours * HOUR).isoformat()},1,1,1,1,9" for k in range(4)]
    prices = write_log(tmp_path / "p.csv", f"{header},open,high,low,close,volume", *rows)
    log = write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "buy", instrument=instrument))

    with pytest.raises(JudgeError) as refused:
        judge_cli.run([log, "--bars", prices, "--bar", bar])

    assert say in f"{refused.value.message} {refused.value.fix}"


@pytest.mark.parametrize(("hours", "bar"), [(4, "1h"), (2, "1h"), (7 * 24, "1d")])
def test_wider_rows_are_refused_even_when_gaps_are_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hours: int, bar: str
) -> None:
    monkeypatch.chdir(tmp_path)
    rows = [f"{(T0 + k * hours * HOUR).isoformat()},1,1,1,1,9" for k in range(4)]
    prices = write_log(tmp_path / "p.csv", "open_time,open,high,low,close,volume", *rows)
    log = write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "buy"))

    with pytest.raises(JudgeError) as refused:
        judge_cli.run([log, "--bars", prices, "--bar", bar, "--allow-gaps"])

    assert refused.value.code is JudgeErrorCode.BAD_BARS_FILE
    assert f"not {bar}" in refused.value.message


@pytest.mark.parametrize(
    ("days", "say"),
    [
        (["2026-09-04", "2026-09-11", "2026-09-18"], "one row per day"),
        (["2026-09-04T10:30:00-04:00", "2026-09-04T11:30:00-04:00"], "for the whole session"),
    ],
    ids=["weekly", "hourly"],
)
def test_a_stock_file_that_is_not_daily_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, days: list[str], say: str
) -> None:
    monkeypatch.chdir(tmp_path)
    text = "\n".join(["Date,Open,High,Low,Close,Volume", *(f"{d},1,1,1,1,9" for d in days)])

    with pytest.raises(JudgeError) as refused:
        scored_stock(tmp_path, text)

    assert say in refused.value.message


def test_a_plain_until_date_includes_that_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    log = write_log(tmp_path / "w.csv", "time,target_weight", "2026-09-04,1")
    prices = price_file(tmp_path, stock_rows())

    result = json.loads(
        judge_cli.run(
            [
                log,
                "--instrument",
                "us_equity:TEST",
                "--bars",
                prices,
                "--until",
                "2026-09-09",
                "--json",
            ]
        )
    )

    assert result["end"].startswith("2026-09-09")


# (time as written, midnight for crypto, midnight for a stock)
MIDNIGHTS = (
    ("2026-09-08T00:00:00+00:00", True, True),
    ("2026-09-08T00:00:00-04:00", True, True),
    ("2026-09-08T00:00:00+08:00", True, True),
    ("2026-09-08T00:00:00+05:30", True, True),
    ("2026-09-08T04:00:00+00:00", False, True),  # New York midnight in summer
    ("2026-12-08T05:00:00+00:00", False, True),  # and in winter
    ("2026-09-08T20:00:00-04:00", True, False),  # 00:00 UTC, an evening in New York
)


@pytest.mark.parametrize(
    "shape", [(f, m) for f in ("csv", "jsonl") for m in ("stock", "crypto")], ids="-".join
)
@pytest.mark.parametrize("case", MIDNIGHTS, ids=[stamp for stamp, _, _ in MIDNIGHTS])
def test_midnight_is_judged_by_the_time_written_and_the_market(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[str, str],
    case: tuple[str, bool, bool],
) -> None:
    (form, market), (stamp, crypto, stock) = shape, case
    monkeypatch.chdir(tmp_path)
    december = stamp.startswith("2026-12")
    if market == "stock":
        instrument, midnight = "us_equity:TEST", stock
        days = ("12-04", "12-07", "12-08", "12-09") if december else ("09-04", "09-08", "09-09")
        rows = [f"2026-{d},1,1,1,1,9" for d in days]
        header = "Date,open,high,low,close,volume"
    else:
        instrument, midnight = "binance_spot:BTCUSDT", crypto
        month = 12 if december else 9
        rows = [f"2026-{month:02}-{d:02}T00:00:00Z,1,1,1,1,9" for d in range(6, 12)]
        header = "open_time,open,high,low,close,volume"
    prices = write_log(tmp_path / "p.csv", header, *rows)
    if form == "csv":
        decisions = write_log(tmp_path / "w.csv", "time,target_weight", f"{stamp},1")
    else:
        record = json.loads(decision(T0, "buy", instrument=instrument))
        record["decision_instant"] = stamp  # as written, offset and all
        decisions = write_log(tmp_path / "d.jsonl", json.dumps(record))
    argv = [decisions, "--instrument", instrument, "--bars", prices, "--bar", "1d", "--json"]

    if midnight and market == "stock" and form == "csv":
        with pytest.raises(JudgeError) as refused:
            judge_cli.run(argv)
        assert "write the date alone" in refused.value.message
        return
    said = [c for c in json.loads(judge_cli.run(argv))["caveats"] if "stamped midnight" in c]

    assert bool(said) is midnight
    if said:
        remedy = "write the date alone" if form == "csv" else "write the time the decision was made"
        assert remedy in said[0]


@pytest.mark.parametrize(("others", "warned"), [(0, True), (1, False)])
def test_on_hourly_bars_only_an_all_midnight_log_is_flagged(
    serve, tmp_path: Path, others: int, warned: bool
) -> None:
    serve(tuple((100, 100) for _ in range(30)))
    stamps = [T0 + 24 * HOUR] + [T0 + 25 * HOUR] * others
    log = write_log(tmp_path / "d.jsonl", *(decision(at, "buy") for at in stamps))

    result = judged(log, bars=30)

    assert any("stamped midnight" in line for line in result["caveats"]) is warned


def test_until_today_stops_at_now_and_a_far_date_is_refused(serve, tmp_path: Path) -> None:
    log = write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "buy"))
    today = datetime.now(timezone.utc).date().isoformat()

    parsed = judge_cli._instant(today)
    with pytest.raises(JudgeError) as refused:
        judge_cli.run([log, "--until", "9999-12-31"])

    assert parsed.at <= datetime.now(timezone.utc)
    assert refused.value.code is JudgeErrorCode.BAD_UNTIL
    assert "9999-12-31" in refused.value.message


def test_a_large_split_after_smaller_jumps_is_still_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    days = ("09-04", "09-08", "09-09", "09-10", "09-11", "09-14")
    levels = (100, 170, 289, 492, 24.6, 24.6)  # three 70% nights, then 20 for 1
    rows = [f"2026-{d},{v},{v},{v},{v},9" for d, v in zip(days, levels, strict=True)]
    text = "\n".join(["Date,Open,High,Low,Close,Volume", *rows])

    result = scored_stock(tmp_path, text)

    assert any("CHECK 2026-09-11" in line for line in result["caveats"])


def test_one_stray_row_does_not_turn_weekly_rows_into_gaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    days = ("08-07", "08-14", "08-21", "08-28", "09-04", "09-08")
    text = "\n".join(["Date,Open,High,Low,Close,Volume", *(f"2026-{d},1,1,1,1,9" for d in days)])

    with pytest.raises(JudgeError) as refused:
        scored_stock(tmp_path, text)

    assert "one row per day" in refused.value.message


def test_a_chart_name_that_is_not_svg_is_refused(serve, tmp_path: Path) -> None:
    log = write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "buy"))

    with pytest.raises(JudgeError) as refused:
        judged(log, "--chart", str(tmp_path / "x.png"))

    assert refused.value.code is JudgeErrorCode.BAD_CHART_PATH
    assert ".svg" in refused.value.fix
    assert not (tmp_path / "x.png").exists()


def test_the_chart_carries_what_qualifies_its_two_returns(serve, tmp_path: Path) -> None:
    serve(PRICES, skip=(2,))
    log = write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "buy"))

    result = judged(log, "--allow-gaps", "--fee-bps", "0")
    words = " ".join(
        " ".join(ElementTree.parse(result["chart"]).getroot().itertext()).lower().split()
    )

    for must in (
        f"agent {result['agent_return'] * 100:+.2f}%",
        f"buy and hold {result['buy_and_hold_return'] * 100:+.2f}%",
        "too few decisions",
        "written afterwards",
        "2026-06-01",
        "0% fee",
        "(changed)",
        "end date chosen",
        "still holding",
        "price gap",
    ):
        assert must in words
    assert "\\" not in words  # no escape sequence printed as text


def test_the_midnight_count_is_for_the_chosen_instrument_only(serve, tmp_path: Path) -> None:
    serve(tuple((100, 100) for _ in range(30)))
    midnight = T0 + 24 * HOUR
    log = write_log(
        tmp_path / "d.jsonl",
        decision(midnight, "buy"),
        decision(midnight, "buy", instrument="binance_spot:ETHUSDT"),
    )

    result = judged(log, "--instrument", "binance_spot:BTCUSDT", bars=30)

    assert any(line.startswith("1 decision is stamped midnight") for line in result["caveats"])


def test_a_refused_past_until_repeats_the_date_as_typed(serve, tmp_path: Path) -> None:
    log = write_log(tmp_path / "d.jsonl", decision(T0 + 48 * HOUR, "buy"))

    with pytest.raises(JudgeError) as refused:
        judge_cli.run([log, "--until", "2026-06-01"])

    assert "2026-06-01" in refused.value.message
    assert "T00:00" not in refused.value.message


@pytest.mark.parametrize(
    ("rows", "named", "plain"),
    [
        (lambda today, later: [today], 0, True),
        (
            lambda today, later: [f"{later}T09:00:00+00:00", f"{later + timedelta(days=9)}"],
            1,
            False,
        ),
    ],
    ids=["a plain date of today", "a full time before a plain date"],
)
def test_a_csv_that_cannot_act_yet_names_the_date_in_the_file(
    serve, tmp_path: Path, rows, named: int, plain: bool
) -> None:
    today = datetime.now(timezone.utc).date()
    days = (today, today + timedelta(days=2))
    lines = [f"{when},1" for when in rows(*days)]
    log = write_log(tmp_path / "w.csv", "time,target_weight", *lines)

    with pytest.raises(JudgeError) as refused:
        judge_cli.run([log, "--instrument", "binance_spot:BTCUSDT"])

    assert f"dated {days[named]}" in refused.value.message
    assert ("plain date" in refused.value.message) is plain


@pytest.mark.parametrize("stamp", ["9999-12-31T23:00:00-05:00", "0001-01-01T00:00:00+05:00"])
def test_a_log_time_at_the_edge_of_the_calendar_is_an_invalid_log(
    serve, tmp_path: Path, stamp: str
) -> None:
    record = json.loads(decision(T0, "buy"))
    record["decision_instant"] = stamp
    log = write_log(tmp_path / "d.jsonl", json.dumps(record))

    with pytest.raises(JudgeError) as refused:
        judged(log)

    assert refused.value.code is JudgeErrorCode.INVALID_LOG


def test_the_chart_says_a_price_file_is_unverified_and_names_a_possible_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    rows = [
        f"2026-{d},{v},{v},{v},{v},9" for d, v in (("09-04", 100), ("09-08", 100), ("09-09", 5))
    ]

    result = scored_stock(tmp_path, "\n".join(["Date,Open,High,Low,Close,Volume", *rows]))
    words = " ".join(ElementTree.parse(result["chart"]).getroot().itertext())

    assert "your file, not verified" in words
    assert "CHECK 2026-09-09" in words
    assert "Real prices" not in words


def test_a_trade_is_marked_at_the_open_that_filled_it(serve, tmp_path: Path) -> None:
    log = write_log(tmp_path / "d.jsonl", decision(T0 + HOUR, "buy"))

    chart = ElementTree.parse(judged(log)["chart"]).getroot()
    (buy,) = [p.attrib["d"] for p in chart.iter("{http://www.w3.org/2000/svg}path")]

    assert buy.startswith("M80.0,")  # the period starts at that open, at the plot's left edge

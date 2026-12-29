"""Behavioral tests for decision-log hash chaining, tampering, RFC 3161 anchoring, and v1 logs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from xml.etree import ElementTree

import pytest

from rivus.adapters.binance import client as binance_client
from rivus.adapters.local import judge_cli, rfc3161
from rivus.adapters.local.judge_prices import PriceOptions, load_prices
from rivus.adapters.local.storage.decision_log_store import AppendOnlyDecisionLog
from rivus.core.backtesting.decision_judge import (
    Costs,
    JudgeError,
    JudgeErrorCode,
    Selection,
    judge,
)
from rivus.core.backtesting.decision_judge_report import caveats, render_svg, render_text
from rivus.core.contracts.decision_log import (
    GENESIS_HASH,
    AgentDecision,
    ChainStatus,
    DecisionAction,
    DecisionLogError,
    TamperedDecisionLogError,
    serialize_decision_record,
    stamp_forward_decision,
    stamp_retrospective_decision,
    verify_decision_log_chain,
)
from rivus.core.contracts.decision_log_anchor import (
    AnchorEnvelope,
    AnchorError,
    AnchorStatus,
    build_timestamp_query,
    parse_anchor_file_bytes,
    serialize_anchor_envelope,
)
from tests.rivus.test_decision_judge import PRICES, klines

T0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
DAY = timedelta(days=1)
REAL_VERIFY = rfc3161.verify_timestamp
SAMPLE_DIGEST = "f8878aa3ee486bf26a0f12e4099cd0b2d93a8511702688e5a7fee4d9918f7a18"


def _agent_decision(action: str, *, run_id: str = "r") -> AgentDecision:
    return AgentDecision(
        instrument_id="binance_spot:BTCUSDT",
        model_id="m",
        prompt_hash="h",
        run_id=run_id,
        action=DecisionAction(action),
    )


def _write_chained_live_log(
    path: Path,
    decisions: list[tuple[datetime, str]],
) -> AppendOnlyDecisionLog:
    clock_now = decisions[0][0]
    store = AppendOnlyDecisionLog(path, clock=lambda: clock_now)
    for when, action in decisions:
        clock_now = when
        store.record_forward(_agent_decision(action), decision_instant=when)
    return store


def _fake_token(digest_hex: str, signed_at: datetime) -> bytes:
    """Stands in for a signed token: it names the digest and time the authority attested."""
    return f"stamp|{digest_hex}|{signed_at.isoformat()}".encode()


def _fake_verify(digest_hex: str, token: bytes) -> datetime:
    kind, digest, signed_at = token.decode().split("|")
    if kind != "stamp" or digest != digest_hex:
        raise AnchorError("token was not signed over this digest")
    return datetime.fromisoformat(signed_at)


def _anchor_file(path: Path, stamps: list[tuple[int, str, datetime]]) -> Path:
    """Write a sidecar with one stamp per ``(seq, entry_hash, signed_at)``."""
    body = "".join(
        serialize_anchor_envelope(
            AnchorEnvelope(
                digest=digest,
                token=_fake_token(digest, at),
                seq=seq,
            )
        )
        + "\n"
        for seq, digest, at in stamps
    )
    path.write_text(body, encoding="utf-8")
    return path


@pytest.fixture
def fake_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(binance_client.requests, "get", klines(PRICES))
    monkeypatch.setattr(rfc3161, "verify_timestamp", _fake_verify)


def _judge_json(log: Path, *extra: str, bars: int = len(PRICES)) -> dict:
    until = (T0 + bars * HOUR).isoformat()
    return json.loads(judge_cli.run([str(log), "--until", until, "--json", *extra]))


def test_append_only_log_builds_valid_v2_hash_chain(tmp_path: Path) -> None:
    log_path = tmp_path / "live.jsonl"
    store = _write_chained_live_log(
        log_path,
        [(T0 + HOUR, "buy"), (T0 + 2 * HOUR, "hold"), (T0 + 3 * HOUR, "exit")],
    )
    entries = store.read().entries
    assert len(entries) == 3
    assert [e.seq for e in entries] == [0, 1, 2]
    assert entries[0].prev_hash == GENESIS_HASH
    assert entries[1].prev_hash == entries[0].entry_hash
    assert entries[2].prev_hash == entries[1].entry_hash
    report = verify_decision_log_chain(entries)
    assert report.status is ChainStatus.INTACT
    assert report.head_hash == entries[-1].entry_hash


def test_a_stranger_can_recompute_the_chain_with_only_json_and_sha256(tmp_path: Path) -> None:
    log_path = tmp_path / "live.jsonl"
    _write_chained_live_log(log_path, [(T0 + HOUR, "buy"), (T0 + 2 * HOUR, "exit")])
    previous = "0" * 64
    for seq, line in enumerate(log_path.read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        claimed = row.pop("entry_hash")
        assert row["seq"] == seq
        assert row["prev_hash"] == previous
        canonical = json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8")
        assert hashlib.sha256(canonical).hexdigest() == claimed
        previous = claimed


def test_appending_to_legacy_v1_log_is_refused(tmp_path: Path) -> None:
    v1_path = tmp_path / "legacy.jsonl"
    rec = stamp_retrospective_decision(_agent_decision("buy"), decision_instant=T0 + HOUR)
    v1_path.write_text(serialize_decision_record(rec) + "\n", encoding="utf-8")

    with pytest.raises(DecisionLogError, match="legacy unchained"):
        AppendOnlyDecisionLog(v1_path).append_retrospective(
            _agent_decision("exit"), decision_instant=T0 + 2 * HOUR
        )


@pytest.mark.parametrize(
    ("field", "new_value"),
    [
        ("action", "exit"),
        ("decision_instant", (T0 + 2 * HOUR - timedelta(seconds=1)).isoformat()),
        ("recorded_at", (T0 + 2 * HOUR + timedelta(seconds=2)).isoformat()),
        ("provenance", "unverified"),
        ("run_id", "other-run"),
    ],
)
def test_edited_line_in_chained_log_is_refused(
    fake_env, tmp_path: Path, field: str, new_value: str
) -> None:
    log_path = tmp_path / "edited.jsonl"
    _write_chained_live_log(
        log_path,
        [(T0 + HOUR, "buy"), (T0 + 2 * HOUR, "buy"), (T0 + 3 * HOUR, "exit")],
    )
    lines = log_path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[1])
    row[field] = new_value
    if field == "provenance":
        row["recorded_at"] = None
    lines[1] = json.dumps(row, sort_keys=True, separators=(",", ":"))
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(TamperedDecisionLogError, match="line 2"):
        AppendOnlyDecisionLog(log_path).read()

    with pytest.raises(JudgeError) as refused:
        _judge_json(log_path)
    assert refused.value.code is JudgeErrorCode.TAMPERED_LOG
    assert "line 2" in refused.value.message

    with pytest.raises(JudgeError) as verify_refused:
        judge_cli.run(["verify", str(log_path), "--no-bars"])
    assert verify_refused.value.code is JudgeErrorCode.TAMPERED_LOG


@pytest.mark.parametrize("drop_index", [0, 1], ids=["delete-first", "delete-middle"])
def test_deleted_line_in_chained_log_is_refused(fake_env, tmp_path: Path, drop_index: int) -> None:
    log_path = tmp_path / "deleted.jsonl"
    _write_chained_live_log(
        log_path,
        [(T0 + HOUR, "buy"), (T0 + 2 * HOUR, "hold"), (T0 + 3 * HOUR, "exit")],
    )
    lines = log_path.read_text(encoding="utf-8").splitlines()
    del lines[drop_index]
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(JudgeError) as refused:
        _judge_json(log_path)
    assert refused.value.code is JudgeErrorCode.TAMPERED_LOG
    assert f"line {drop_index + 1}" in refused.value.message


def test_reordered_lines_in_chained_log_are_refused(fake_env, tmp_path: Path) -> None:
    log_path = tmp_path / "reordered.jsonl"
    _write_chained_live_log(
        log_path,
        [(T0 + HOUR, "buy"), (T0 + 2 * HOUR, "hold"), (T0 + 3 * HOUR, "exit")],
    )
    lines = log_path.read_text(encoding="utf-8").splitlines()
    lines[1], lines[2] = lines[2], lines[1]
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(JudgeError) as refused:
        _judge_json(log_path)
    assert refused.value.code is JudgeErrorCode.TAMPERED_LOG
    assert "line 2" in refused.value.message


def test_mixed_v1_and_v2_lines_are_refused(fake_env, tmp_path: Path) -> None:
    log_path = tmp_path / "mixed.jsonl"
    _write_chained_live_log(log_path, [(T0 + HOUR, "buy")])
    v1_line = serialize_decision_record(
        stamp_forward_decision(_agent_decision("exit"), recorded_at=T0 + 3 * HOUR)
    )
    log_path.write_text(log_path.read_text(encoding="utf-8") + v1_line + "\n", encoding="utf-8")

    with pytest.raises(JudgeError) as refused:
        _judge_json(log_path)
    assert refused.value.code is JudgeErrorCode.TAMPERED_LOG
    assert "mixed" in refused.value.message


def test_truncated_tail_is_caught_by_anchor(fake_env, tmp_path: Path) -> None:
    log_path = tmp_path / "truncated.jsonl"
    store = _write_chained_live_log(
        log_path,
        [(T0 + HOUR, "buy"), (T0 + 2 * HOUR, "hold"), (T0 + 3 * HOUR, "exit")],
    )
    head_hash = store.read().entries[-1].entry_hash
    assert head_hash is not None
    anchor_file = _anchor_file(
        tmp_path / "truncated.jsonl.stamps.jsonl", [(2, head_hash, T0 + 3 * HOUR)]
    )

    lines = log_path.read_text(encoding="utf-8").splitlines()
    log_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    for extra in ((), ("--stamps", str(anchor_file))):
        with pytest.raises(JudgeError) as refused:
            _judge_json(log_path, *extra)
        assert refused.value.code is JudgeErrorCode.STAMP_MISMATCH
        assert "truncated" in refused.value.message

    with pytest.raises(JudgeError) as verify_refused:
        judge_cli.run(["verify", str(log_path), "--stamps", str(anchor_file), "--no-bars"])
    assert verify_refused.value.code is JudgeErrorCode.STAMP_MISMATCH


def test_rebuilt_chain_is_called_out_without_anchor_and_refused_with_original_anchor(
    fake_env, tmp_path: Path
) -> None:
    original_path = tmp_path / "original.jsonl"
    store = _write_chained_live_log(original_path, [(T0 + HOUR, "buy"), (T0 + 3 * HOUR, "exit")])
    orig_head = store.read().chain_head
    assert orig_head is not None
    anchor_file = _anchor_file(tmp_path / "original.stamps.jsonl", [(1, orig_head, T0 + 3 * HOUR)])

    rebuilt_path = tmp_path / "rebuilt.jsonl"
    _write_chained_live_log(rebuilt_path, [(T0 + HOUR, "hold"), (T0 + 3 * HOUR, "buy")])

    res = _judge_json(rebuilt_path)
    assert res["chain_status"] == ChainStatus.INTACT.value
    assert res["anchor_status"] == AnchorStatus.UNANCHORED.value
    assert res["time_verified"] is False
    assert any("NOT TIME-PROVEN" in c for c in res["caveats"])

    with pytest.raises(JudgeError) as refused:
        _judge_json(rebuilt_path, "--stamps", str(anchor_file))
    assert refused.value.code is JudgeErrorCode.STAMP_MISMATCH


def test_backdated_log_anchored_after_bars_is_called_out(fake_env, tmp_path: Path) -> None:
    log_path = tmp_path / "backdated.jsonl"
    store = _write_chained_live_log(log_path, [(T0 + HOUR, "buy"), (T0 + 3 * HOUR, "exit")])
    head_hash = store.read().chain_head
    assert head_hash is not None
    anchor_file = _anchor_file(
        tmp_path / "backdated.stamps.jsonl", [(1, head_hash, T0 + 10 * HOUR)]
    )

    result = _judge_json(log_path, "--stamps", str(anchor_file))
    assert result["chain_status"] == ChainStatus.INTACT.value
    assert result["anchor_status"] == AnchorStatus.AFTERWARDS.value
    assert result["decisions_scored"] == 2
    assert result["decisions_proven_before_bar"] == 0
    assert result["decisions_anchored_after_bar"] == 2
    assert result["time_verified"] is False
    assert any("STAMPED AFTERWARDS" in c for c in result["caveats"])
    chart_text = " ".join(ElementTree.parse(result["chart"]).getroot().itertext())
    assert "STAMPED AFTERWARDS" in chart_text

    verify_out = json.loads(
        judge_cli.run(
            [
                "verify",
                str(log_path),
                "--stamps",
                str(anchor_file),
                "--until",
                (T0 + 5 * HOUR).isoformat(),
                "--json",
            ]
        )
    )
    assert verify_out["anchor_status"] == AnchorStatus.AFTERWARDS.value
    assert verify_out["decisions_proven_before_bar"] == 0


def test_a_stamp_proves_a_decision_down_to_the_second_and_covers_earlier_lines(
    fake_env, tmp_path: Path
) -> None:
    log_path = tmp_path / "proven.jsonl"
    # Each decision fills at the next hourly open: T0+1h and T0+3h.
    store = _write_chained_live_log(
        log_path,
        [
            (T0 + timedelta(minutes=59, seconds=50), "buy"),
            (T0 + timedelta(hours=2, minutes=59, seconds=50), "exit"),
        ],
    )
    h0, h1 = (entry.entry_hash for entry in store.read().entries)
    assert h0 is not None and h1 is not None

    on_time = _anchor_file(
        tmp_path / "on_time.stamps.jsonl",
        [
            (0, h0, T0 + timedelta(minutes=59, seconds=55)),
            (1, h1, T0 + timedelta(hours=2, minutes=59, seconds=55)),
        ],
    )
    full = _judge_json(log_path, "--stamps", str(on_time))
    assert full["anchor_status"] == AnchorStatus.VERIFIED.value
    assert full["decisions_proven_before_bar"] == 2
    assert full["time_verified"] is True
    assert any("TIME-PROVEN BEFORE BAR" in c for c in full["caveats"])
    chart_text = " ".join(" ".join(ElementTree.parse(full["chart"]).getroot().itertext()).split())
    assert "TIME-PROVEN BEFORE BAR" in chart_text

    one_second_late = _anchor_file(
        tmp_path / "late.stamps.jsonl",
        [
            (0, h0, T0 + HOUR + timedelta(seconds=1)),
            (1, h1, T0 + timedelta(hours=2, minutes=59, seconds=55)),
        ],
    )
    late = _judge_json(log_path, "--stamps", str(one_second_late))
    assert late["anchor_status"] == AnchorStatus.PARTIAL.value
    assert late["decisions_proven_before_bar"] == 1
    assert late["decisions_anchored_after_bar"] == 1

    exactly_at_open = _anchor_file(tmp_path / "at_open.stamps.jsonl", [(1, h1, T0 + 3 * HOUR)])
    at_open = _judge_json(log_path, "--stamps", str(exactly_at_open))
    assert at_open["anchor_status"] == AnchorStatus.AFTERWARDS.value
    assert at_open["decisions_proven_before_bar"] == 0
    assert at_open["decisions_anchored_after_bar"] == 2

    head_only = _anchor_file(
        tmp_path / "head.stamps.jsonl", [(1, h1, T0 + timedelta(hours=2, minutes=59, seconds=55))]
    )
    covered = _judge_json(log_path, "--stamps", str(head_only))
    assert covered["decisions_proven_before_bar"] == 1
    assert covered["decisions_anchored_after_bar"] == 1

    first_only = _anchor_file(
        tmp_path / "first.stamps.jsonl", [(0, h0, T0 + timedelta(minutes=59, seconds=55))]
    )
    partial = _judge_json(log_path, "--stamps", str(first_only))
    assert partial["anchor_status"] == AnchorStatus.PARTIAL.value
    assert partial["decisions_proven_before_bar"] == 1
    assert partial["decisions_unanchored"] == 1
    assert partial["time_verified"] is False


def test_a_stamp_not_signed_over_the_digest_is_refused(fake_env, tmp_path: Path) -> None:
    log_path = tmp_path / "forged_stamp.jsonl"
    store = _write_chained_live_log(log_path, [(T0 + HOUR, "buy")])
    head_hash = store.read().chain_head
    assert head_hash is not None
    sidecar = tmp_path / "forged.stamps.jsonl"
    sidecar.write_text(
        serialize_anchor_envelope(
            AnchorEnvelope(
                digest=head_hash,
                token=_fake_token("0" * 64, T0),
                seq=0,
            )
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(JudgeError) as refused:
        _judge_json(log_path, "--stamps", str(sidecar))
    assert refused.value.code is JudgeErrorCode.STAMP_MISMATCH
    assert "not valid" in refused.value.message


def test_legacy_v1_logs_still_load_and_are_labelled_unproven(fake_env, tmp_path: Path) -> None:
    v1_live = tmp_path / "legacy_live.jsonl"
    line = serialize_decision_record(
        stamp_forward_decision(_agent_decision("buy"), recorded_at=T0 + HOUR)
    )
    assert '"schema_version":1' in line
    v1_live.write_text(line + "\n", encoding="utf-8")

    result = _judge_json(v1_live)
    assert result["chain_status"] == ChainStatus.UNCHAINED.value
    assert result["chain_head"] is None
    assert result["anchor_status"] == AnchorStatus.UNANCHORED.value
    assert result["time_verified"] is False
    assert any("legacy log without a hash chain" in c for c in result["caveats"])

    v1_unverified = tmp_path / "legacy_unverified.jsonl"
    unverified_line = serialize_decision_record(
        stamp_retrospective_decision(_agent_decision("buy"), decision_instant=T0 + HOUR)
    )
    v1_unverified.write_text(unverified_line + "\n", encoding="utf-8")
    verify_legacy = json.loads(judge_cli.run(["verify", str(v1_unverified), "--no-bars", "--json"]))
    assert verify_legacy["chain_status"] == ChainStatus.UNCHAINED.value
    assert verify_legacy["anchor_status"] == AnchorStatus.UNANCHORED.value

    with pytest.raises(DecisionLogError, match="legacy unchained"):
        rfc3161.stamp_decision_log(v1_live)
    stray = _anchor_file(tmp_path / "stray.stamps.jsonl", [(0, "a" * 64, T0)])
    with pytest.raises(JudgeError) as refused:
        _judge_json(v1_live, "--stamps", str(stray))
    assert refused.value.code is JudgeErrorCode.STAMP_MISMATCH


def test_stamp_command_sends_only_the_bare_head_hash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log_path = tmp_path / "secret_project_name.jsonl"
    store = _write_chained_live_log(log_path, [(T0 + HOUR, "buy")])
    head_hash = store.read().chain_head
    assert head_hash is not None
    signed_at = T0 + HOUR + timedelta(seconds=3)
    sent: list[tuple[str, bytes]] = []

    class _Reply:
        status_code = 200

        def __init__(self, content: bytes) -> None:
            self.content = content

    def fake_post(url: str, data: bytes, headers: dict[str, str], timeout: float) -> _Reply:
        sent.append((url, data))
        return _Reply(_fake_token(head_hash, signed_at))

    monkeypatch.setattr(rfc3161.requests, "post", fake_post)
    monkeypatch.setattr(rfc3161, "extract_token", lambda response: response)
    monkeypatch.setattr(rfc3161, "verify_timestamp", _fake_verify)

    out = json.loads(
        judge_cli.run(["stamp", str(log_path), "--tsa", "https://tsa.example/tsr", "--json"])
    )
    assert out["entry_hash"] == head_hash
    assert out["seq"] == 0
    assert out["signed_at"] == signed_at.isoformat()
    assert sent == [("https://tsa.example/tsr", build_timestamp_query(head_hash))]
    assert b"secret_project_name" not in sent[0][1]

    sidecar = Path(out["stamp_file"])
    assert sidecar == rfc3161.default_stamp_path(log_path)
    verified = json.loads(
        judge_cli.run(["verify", str(log_path), "--stamps", str(sidecar), "--no-bars", "--json"])
    )
    assert verified["anchor_status"] == AnchorStatus.UNSCORED.value
    assert verified["decisions_scored"] == 0
    assert verified["anchors_verified"] == 1
    assert verified["verified_anchors"][0]["covers_through_seq"] == 0
    assert verified["verified_anchors"][0]["signed_at"] == signed_at.isoformat()


class _LocalAuthority:
    """A throwaway RFC 3161 authority built with the openssl program, so no network is needed."""

    def __init__(self, root: Path, name: str, *, signs_timestamps: bool = True) -> None:
        self.openssl = shutil.which("openssl")
        assert self.openssl is not None
        self.root = root
        purpose = "critical,timeStamping" if signs_timestamps else "serverAuth"
        for stem in ("ca", "tsa"):
            (root / f"{stem}_req.cnf").write_text(
                f"[ req ]\ndistinguished_name = dn\nprompt = no\n[ dn ]\nCN = {name}-{stem}\n"
                "[ v3_ca ]\nbasicConstraints = critical,CA:TRUE\nkeyUsage = keyCertSign\n"
                f"[ v3_tsa ]\nextendedKeyUsage = {purpose}\n"
                "[ tsa ]\ndefault_tsa = cfg\n[ cfg ]\n"
                f"serial = {root}/serial\nsigner_cert = {root}/tsa.pem\ncerts = {root}/ca.pem\n"
                f"signer_key = {root}/tsa.key\nsigner_digest = sha256\ndefault_policy = 1.2.3.4\n"
                "other_policies = 1.2.3.4\ndigests = sha256\naccuracy = secs:1\n"
                "ordering = no\ntsa_name = no\ness_cert_id_alg = sha256\n",
                encoding="utf-8",
            )
        (root / "serial").write_text("01\n", encoding="utf-8")
        self._run(
            "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "ca.key", "-out", "ca.pem",
            "-days", "2", "-config", "ca_req.cnf", "-extensions", "v3_ca",
        )  # fmt: skip
        self._run(
            "req", "-new", "-newkey", "rsa:2048", "-nodes", "-keyout", "tsa.key", "-out",
            "tsa.csr", "-config", "tsa_req.cnf",
        )  # fmt: skip
        self._run(
            "x509", "-req", "-in", "tsa.csr", "-CA", "ca.pem", "-CAkey", "ca.key",
            "-CAcreateserial", "-out", "tsa.pem", "-days", "2", "-extfile", "tsa_req.cnf",
            "-extensions", "v3_tsa",
        )  # fmt: skip

    @property
    def ca_file(self) -> Path:
        return self.root / "ca.pem"

    def _run(self, *args: str) -> None:
        assert self.openssl is not None
        subprocess.run(
            [self.openssl, *args], cwd=self.root, check=True, capture_output=True, timeout=60
        )

    def stamp(self, digest_hex: str) -> bytes:
        """The authority's full response, status message and all."""
        (self.root / "q.tsq").write_bytes(build_timestamp_query(digest_hex))
        self._run("ts", "-reply", "-queryfile", "q.tsq", "-config", "tsa_req.cnf", "-out", "r.tsr")
        return (self.root / "r.tsr").read_bytes()

    def signed_content(self, token: bytes) -> bytes:
        """The signed timestamp info inside ``token``, taken out with ``openssl cms``."""
        (self.root / "in.tst").write_bytes(token)
        try:
            self._run(
                "cms", "-verify", "-inform", "DER", "-in", "in.tst", "-noverify", "-binary",
                "-out", "content.der",
            )  # fmt: skip
        except subprocess.CalledProcessError:
            pytest.skip("this openssl has no working cms command")
        return (self.root / "content.der").read_bytes()

    def sign_as_token(self, content: bytes) -> bytes:
        """Wrap ``content`` in a token signed by this authority's certificate, whatever its use."""
        (self.root / "content.der").write_bytes(content)
        self._run(
            "cms", "-sign", "-binary", "-nodetach", "-in", "content.der", "-signer", "tsa.pem",
            "-inkey", "tsa.key", "-econtent_type", "1.2.840.113549.1.9.16.1.4", "-outform", "DER",
            "-out", "signed.tst", "-md", "sha256", "-certfile", "ca.pem",
        )  # fmt: skip
        return (self.root / "signed.tst").read_bytes()

    def reply_text(self, response: bytes) -> str:
        """What ``openssl ts -reply -text`` prints for a whole response."""
        assert self.openssl is not None
        (self.root / "any.tsr").write_bytes(response)
        done = subprocess.run(
            [self.openssl, "ts", "-reply", "-in", "any.tsr", "-text"],
            cwd=self.root,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        return done.stdout


@pytest.fixture
def authority(tmp_path: Path) -> _LocalAuthority:
    if shutil.which("openssl") is None:
        pytest.skip("the openssl program is not installed")
    root = tmp_path / "tsa"
    root.mkdir()
    return _LocalAuthority(root, "trusted")


def test_timestamp_request_is_what_openssl_would_send(tmp_path: Path) -> None:
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("the openssl program is not installed")
    made = tmp_path / "q.tsq"
    subprocess.run(
        [openssl, "ts", "-query", "-digest", SAMPLE_DIGEST, "-sha256", "-cert", "-no_nonce"]
        + ["-out", str(made)],
        check=True,
        capture_output=True,
        timeout=60,
    )
    assert made.read_bytes() == build_timestamp_query(SAMPLE_DIGEST)


def _der_length(size: int) -> bytes:
    if size < 128:
        return bytes([size])
    raw = size.to_bytes((size.bit_length() + 7) // 8, "big")
    return bytes([128 + len(raw)]) + raw


def _with_status_message(response: bytes, message: str) -> bytes:
    """The same signed token inside a response whose unsigned status message says ``message``."""
    body = response[2 + (response[1] - 128 if response[1] > 127 else 0) :]
    old_status = body[: 2 + body[1]]
    text = message.encode()
    text_field = b"\x0c" + _der_length(len(text)) + text
    free_text = b"\x30" + _der_length(len(text_field)) + text_field
    inner = b"\x02\x01\x00" + free_text
    status = b"\x30" + _der_length(len(inner)) + inner
    whole = status + body[len(old_status) :]
    return b"\x30" + _der_length(len(whole)) + whole


def test_openssl_accepts_a_trusted_token_and_rejects_everything_else(
    authority: _LocalAuthority, tmp_path: Path
) -> None:
    response = authority.stamp(SAMPLE_DIGEST)
    token = rfc3161.extract_token(response)
    signed_at = rfc3161.verify_timestamp(SAMPLE_DIGEST, token, ca_file=authority.ca_file)
    assert abs(datetime.now(timezone.utc) - signed_at) < timedelta(minutes=5)

    with pytest.raises(AnchorError):
        rfc3161.verify_timestamp("0" * 64, token, ca_file=authority.ca_file)

    other_root = tmp_path / "other"
    other_root.mkdir()
    strangers_token = rfc3161.extract_token(
        _LocalAuthority(other_root, "untrusted").stamp(SAMPLE_DIGEST)
    )
    with pytest.raises(AnchorError):
        rfc3161.verify_timestamp(SAMPLE_DIGEST, strangers_token, ca_file=authority.ca_file)

    tls_root = tmp_path / "tls"
    tls_root.mkdir()
    tls_leaf = _LocalAuthority(tls_root, "tls-leaf", signs_timestamps=False)
    content = authority.signed_content(token)
    tls_token = tls_leaf.sign_as_token(content)
    with pytest.raises(AnchorError, match="purpose"):
        rfc3161.verify_timestamp(SAMPLE_DIGEST, tls_token, ca_file=tls_leaf.ca_file)

    sealed_time = re.search(rb"\d{14}Z", token)
    assert sealed_time is not None
    damaged = bytearray(token)
    damaged[sealed_time.end() - 2] ^= 0x01
    with pytest.raises(AnchorError):
        rfc3161.verify_timestamp(SAMPLE_DIGEST, bytes(damaged), ca_file=authority.ca_file)

    for not_a_token in (response, b"\xff\xfe\x00 not der", b"0"):
        with pytest.raises(AnchorError):
            rfc3161.verify_timestamp(SAMPLE_DIGEST, not_a_token, ca_file=authority.ca_file)


def test_an_unsigned_status_message_cannot_move_the_signed_time(
    authority: _LocalAuthority,
) -> None:
    claimed = "Time stamp: Sep  1 14:20:02 2026 GMT"
    response = authority.stamp(SAMPLE_DIGEST)
    forged = _with_status_message(response, f"ok\n{claimed}")
    assert claimed in authority.reply_text(forged)

    token = rfc3161.extract_token(forged)
    signed_at = rfc3161.verify_timestamp(SAMPLE_DIGEST, token, ca_file=authority.ca_file)
    assert abs(datetime.now(timezone.utc) - signed_at) < timedelta(minutes=5)
    with pytest.raises(AnchorError):
        rfc3161.verify_timestamp(SAMPLE_DIGEST, forged, ca_file=authority.ca_file)


def test_a_backdated_log_stamped_today_is_not_time_proven_even_with_a_forged_status_message(
    authority: _LocalAuthority, fake_env, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log_path = tmp_path / "backdated.jsonl"
    store = _write_chained_live_log(log_path, [(T0 + HOUR, "buy"), (T0 + 3 * HOUR, "exit")])
    head_hash = store.read().chain_head
    assert head_hash is not None
    monkeypatch.setattr(
        rfc3161,
        "verify_timestamp",
        lambda digest, token: REAL_VERIFY(digest, token, ca_file=authority.ca_file),
    )

    response = authority.stamp(head_hash)
    forged = _with_status_message(response, "ok\nTime stamp: May 31 23:00:00 2026 GMT")
    token = rfc3161.extract_token(forged)
    sidecar = tmp_path / "backdated.stamps.jsonl"
    sidecar.write_text(
        serialize_anchor_envelope(AnchorEnvelope(digest=head_hash, token=token, seq=1)) + "\n",
        encoding="utf-8",
    )
    result = _judge_json(log_path, "--stamps", str(sidecar))
    assert result["anchor_status"] == AnchorStatus.AFTERWARDS.value
    assert result["decisions_proven_before_bar"] == 0
    assert result["time_verified"] is False
    assert datetime.fromisoformat(result["earliest_anchor_at"]).year == datetime.now().year
    assert any("STAMPED AFTERWARDS" in c for c in result["caveats"])

    wrapper_as_token = tmp_path / "wrapper.stamps.jsonl"
    wrapper_as_token.write_text(
        serialize_anchor_envelope(AnchorEnvelope(digest=head_hash, token=forged, seq=1)) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(JudgeError) as refused:
        _judge_json(log_path, "--stamps", str(wrapper_as_token))
    assert refused.value.code is JudgeErrorCode.STAMP_MISMATCH


@pytest.mark.parametrize(
    "garbage",
    [
        b"\xff\xfe\x00\x01 not utf-8",
        b"",
        b"\x00" * 64,
        b'{"schema_version":1,"kind":"rfc3161-token","digest":"'
        + b"a" * 64
        + b'","seq":0,"token_b64":"\xc3\xa9"}',
        b'{"schema_version":1,"kind":"rfc3161-token","digest":"'
        + b"a" * 64
        + b'","seq":0,"token_b64":"!!!!"}',
        b'{"schema_version":1,"kind":"rfc3161-token","digest":"zz","seq":0,"token_b64":"AAAA"}',
    ],
    ids=["not-utf8", "empty", "nul-bytes", "non-ascii-base64", "bad-base64", "bad-digest"],
)
def test_an_unreadable_stamp_file_gives_a_clean_refusal(
    fake_env, tmp_path: Path, garbage: bytes
) -> None:
    log_path = tmp_path / "live.jsonl"
    _write_chained_live_log(log_path, [(T0 + HOUR, "buy")])
    sidecar = tmp_path / "garbage.stamps.jsonl"
    sidecar.write_bytes(garbage)
    for argv in (
        [str(log_path), "--stamps", str(sidecar), "--until", (T0 + 5 * HOUR).isoformat()],
        ["verify", str(log_path), "--stamps", str(sidecar), "--no-bars"],
    ):
        with pytest.raises(JudgeError) as refused:
            judge_cli.run(argv)
        assert refused.value.code is JudgeErrorCode.STAMP_MISMATCH


def test_the_signed_time_must_be_the_one_time_in_the_token_text() -> None:
    status = "Status info:\nStatus: Granted.\n\n"
    one = f"{status}TST info:\nVersion: 1\nTime stamp: Dec 26 03:57:04.250 2026 GMT\nAccuracy: x\n"
    assert rfc3161._signed_time(one) == datetime(
        2026, 12, 26, 3, 57, 4, 250_000, tzinfo=timezone.utc
    )
    extra = "Time stamp: Sep  1 14:20:02 2026 GMT\n"
    for text in (
        one + extra,
        f"Status info:\n{extra}\nTST info:\nVersion: 1\nTime stamp: Dec 26 03:57:04 2026 GMT\n",
        f"Status info:\n{extra}\nTST info:\nVersion: 1\n",
        f"{status}TST info:\nVersion: 1\n",
        f"{status}Time stamp: Dec 26 03:57:04 2026 GMT\n",
    ):
        with pytest.raises(AnchorError):
            rfc3161._signed_time(text)


def test_a_log_stamped_by_an_authority_is_checked_end_to_end(
    authority: _LocalAuthority, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log_path = tmp_path / "live.jsonl"
    now = datetime.now(timezone.utc).replace(microsecond=0)
    _write_chained_live_log(log_path, [(now - timedelta(seconds=5), "buy")])
    envelope_digest = AppendOnlyDecisionLog(log_path).read().chain_head
    assert envelope_digest is not None
    token = rfc3161.extract_token(authority.stamp(envelope_digest))
    sidecar = tmp_path / "live.jsonl.stamps.jsonl"
    sidecar.write_text(
        serialize_anchor_envelope(AnchorEnvelope(digest=envelope_digest, token=token, seq=0))
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        rfc3161,
        "verify_timestamp",
        lambda digest, signed: REAL_VERIFY(digest, signed, ca_file=authority.ca_file),
    )
    verified = json.loads(
        judge_cli.run(["verify", str(log_path), "--stamps", str(sidecar), "--no-bars", "--json"])
    )
    assert verified["anchors_verified"] == 1
    signed_at = datetime.fromisoformat(verified["earliest_anchor_at"])
    assert abs(datetime.now(timezone.utc) - signed_at) < timedelta(minutes=5)


def test_verify_unscored_anchor_status_and_stock_bars_requirement(fake_env, tmp_path: Path) -> None:
    stock_log = tmp_path / "stock.jsonl"
    clock_now = datetime(2026, 6, 1, 13, 0, tzinfo=timezone.utc)
    store = AppendOnlyDecisionLog(stock_log, clock=lambda: clock_now)
    for instant, action in (
        (datetime(2026, 6, 1, 13, 0, tzinfo=timezone.utc), "buy"),
        (datetime(2026, 6, 2, 13, 0, tzinfo=timezone.utc), "exit"),
    ):
        clock_now = instant
        store.record_forward(
            AgentDecision(
                instrument_id="us_equity:AAPL",
                model_id="m",
                prompt_hash="h",
                run_id="r1",
                action=DecisionAction(action),
            ),
            decision_instant=instant,
        )
    head_hash = store.read().chain_head
    assert head_hash is not None
    # Stamped months later -> must never look "verified".
    sidecar = _anchor_file(
        tmp_path / "stock.stamps.jsonl",
        [(1, head_hash, datetime(2026, 12, 26, 5, 0, tzinfo=timezone.utc))],
    )
    stock_bars = tmp_path / "stock_bars.csv"
    stock_bars.write_text(
        "Date,Open,High,Low,Close,Volume\n"
        "2026-05-29,100,102,99,101,100000\n"
        "2026-06-01,101,105,100,104,100000\n"
        "2026-06-02,104,106,103,105,100000\n"
        "2026-06-03,105,108,104,107,100000\n",
        encoding="utf-8",
    )

    # Stock log without --bars or --no-bars is refused loudly.
    with pytest.raises(JudgeError) as refused:
        judge_cli.run(["verify", str(stock_log), "--stamps", str(sidecar), "--json"])
    assert refused.value.code is JudgeErrorCode.UNSUPPORTED_INSTRUMENT
    assert "--bars" in refused.value.fix
    assert "--no-bars" in refused.value.fix

    # Combining --bars and --no-bars is refused.
    with pytest.raises(JudgeError) as conflict:
        judge_cli.run(["verify", str(stock_log), "--bars", str(stock_bars), "--no-bars", "--json"])
    assert conflict.value.code is JudgeErrorCode.USAGE

    # With --no-bars, status is explicitly "unscored" (never "verified").
    no_bars_json = json.loads(
        judge_cli.run(["verify", str(stock_log), "--stamps", str(sidecar), "--no-bars", "--json"])
    )
    assert no_bars_json["anchor_status"] == AnchorStatus.UNSCORED.value
    assert no_bars_json["decisions_scored"] == 0
    assert no_bars_json["anchors_verified"] == 1
    no_bars_text = judge_cli.run(["verify", str(stock_log), "--stamps", str(sidecar), "--no-bars"])
    assert "pre-bar proof: unscored" in no_bars_text

    # With --bars, the backdated stock log is caught as "afterwards".
    with_bars_json = json.loads(
        judge_cli.run(
            [
                "verify",
                str(stock_log),
                "--stamps",
                str(sidecar),
                "--bars",
                str(stock_bars),
                "--json",
            ]
        )
    )
    assert with_bars_json["anchor_status"] == AnchorStatus.AFTERWARDS.value
    assert with_bars_json["decisions_scored"] == 2
    assert with_bars_json["decisions_proven_before_bar"] == 0

    # Fewer than 2 closed bars (or all decisions too late to fill) -> "unscored", never "verified".
    late_log = tmp_path / "late.jsonl"
    late_store = _write_chained_live_log(late_log, [(T0 + timedelta(hours=1, minutes=30), "buy")])
    late_hash = late_store.read().chain_head
    assert late_hash is not None
    late_sidecar = _anchor_file(tmp_path / "late.stamps.jsonl", [(0, late_hash, T0 + 10 * HOUR)])
    one_bar_verify = json.loads(
        judge_cli.run(
            [
                "verify",
                str(late_log),
                "--stamps",
                str(late_sidecar),
                "--until",
                (T0 + 2 * HOUR).isoformat(),
                "--json",
            ]
        )
    )
    assert one_bar_verify["anchor_status"] == AnchorStatus.UNSCORED.value
    assert one_bar_verify["decisions_scored"] == 0
    one_bar_text = judge_cli.run(
        [
            "verify",
            str(late_log),
            "--stamps",
            str(late_sidecar),
            "--until",
            (T0 + 2 * HOUR).isoformat(),
        ]
    )
    assert "pre-bar proof: unscored" in one_bar_text
    assert "no scored decisions against closed bars" in one_bar_text

    # Direct judge() with >= 2 bars where no decision can fill -> "unscored" across text & SVG.
    late_loaded = late_store.read()
    prices = load_prices(
        "binance_spot:BTCUSDT", T0 + timedelta(minutes=30), T0 + 2 * HOUR, "1h", PriceOptions()
    )
    unscored_result = judge(
        Selection(
            late_loaded,
            "0" * 64,
            1,
            True,
            chain_status=ChainStatus.INTACT,
            chain_head=late_hash,
            anchor_envelopes=parse_anchor_file_bytes(late_sidecar.read_bytes()),
            whole_log=late_loaded,
            selected_indices=(0,),
        ),
        prices,
        "1h",
        Costs(),
        verify_timestamp=_fake_verify,
    )
    assert unscored_result.anchor_status is AnchorStatus.UNSCORED
    assert unscored_result.decisions_scored == 0
    assert unscored_result.time_verified is False
    assert any("NO SCORED DECISIONS" in c for c in caveats(unscored_result))
    assert "stamp: unscored" in render_text(unscored_result, None)
    svg_text = " ".join(
        " ".join(ElementTree.fromstring(render_svg(unscored_result, None)).itertext()).split()
    )
    assert "0 SCORED DECISIONS CHECKED" in svg_text


def test_cli_text_output_escapes_newlines_and_ansi_in_filenames_and_tsa(
    fake_env, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    evil_log = tmp_path / "log\n\x1b[31m_FAKE_VERDICT.jsonl"
    evil_bars = tmp_path / "bars\n\x1b[31m_EVIL.csv"
    evil_out = tmp_path / "stp\n\x1b[31m_EVIL.stamps.jsonl"
    evil_tsa = "https://tsa.example/\n\x1b[31mFAKE_TSA"

    store = _write_chained_live_log(evil_log, [(T0 + timedelta(minutes=50), "buy")])
    head_hash = store.read().chain_head
    assert head_hash is not None

    bar_lines = ["open_time,open,high,low,close,volume"]
    for idx in range(6):
        ts = (T0 + idx * HOUR).isoformat().replace("+00:00", "Z")
        bar_lines.append(f"{ts},100,105,99,102,1000")
    evil_bars.write_text("\n".join(bar_lines) + "\n", encoding="utf-8")

    class _Reply:
        status_code = 200

        def __init__(self, content: bytes) -> None:
            self.content = content

    monkeypatch.setattr(
        rfc3161.requests,
        "post",
        lambda url, data, headers, timeout: _Reply(_fake_token(head_hash, T0 + 10 * HOUR)),
    )
    monkeypatch.setattr(rfc3161, "extract_token", lambda response: response)

    stamp_text = judge_cli.run(["stamp", str(evil_log), "--out", str(evil_out), "--tsa", evil_tsa])
    score_text = judge_cli.run(
        [
            str(evil_log),
            "--bars",
            str(evil_bars),
            "--until",
            (T0 + 5 * HOUR).isoformat(),
            "--chart",
            str(tmp_path / "evil.svg"),
        ]
    )
    verify_text = judge_cli.run(["verify", str(evil_log), "--stamps", str(evil_out), "--no-bars"])

    for label, output in (("stamp", stamp_text), ("score", score_text), ("verify", verify_text)):
        assert "\x1b" not in output, f"raw ESC leaked in {label} output: {output!r}"
        for line in output.splitlines():
            assert all(ch.isprintable() for ch in line), f"control char in {label}: {line!r}"
            assert not line.startswith("_FAKE_VERDICT"), f"newline injection in {label}: {line!r}"
            assert not line.startswith("_EVIL"), f"newline injection in {label}: {line!r}"
            assert not line.startswith("FAKE_TSA"), f"newline injection in {label}: {line!r}"


def test_utf8_bom_and_literal_unicode_line_separators_accepted_by_verify_and_stamp(
    fake_env, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. UTF-8 BOM on a valid chained v2 log (and stamp sidecar).
    bom_log = tmp_path / "bom.jsonl"
    store = _write_chained_live_log(bom_log, [(T0 + timedelta(minutes=50), "buy")])
    head_hash = store.read().chain_head
    assert head_hash is not None
    bom_log.write_bytes(b"\xef\xbb\xbf" + bom_log.read_bytes())

    class _Reply:
        status_code = 200

        def __init__(self, content: bytes) -> None:
            self.content = content

    monkeypatch.setattr(
        rfc3161.requests,
        "post",
        lambda url, data, headers, timeout: _Reply(_fake_token(head_hash, T0 + 10 * HOUR)),
    )
    monkeypatch.setattr(rfc3161, "extract_token", lambda response: response)

    stamp_out = json.loads(judge_cli.run(["stamp", str(bom_log), "--json"]))
    assert stamp_out["ok"] is True
    assert stamp_out["entry_hash"] == head_hash
    sidecar = Path(stamp_out["stamp_file"])
    sidecar.write_bytes(b"\xef\xbb\xbf" + sidecar.read_bytes())

    verify_out = json.loads(
        judge_cli.run(["verify", str(bom_log), "--stamps", str(sidecar), "--no-bars", "--json"])
    )
    assert verify_out["chain_status"] == ChainStatus.INTACT.value
    assert verify_out["anchors_verified"] == 1

    # Appending another record to a 1-line BOM log still chains cleanly.
    store.append_retrospective(_agent_decision("exit"), decision_instant=T0 + 2 * HOUR)
    assert len(store.read().entries) == 2

    # 2. Literal UTF-8 U+2028 and U+2029 inside JSON string fields (valid RFC 8259 JSON).
    u2028_log = tmp_path / "u2028.jsonl"
    u2028_model = "model\u2028line\u2029sep"
    clock_now = T0 + timedelta(minutes=50)
    u_store = AppendOnlyDecisionLog(u2028_log, clock=lambda: clock_now)
    rec = u_store.record_forward(
        AgentDecision(
            instrument_id="binance_spot:BTCUSDT",
            model_id=u2028_model,
            prompt_hash="h",
            run_id="r1",
            action=DecisionAction.BUY,
        ),
        decision_instant=clock_now,
    )
    assert rec.entry_hash is not None
    # Rewrite the JSONL line using literal UTF-8 U+2028 / U+2029 instead of \u2028 escapes.
    raw_row = json.loads(u2028_log.read_text(encoding="utf-8").strip())
    u2028_log.write_text(
        json.dumps(raw_row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    assert "\u2028" in u2028_log.read_text(encoding="utf-8")
    assert "\u2029" in u2028_log.read_text(encoding="utf-8")

    monkeypatch.setattr(
        rfc3161.requests,
        "post",
        lambda url, data, headers, timeout: _Reply(_fake_token(rec.entry_hash, T0 + 10 * HOUR)),
    )
    u_stamp = json.loads(judge_cli.run(["stamp", str(u2028_log), "--json"]))
    assert u_stamp["entry_hash"] == rec.entry_hash
    u_verify = json.loads(
        judge_cli.run(
            [
                "verify",
                str(u2028_log),
                "--stamps",
                u_stamp["stamp_file"],
                "--no-bars",
                "--json",
            ]
        )
    )
    assert u_verify["chain_status"] == ChainStatus.INTACT.value
    assert u_verify["anchors_verified"] == 1
    u_score = _judge_json(u2028_log, "--stamps", u_stamp["stamp_file"])
    assert u_score["ok"] is True


def test_stamp_refuses_self_overwrite_without_modifying_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log_path = tmp_path / "log.jsonl"
    _write_chained_live_log(log_path, [(T0 + timedelta(minutes=50), "buy")])
    original_bytes = log_path.read_bytes()
    symlink_path = tmp_path / "same_log_link.jsonl"
    symlink_path.symlink_to(log_path)

    def _must_not_call(*_args: object, **_kwargs: object) -> bytes:
        raise AssertionError("TSA must not be called when --out points to the log itself")

    monkeypatch.setattr(rfc3161, "submit_timestamp", _must_not_call)

    for out_target in (log_path, symlink_path):
        with pytest.raises(JudgeError) as refused:
            judge_cli.run(["stamp", str(log_path), "--out", str(out_target), "--json"])
        assert refused.value.code is JudgeErrorCode.USAGE
        assert log_path.read_bytes() == original_bytes

        with pytest.raises(AnchorError, match="decision log itself"):
            rfc3161.stamp_decision_log(log_path, stamp_path=out_target)
        assert log_path.read_bytes() == original_bytes

    assert judge_cli.main(["stamp", str(log_path), "--out", str(log_path), "--json"]) == 2
    assert log_path.read_bytes() == original_bytes


def test_is_same_path_edge_cases(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    log_path = tmp_path / "log.jsonl"
    _write_chained_live_log(log_path, [(T0 + timedelta(minutes=50), "buy")])

    symlink_to_log = tmp_path / "link_to_log.jsonl"
    symlink_to_log.symlink_to(log_path)
    other_symlink = tmp_path / "other_link.jsonl"
    other_symlink.symlink_to(log_path)

    sub = tmp_path / "sub"
    sub.mkdir()
    rel_symlink = sub / "rel_link.jsonl"
    rel_symlink.symlink_to(Path("..") / "log.jsonl")

    hardlink = tmp_path / "hardlink.jsonl"
    os.link(log_path, hardlink)

    nonexistent = tmp_path / "new.stamps.jsonl"
    dangling = tmp_path / "dangling.stamps.jsonl"
    dangling.symlink_to(tmp_path / "missing_target.jsonl")

    loop_a = tmp_path / "loop_a.jsonl"
    loop_b = tmp_path / "loop_b.jsonl"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)

    assert rfc3161.is_same_path(log_path, log_path) is True
    assert rfc3161.is_same_path(log_path, Path("./log.jsonl")) is True
    assert rfc3161.is_same_path(log_path, symlink_to_log) is True
    assert rfc3161.is_same_path(symlink_to_log, log_path) is True
    assert rfc3161.is_same_path(symlink_to_log, other_symlink) is True
    assert rfc3161.is_same_path(log_path, hardlink) is True
    assert rfc3161.is_same_path(log_path, rel_symlink) is True
    assert rfc3161.is_same_path(nonexistent, Path("./new.stamps.jsonl")) is True
    assert rfc3161.is_same_path(log_path, nonexistent) is False
    assert rfc3161.is_same_path(log_path, dangling) is False
    assert rfc3161.is_same_path(log_path, loop_a) is False
    assert rfc3161.is_same_path(loop_a, loop_a) is True
    assert rfc3161.is_same_path(loop_a, Path("./loop_a.jsonl")) is True

    def _must_not_call(*_args: object, **_kwargs: object) -> bytes:
        raise AssertionError("TSA must not be called when --out points to the log itself")

    monkeypatch.setattr(rfc3161, "submit_timestamp", _must_not_call)
    for log_arg, out_arg in (
        (log_path, hardlink),
        (log_path, rel_symlink),
        (symlink_to_log, log_path),
        (loop_a, Path("./loop_a.jsonl")),
    ):
        with pytest.raises(AnchorError, match="decision log itself"):
            rfc3161.stamp_decision_log(log_arg, stamp_path=out_arg)


def _three_decision_log(path: Path) -> list[str]:
    store = _write_chained_live_log(
        path,
        [
            (T0 + timedelta(minutes=59, seconds=50), "buy"),
            (T0 + timedelta(hours=1, minutes=59, seconds=50), "hold"),
            (T0 + timedelta(hours=2, minutes=59, seconds=50), "exit"),
        ],
    )
    return [entry.entry_hash for entry in store.read().entries if entry.entry_hash]


def _chart_words(chart: str) -> str:
    return " ".join(" ".join(ElementTree.parse(chart).getroot().itertext()).split())


def test_a_partly_stamped_log_leads_with_what_is_not_proven(fake_env, tmp_path: Path) -> None:
    log_path = tmp_path / "live.jsonl"
    hashes = _three_decision_log(log_path)
    first_only = _anchor_file(
        tmp_path / "first.stamps.jsonl", [(0, hashes[0], T0 + timedelta(minutes=59, seconds=55))]
    )

    body = _judge_json(log_path, "--stamps", str(first_only))

    assert body["anchor_status"] == AnchorStatus.PARTIAL.value
    assert (
        "NOT FULLY TIME-PROVEN: 2 of 3 scored decisions have no signed time from before their "
        "bar opened (0 stamped late, 2 never stamped). The author could have known what "
        "happened next, and the result may rest on exactly these decisions."
    ) in body["caveats"]
    assert "NOT FULLY TIME-PROVEN (2 OF 3 UNPROVEN)" in _chart_words(body["chart"])
    assert not any("PARTIALLY" in text for text in (*body["caveats"], _chart_words(body["chart"])))


def test_a_stamp_that_came_late_is_counted_as_unproven(fake_env, tmp_path: Path) -> None:
    log_path = tmp_path / "live.jsonl"
    hashes = _three_decision_log(log_path)
    late_head = _anchor_file(
        tmp_path / "late.stamps.jsonl",
        [
            (0, hashes[0], T0 + timedelta(minutes=59, seconds=55)),
            (2, hashes[2], T0 + 3 * HOUR + timedelta(seconds=5)),
        ],
    )

    body = _judge_json(log_path, "--stamps", str(late_head))

    assert any(
        "NOT FULLY TIME-PROVEN: 2 of 3 scored decisions" in c
        and "(2 stamped late, 0 never stamped)" in c
        for c in body["caveats"]
    )
    assert "NOT FULLY TIME-PROVEN (2 OF 3 UNPROVEN)" in _chart_words(body["chart"])


def test_a_fully_proven_log_says_it_could_be_cut_short(fake_env, tmp_path: Path) -> None:
    log_path = tmp_path / "live.jsonl"
    hashes = _three_decision_log(log_path)
    stamps = _anchor_file(
        tmp_path / "all.stamps.jsonl",
        [
            (seq, digest, T0 + timedelta(hours=seq + 1) - timedelta(seconds=10))
            for seq, digest in enumerate(hashes)
        ],
    )

    body = _judge_json(log_path, "--stamps", str(stamps))

    assert body["anchor_status"] == AnchorStatus.VERIFIED.value
    assert any(
        "Does not rule out hidden losing runs, gaps, or a log cut short at its best moment." in c
        for c in body["caveats"]
    )


def test_the_json_only_claims_the_log_was_recorded_live(fake_env, tmp_path: Path) -> None:
    log_path = tmp_path / "live.jsonl"
    _three_decision_log(log_path)

    body = _judge_json(log_path)

    assert body["claims_recorded_live"] is True
    assert "recorded_live" not in body


def test_a_stamp_file_beside_the_log_is_used_and_named(fake_env, tmp_path: Path) -> None:
    log_path = tmp_path / "live.jsonl"
    hashes = _three_decision_log(log_path)
    beside = _anchor_file(
        tmp_path / "live.jsonl.stamps.jsonl",
        [
            (seq, digest, T0 + timedelta(hours=seq + 1) - timedelta(seconds=10))
            for seq, digest in enumerate(hashes)
        ],
    )
    until = (T0 + len(PRICES) * HOUR).isoformat()

    scored = _judge_json(log_path)
    assert scored["anchor_status"] == AnchorStatus.VERIFIED.value
    assert scored["stamp_files"] == [str(beside)]
    text = judge_cli.run([str(log_path), "--until", until])
    assert f"stamp file: {beside}" in text
    assert "TIME-PROVEN BEFORE BAR" in text

    verified = json.loads(judge_cli.run(["verify", str(log_path), "--no-bars", "--json"]))
    assert verified["anchors_verified"] == 3
    assert verified["stamp_files"] == [str(beside)]
    assert f"stamp file: {beside}" in judge_cli.run(["verify", str(log_path), "--no-bars"])

    elsewhere = _anchor_file(
        tmp_path / "other.stamps.jsonl", [(0, hashes[0], T0 + timedelta(minutes=59, seconds=55))]
    )
    overridden = _judge_json(log_path, "--stamps", str(elsewhere))
    assert overridden["stamp_files"] == [str(elsewhere)]
    assert overridden["anchor_status"] == AnchorStatus.PARTIAL.value

    second = _anchor_file(
        tmp_path / "second.stamps.jsonl",
        [(2, hashes[2], T0 + timedelta(hours=2, minutes=59, seconds=55))],
    )
    both_text = judge_cli.run(
        [str(log_path), "--until", until, "--stamps", str(elsewhere), "--stamps", str(second)]
    )
    assert f"stamp files: {elsewhere}, {second}" in both_text


def test_a_folder_named_verify_or_stamp_does_not_hide_the_command(fake_env, tmp_path: Path) -> None:
    log_path = tmp_path / "live.jsonl"
    _three_decision_log(log_path)
    (tmp_path / "verify").mkdir()
    (tmp_path / "stamp").mkdir()

    verified = json.loads(judge_cli.run(["verify", str(log_path), "--no-bars", "--json"]))
    assert verified["chain_status"] == "intact"
    with pytest.raises(JudgeError) as refused:
        judge_cli.run(["stamp", str(tmp_path / "missing.jsonl")])
    assert refused.value.code is JudgeErrorCode.LOG_NOT_FOUND


def test_a_log_named_verify_or_stamp_is_still_scored_when_passed_with_a_path(
    fake_env, tmp_path: Path
) -> None:
    until = (T0 + len(PRICES) * HOUR).isoformat()
    for name in ("verify", "stamp"):
        _three_decision_log(tmp_path / name)
        body = json.loads(judge_cli.run([f"./{name}", "--until", until, "--json"]))
        assert body["decisions"] == 3


def test_renamed_public_names_have_no_legacy_aliases() -> None:
    import rivus_sdk.local as sdk_local

    assert hasattr(sdk_local, "stamp_decision_log")
    assert not hasattr(sdk_local, "anchor_decision_log")
    assert hasattr(rfc3161, "stamp_decision_log")
    assert not hasattr(rfc3161, "anchor_decision_log")
    assert hasattr(rfc3161, "default_stamp_path")
    assert not hasattr(rfc3161, "default_anchor_path")
    assert hasattr(JudgeErrorCode, "STAMP_MISMATCH")
    assert hasattr(JudgeErrorCode, "STAMP_FAILED")
    assert not hasattr(JudgeErrorCode, "ANCHOR_MISMATCH")
    assert not hasattr(JudgeErrorCode, "ANCHOR_FAILED")

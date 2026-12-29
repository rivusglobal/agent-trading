"""RFC 3161 time-stamping client and verifier for decision-log stamps.

Only a bare 32-byte SHA-256 digest is ever sent to the time-stamping authority: no filenames,
symbols, timestamps, or trading decisions leave the machine. Verification calls the standard
``openssl ts -verify`` on the signed token, so it can be checked the same way, with the same
tool, by anyone.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import requests
from requests.certs import where as default_ca_bundle

from rivus.adapters.local.storage.decision_log_store import read_decision_log_jsonl
from rivus.core.contracts.decision_log import (
    ChainStatus,
    DecisionLogError,
    TamperedDecisionLogError,
    verify_decision_log_chain,
)
from rivus.core.contracts.decision_log_anchor import (
    MAX_TOKEN_BYTES,
    AnchorEnvelope,
    AnchorError,
    build_timestamp_query,
    serialize_anchor_envelope,
)

DEFAULT_TSA_URL: Final[str] = "http://timestamp.digicert.com"
_QUERY_CONTENT_TYPE: Final[str] = "application/timestamp-query"
_OPENSSL_TIMEOUT_SECONDS: Final[int] = 30
_MONTHS: Final[dict[str, int]] = {
    name: number
    for number, name in enumerate(
        ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
        start=1,
    )
}
_STAMP_TIME: Final[re.Pattern[str]] = re.compile(
    r"^Time stamp: (?P<mon>[A-Z][a-z]{2}) +(?P<day>\d{1,2}) (?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2})"
    r"(?:\.(?P<frac>\d+))? (?P<year>\d{4}) GMT$",
    re.MULTILINE,
)


class AnchorNetworkError(RuntimeError):
    """Raised when the time-stamping authority cannot be reached or refuses the request."""


class AnchorToolError(RuntimeError):
    """Raised when the ``openssl`` program needed to check a timestamp is not available."""


def default_stamp_path(log_path: Path) -> Path:
    """Default ``.stamps.jsonl`` sidecar path for ``log_path``."""
    return log_path.with_name(f"{log_path.name}.stamps.jsonl")


def is_same_path(first: Path, second: Path) -> bool:
    """True when ``first`` and ``second`` point to the same filesystem path."""
    if os.path.exists(first) and os.path.exists(second):
        return os.path.samefile(first, second)
    return os.path.realpath(first) == os.path.realpath(second)


def submit_timestamp(
    digest_hex: str, *, tsa_url: str = DEFAULT_TSA_URL, timeout: float = 15.0
) -> bytes:
    """Ask a time-stamping authority to sign ``digest_hex`` and return its DER response."""
    try:
        response = requests.post(
            tsa_url,
            data=build_timestamp_query(digest_hex),
            headers={"Content-Type": _QUERY_CONTENT_TYPE},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise AnchorNetworkError(
            f"could not reach the time-stamping authority {tsa_url}: {exc}"
        ) from exc
    if response.status_code != 200 or not response.content:
        raise AnchorNetworkError(f"{tsa_url} answered HTTP {response.status_code}")
    return response.content


def _openssl(args: list[str]) -> str:
    program = shutil.which("openssl")
    if program is None:
        raise AnchorToolError(
            "the openssl program is needed to check timestamps and was not found on PATH"
        )
    try:
        done = subprocess.run(
            [program, *args],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=_OPENSSL_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise AnchorToolError(f"openssl {' '.join(args[:2])} did not finish in time") from exc
    if done.returncode != 0:
        text = done.stderr or done.stdout
        specific = re.search(r"Verify error:[^\n]*", text)
        if specific is not None:
            detail = specific.group(0)
        else:
            quiet = re.sub(r"\S*/\S+\.c:\d+:?", "", text)
            detail = " ".join(quiet.split())[:300]
        raise AnchorError(f"openssl {' '.join(args[:2])} failed: {detail}")
    return done.stdout


def extract_token(response: bytes) -> bytes:
    """Take the signed token out of an authority's response.

    The response wraps the token in a status message that nobody signs. Everything that is stored
    or read afterwards comes from the token alone.
    """
    if not response or len(response) > MAX_TOKEN_BYTES:
        raise AnchorError(f"a timestamp response must be 1 to {MAX_TOKEN_BYTES} bytes")
    with tempfile.TemporaryDirectory(prefix="rivus_tsr_") as scratch:
        reply, token = Path(scratch) / "r.tsr", Path(scratch) / "t.tst"
        reply.write_bytes(response)
        _openssl(["ts", "-reply", "-in", str(reply), "-token_out", "-out", str(token)])
        return token.read_bytes()


def _signed_time(text: str) -> datetime:
    """The one signing time in the text ``openssl ts -reply -token_in -text`` prints for a token.

    openssl adds a fixed "Status info" block of its own in front of the signed "TST info"; the
    time is accepted only if it is the single time in the whole text and it sits in the signed
    part.
    """
    head, marker, signed = text.partition("\nTST info:\n")
    found = list(_STAMP_TIME.finditer(text))
    if not marker or "TST info:" in signed or len(found) != 1 or _STAMP_TIME.search(head):
        raise AnchorError(f"expected exactly one signed time in the token, found {len(found)}")
    parts = found[0]
    fraction = (parts["frac"] or "")[:6].ljust(6, "0")
    return datetime(
        int(parts["year"]),
        _MONTHS[parts["mon"]],
        int(parts["day"]),
        int(parts["h"]),
        int(parts["m"]),
        int(parts["s"]),
        int(fraction),
        tzinfo=timezone.utc,
    )


def verify_timestamp(digest_hex: str, token: bytes, *, ca_file: Path | None = None) -> datetime:
    """Check a signed token with ``openssl ts -verify`` and return the time it signed.

    The token must carry a valid signature, by a time-stamping certificate that chains to a root
    in ``ca_file`` (default: the Mozilla roots bundled with ``requests``), over exactly
    ``digest_hex``. The signing time is read from the same token and nothing else. Revocation is
    not checked and certificate validity is judged at the time of verification, not the time
    stamped.
    """
    if not token or len(token) > MAX_TOKEN_BYTES:
        raise AnchorError(f"a timestamp token must be 1 to {MAX_TOKEN_BYTES} bytes")
    roots = Path(default_ca_bundle()) if ca_file is None else ca_file
    with tempfile.TemporaryDirectory(prefix="rivus_tsr_") as scratch:
        work = Path(scratch)
        signed, query, chain = (work / name for name in ("t.tst", "q.tsq", "c.pem"))
        signed.write_bytes(token)
        query.write_bytes(build_timestamp_query(digest_hex))
        _openssl(
            ["pkcs7", "-inform", "DER", "-in", str(signed), "-print_certs", "-out", str(chain)]
        )
        _openssl(
            [
                "ts",
                "-verify",
                "-token_in",
                "-in",
                str(signed),
                "-queryfile",
                str(query),
                "-CAfile",
                str(roots),
                "-untrusted",
                str(chain),
            ]
        )
        text = _openssl(["ts", "-reply", "-token_in", "-in", str(signed), "-text"])
    return _signed_time(text)


def stamp_decision_log(
    log_path: Path,
    *,
    stamp_path: Path | None = None,
    tsa_url: str = DEFAULT_TSA_URL,
    timeout: float = 15.0,
) -> tuple[AnchorEnvelope, datetime]:
    """Stamp ``log_path``'s head ``entry_hash`` and append the checked token to the sidecar.

    Returns the stored stamp and the time its token signed.
    """
    target = default_stamp_path(log_path) if stamp_path is None else stamp_path
    if is_same_path(log_path, target):
        raise AnchorError(
            f"stamp output path {target} is the decision log itself; "
            "writing a stamp there would corrupt the log"
        )
    log = read_decision_log_jsonl(log_path)
    if not log.entries:
        raise DecisionLogError(f"{log_path}: decision log is empty; nothing to stamp")
    report = verify_decision_log_chain(log.entries)
    if report.status is ChainStatus.TAMPERED:
        raise TamperedDecisionLogError(report.error_line or 1, report.reason or "hash chain broken")
    head = log.entries[-1]
    if report.status is ChainStatus.UNCHAINED or head.entry_hash is None or head.seq is None:
        raise DecisionLogError(
            f"{log_path}: legacy unchained (v1) logs cannot stamp a chain head; "
            "record decisions with AppendOnlyDecisionLog to create a chained (v2) log"
        )
    token = extract_token(submit_timestamp(head.entry_hash, tsa_url=tsa_url, timeout=timeout))
    signed_at = verify_timestamp(head.entry_hash, token)
    envelope = AnchorEnvelope(digest=head.entry_hash, token=token, seq=head.seq)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("ab") as handle:
        handle.write((serialize_anchor_envelope(envelope) + "\n").encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    return envelope, signed_at

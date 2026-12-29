"""Real Form 4 filings keep their officer flag whether they write it as ``1`` or ``true``."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from defusedxml import ElementTree

from rivus.adapters.sec.form4_client import _parse_transaction_rows

_FILINGS = Path(__file__).parent / "filings"


def _rows(xml: bytes) -> list[dict[str, object]]:
    return _parse_transaction_rows(
        ElementTree.fromstring(xml),
        symbol="X",
        accession="a",
        filing_date_str="2026-12-23",
        accepted_at=datetime(2026, 12, 23, tzinfo=timezone.utc),
    )


@pytest.mark.parametrize("filing", ["form4_true.xml", "form4_one.xml"])
def test_officer_is_read_from_both_spellings(filing: str) -> None:
    rows = _rows((_FILINGS / filing).read_bytes())

    assert rows
    assert {(row["is_officer"], row["is_director"]) for row in rows} == {(True, False)}


def test_an_unreadable_flag_gives_a_warning_and_no_rows(caplog: pytest.LogCaptureFixture) -> None:
    xml = (_FILINGS / "form4_true.xml").read_bytes()

    assert _rows(xml.replace(b"<isOfficer>true<", b"<isOfficer>yes<")) == []
    assert "sec_form4_unreadable_reporting_owner" in caplog.messages


def test_whitespace_only_flag_is_treated_as_absent_false() -> None:
    xml = (_FILINGS / "form4_true.xml").read_bytes()

    rows = _rows(xml.replace(b"<isOfficer>true<", b"<isOfficer>   <"))

    assert rows
    assert {(row["is_officer"], row["is_director"]) for row in rows} == {(False, False)}

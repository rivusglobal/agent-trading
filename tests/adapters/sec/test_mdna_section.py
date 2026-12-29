"""The MD&A section of a real filing is read out of its HTML, or nothing is."""

from __future__ import annotations

import gzip
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pytest

from rivus.adapters.sec.constant import SEC_MDNA_TEXT_LENGTH
from rivus.adapters.sec.mdna_client import _extract_mdna_section, _strip_html
from rivus.adapters.sec.mdna_job import scorable_rows
from rivus.adapters.sec.mdna_source import sec_mdna_field_definitions

_FILINGS = Path(__file__).parent / "filings"


def _section(name: str, form_type: str = "10-Q") -> str | None:
    return _extract_mdna_section(
        _strip_html(gzip.decompress((_FILINGS / name).read_bytes())), form_type
    )


def test_a_heading_written_with_character_codes_is_found() -> None:
    section = _section("10q_character_codes.htm.gz", "10-Q")

    assert section is not None
    assert section.startswith("Item 2. Management’s Discussion and Analysis")
    assert 5_000 < len(section) < 20_000


def test_a_filing_with_no_mdna_heading_gives_nothing() -> None:
    assert _section("10q_no_mdna_heading.htm.gz", "10-Q") is None


def test_inline_tags_do_not_split_words_while_block_tags_separate_lines() -> None:
    raw = (
        b"<html><body>"
        b"<p>Intro paragraph citing Item 7. Management's Discussion and Analysis in prose.</p>"
        b"<div><b>Item 7.</b> <span>Management&#8217;s</span> Discussion and "
        b"<span>An</span><span>alysis</span> <i>o</i><i>f</i> Financial Condition</div>"
        b"<p>" + (b"Revenue grew steadily across all segments. " * 40) + b"</p>"
        b"<div><ix:nonNumeric>Item 7A.</ix:nonNumeric> "
        b"<font>Q</font><font>uantitative</font> and Qualitative Disclosures "
        b"About Market Risk</div>"
        b"<p>Market risk body.</p>"
        b"</body></html>"
    )
    text = _strip_html(raw)
    section = _extract_mdna_section(text, "10-K")

    assert section is not None
    assert section.startswith("Item 7. Management’s Discussion and Analysis of Financial Condition")
    assert "Intro paragraph" not in section
    assert "Market risk body." not in section


def test_raw_html_source_line_wraps_inside_paragraphs_do_not_create_fake_headings() -> None:
    raw = (
        b"<html><body>"
        b"<div>Item 7. Management's\nDiscussion and Analysis of Financial Condition</div>"
        b"<p>"
        + (b"Revenue grew across all segments. " * 25)
        + b"For details see\nItem 8. Financial Statements and Supplementary Data\nin this report. "
        + (b"Margins expanded further. " * 30)
        + b"</p>"
        b"<div>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</div>"
        b"<p>After section.</p>"
        b"</body></html>"
    )
    section = _extract_mdna_section(_strip_html(raw), "10-K")

    assert section is not None
    assert section.startswith("Item 7. Management's Discussion and Analysis")
    assert "Margins expanded further." in section
    assert "After section." not in section


def test_cross_references_and_toc_with_short_titles_do_not_overrun() -> None:
    prose_prefix = (
        "Table of Contents\n"
        "Item 7. Management's Discussion and Analysis of Financial Condition 36\n"
        "Item 7A. Market Risk 65\n"
        "Item 1. Business\n"
        "See pages 36 through 44 of Item 7. Management's Discussion and Analysis of Financial "
        "Condition and Results of Operations for more detail.\n"
        + ("Business description. " * 80)
        + "\nItem 1A. Risk Factors\n"
        + ("Risk description. " * 80)
        + "\n"
    )
    real_mdna = (
        "Item 7. Bank of America Corporation and Subsidiaries\n"
        "Management's Discussion and Analysis of Financial Condition and Results of Operations\n"
        + ("Operating results improved year over year. " * 40)
    )
    end = "\nItem 7A. Quantitative and Qualitative Disclosures About Market Risk\nMarket risk."

    section = _extract_mdna_section(prose_prefix + real_mdna + end, "10-K")

    assert section == real_mdna.strip()


@pytest.mark.parametrize(
    "citation",
    [
        "See notes in Item 8. Financial Statements and Supplementary Data in this Form 10-K.",
        (
            "Read with Item 7A Quantitative and Qualitative Disclosures About Market Risk "
            "of this Annual Report."
        ),
        "Described in \u201c\u2014Item 8. Financial Statements and Supplementary Data\u201d below.",
        "Read this with Part II, Item 8 of this Form 10-K.",
    ],
)
def test_inline_citations_do_not_truncate_mdna(citation: str) -> None:
    part_a = (
        "Item 7. Management's Discussion and Analysis\n"
        + ("Revenue grew across regions. " * 25)
        + "\n"
    )
    part_b = "\n" + ("Operating margins expanded further. " * 40)
    end = "\nItem 7A. Quantitative and Qualitative Disclosures About Market Risk\nTail."

    section = _extract_mdna_section(part_a + citation + part_b + end, "10-K")

    assert section == (part_a + citation + part_b).strip()


def test_10q_ignores_10k_item8_citation_and_matches_all_10q_end_variants() -> None:
    body = (
        "Item 2. Management's Discussion and Analysis of Financial Condition\n"
        + ("Quarterly revenue grew steadily. " * 30)
        + "\nItem 8. Financial Statements and Supplementary Data\n"
        + ("Discussion of prior annual statements continues. " * 30)
    )
    for end_heading in (
        "Item 4T. Controls and Procedures",
        "Item 4(T). Controls and Procedures",
        "Item 4. Disclosure Controls and Procedures",
        "Item 3. Market Risk Disclosures",
    ):
        section = _extract_mdna_section(f"{body}\n{end_heading}\nAfter section.", "10-Q")
        assert section == body.strip()


def test_standalone_heading_without_item_number_returns_none() -> None:
    integrated = (
        "Management's Discussion and Analysis of Financial Condition and Results of Operations\n"
        + ("Segment results. " * 80)
        + "\nRisk Factors\n"
        + ("Risk discussion. " * 80)
        + "\nReport of Independent Registered Public Accounting Firm\n"
    )

    assert _extract_mdna_section(integrated, "10-K") is None


def test_a_table_of_contents_line_alone_is_not_a_section() -> None:
    contents = (
        "Item 2. Management's Discussion and Analysis 9\n"
        "Item 3. Quantitative and Qualitative Disclosures About Market Risk 20"
    )

    assert _extract_mdna_section(contents, "10-Q") is None


def test_a_filing_without_a_section_is_not_scored() -> None:
    table = pa.table(
        {
            "mdna_text": pa.array([None], type=pa.string()),
            "accepted_at": pa.array(
                [datetime(2026, 1, 1, tzinfo=timezone.utc)], type=pa.timestamp("us", tz="UTC")
            ),
        }
    )

    assert scorable_rows(table) == []


def test_field_description_documents_no_value_when_section_missing() -> None:
    by_name = {d.name: d.description for d in sec_mdna_field_definitions()}
    length_desc = by_name[SEC_MDNA_TEXT_LENGTH].lower()

    assert "no value" in length_desc
    assert "falls back to the whole document" not in length_desc

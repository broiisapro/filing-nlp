"""Cleaning keeps what a filing says and drops its frame."""

import re
import time
from pathlib import Path

import pytest

from filing_nlp.corpus.clean import clean_html, clean_text, decode_html, html_to_text
from filing_nlp.corpus.universe import load_universe
from filing_nlp.sec.client import SecClient

FOLDER = Path(__file__).parent / "fixtures" / "sec"


def raw(name: str) -> str:
    (path,) = (FOLDER / "raw" / "www.sec.gov").rglob(name)
    return decode_html(path.read_bytes())


def main_documents() -> list[str]:
    with SecClient(FOLDER, offline=True) as sec:
        companies = load_universe(FOLDER / "universe.csv")
        return sorted(f.primary_document for c in companies for f in sec.filings(c.cik))


ALL = main_documents()


# --- real filings ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "kept"),
    [
        (
            "delta_i8k.htm",
            ["Payroll Support Program", "Delta yesterday a", "Delta Air Lines, Inc. (“Delta”)"],
        ),
        (
            "tgt-20231018.htm",
            ["364-Day Credit Agreement", "October 28, 2023", "Citibank, N.A., as"],
        ),
        ("form8k.htm", ["2020 Annual Meeting of Stockholders", "On April 1"]),
        ("a8k042519.htm", ["Annual Meeting of Stockholder", "Ernst & Young"]),
        ("d489050d8k.htm", ["15,087,355 398,025 4,708,004"]),
        (
            "ef20016935_8k.htm",
            ["Viessmann", "Investor Rights Agreement", "Bridge Credit Agreement"],
        ),
        ("ny20016462x1_8k.htm", ["$10.0 billion", "CrownRock"]),
        (
            "tm2310901d1_8k.htm",
            ["$750,000,000", "This Current Report does not constitute an offer"],
        ),
        ("d860516d8k.htm", ["Series K", "On March 7, 2025", "On March 13, 2025"]),
        ("wfc-8k_071119.htm", []),
    ],
)
def test_the_substance_stays(name: str, kept: list[str]) -> None:
    text = clean_html(raw(name))
    assert [phrase for phrase in kept if phrase not in text] == []


FRAME = re.compile(
    r"commission file|check the appropriate box|17 CFR|emerging growth company|"
    r"I\.?R\.?S\.? Employer|pursuant to the requirements of the securities|/s/|duly authorized|"
    r"cover page interactive data",
    re.IGNORECASE,
)


@pytest.mark.parametrize("name", ALL)
def test_cover_signature_and_exhibit_list_are_gone(name: str) -> None:
    text = clean_html(raw(name))
    assert FRAME.search(text) is None


@pytest.mark.parametrize("name", ALL)
def test_most_of_the_body_is_left(name: str) -> None:
    """Between the first item heading and the exhibit list or signature, little may go missing."""
    whole = html_to_text(raw(name))
    start = re.search(r"(?m)^items?\s+(?!9\.01)\d\.\d\d", whole, re.IGNORECASE)
    if start is None:
        assert name == "wfc-8k_071119.htm"  # Nothing but exhibits.
        return
    end = re.search(r"(?mi)^(item\s+9\.01|signatures?\s*$)", whole[start.end() :])
    body = whole[start.end() :][: end.start() if end else None]
    if len(body) > 200:
        assert len(clean_html(raw(name))) > 0.6 * len(body) - 300


@pytest.mark.parametrize("name", ALL)
def test_cleaning_again_changes_nothing(name: str) -> None:
    once = clean_html(raw(name))
    assert clean_text(once) == once


# --- text from HTML -------------------------------------------------------------------------


def test_hidden_parts_are_left_out() -> None:
    page = (
        "<html><head><title>8-K</title><style>p {}</style></head><body>"
        '<div style="display: none"><ix:header>dei:Hidden 0000320193</ix:header></div>'
        "<script>var a;</script><p>Sales rose.</p></body></html>"
    )
    assert html_to_text(page) == "Sales rose."


def test_words_split_across_tags_stay_whole_and_blocks_stay_apart() -> None:
    page = "<div>S<b>ales</b> <i>rose</i>\n in <span>May</span>.</div><div>Costs&nbsp;fell.</div>"
    assert html_to_text(page) == "Sales rose in May.\nCosts fell."


def test_a_table_row_is_one_line() -> None:
    page = (
        "<table><tr><td><p>Lee</p></td><td>10</td><td></td><td><div>2</div></td></tr>"
        "<tr><td>Ito</td><td>9</td></tr></table>"
    )
    assert html_to_text(page) == "Lee 10 2\nIto 9"


def test_a_table_used_for_layout_keeps_its_paragraphs() -> None:
    page = "<table><tr><td></td><td><p>One.</p><p>Two.</p></td></tr></table>"
    assert html_to_text(page) == "One.\nTwo."


def test_very_deep_html_does_not_crash() -> None:
    page = "<div>" * 5000 + "Sales rose." + "</div>" * 5000
    assert "Sales rose." in html_to_text(page)


def test_bytes_that_are_not_utf8() -> None:
    assert decode_html("Estée “Lauder”".encode()) == "Estée “Lauder”"
    assert decode_html("Estée “Lauder”".encode("cp1252")) == "Estée “Lauder”"


# --- text that was pasted -------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   \n ", "Sales rose.", "First line.\nSecond line."])
def test_text_without_a_frame_is_left_alone(text: str) -> None:
    assert clean_text(text) == text.strip()


def test_text_before_a_heading_stays_when_there_is_no_cover_page() -> None:
    assert clean_text("Sales rose.\nItem 8.01 Other Events.\nA plant opened.") == (
        "Sales rose.\nA plant opened."
    )


def test_pasted_text_that_mentions_the_form_is_not_a_cover_page() -> None:
    text = "Sales rose.\nSee our Current Report on Form 8-K\nfiled in May."
    assert clean_text(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "-" * 300_000,
        "Total " + "." * 300_000 + " 5",
        " " * 300_000 + "x",
        "It rose. " * 30_000 + "See Item 2.02.",
        "( Item 2.02 " * 20_000,
        "of " * 100_000 + "Item 2.02",
        "“" * 100_000 + "Item 2.02",
    ],
    ids=["dashes", "dots", "spaces", "sentences", "brackets", "small words", "quotes"],
)
def test_long_odd_text_is_cleaned_quickly(text: str) -> None:
    start = time.perf_counter()
    clean_text(text)
    assert time.perf_counter() - start < 5


COVER = "FORM 8-K\n(Commission File Number) 1-2\nAcme Inc.\n"


def test_an_introductory_note_is_kept() -> None:
    text = clean_text(
        COVER + "Introductory Note\nAcme bought Bolt.\nItem 2.01\nIt paid $5 million."
    )
    assert text == "Introductory Note\nAcme bought Bolt.\nIt paid $5 million."


def test_a_table_of_contents_does_not_hide_the_filing() -> None:
    contents = "Item 8.01 Other Events\nItem 9.01 Financial Statements and Exhibits\nSIGNATURE\n"
    signed = (
        "SIGNATURE\nPursuant to the requirements of the Securities Exchange Act of 1934, "
        "the registrant has duly caused this report to be signed.\nBy: /s/ A. Lee\n"
    )
    text = clean_text(
        COVER + contents + "Item 8.01 Other Events\nA plant opened.\n"
        "Item 9.01 Financial Statements and Exhibits\n99.1 Release\n" + signed
    )
    assert text == "A plant opened."


def test_a_signature_heading_with_brackets_is_not_kept() -> None:
    signed = "Signature(s)\nPursuant to the requirements of the Securities Exchange Act of 1934"
    assert clean_text(f"{COVER}Item 8.01\nA plant opened.\n{signed}") == "A plant opened."


def test_items_after_the_exhibit_list_are_kept() -> None:
    text = clean_text(
        COVER + "Item 9.01\n99.1 Press release\nItem 8.01\nA plant opened.\nEXHIBIT INDEX\n99.1 x"
    )
    assert text == "A plant opened."


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        # Says only where to look, so all of it goes.
        (
            "The information set forth in Item 2.03 is incorporated by reference into this Item 1.01.",
            "",
        ),
        (
            "The information in this Item 7.01, including Exhibit 99.1, shall not be deemed “filed” for purposes of Section 18 of the U.S. Securities Exchange Act of 1934.",
            "",
        ),
        (
            "Please see Item 1.01 above, which information is incorporated by reference into this Item 2.03.",
            "",
        ),
        (
            "Item 8.01 of this Current Report on Form 8-K is incorporated by reference into this Item 1.01.",
            "",
        ),
        ("Exhibit 99.1 is hereby incorporated by reference into this Item 8.01.", ""),
        (
            "In accordance with General Instruction B.2 of Form 8-K, the information furnished pursuant to this Item 2.02 shall not be deemed “filed”.",
            "",
        ),
        (
            "The release is being furnished, not filed, pursuant to Items 2.02 and 7.01 of Form 8-K.",
            "The release is being furnished, not filed.",
        ),
        ("See “Item 9.01 – Financial Statements and Exhibits.”", ""),
        # The same boilerplate without an item is no cue and stays.
        (
            "The information in Exhibit 99.1 shall not be deemed “filed”.",
            "The information in Exhibit 99.1 shall not be deemed “filed”.",
        ),
        # Says something as well, so only the mention goes.
        (
            "On May 1, Acme issued a press release, furnished pursuant to Item 2.02 as Exhibit 99.1 and incorporated by reference.",
            "On May 1, Acme issued a press release, furnished as Exhibit 99.1 and incorporated by reference.",
        ),
        (
            "Under the Certificate (as defined in Item 5.03 below), dividends stop.",
            "Under the Certificate, dividends stop.",
        ),
        (
            "Mr. Lee joined Acme, as described in Item 1.01 of this Current Report on Form 8-K.",
            "Mr. Lee joined Acme, as described.",
        ),
    ],
)
def test_sentences_that_name_items(sentence: str, expected: str) -> None:
    assert clean_text(f"It paid $5.\n{sentence}\nIt left.") == "\n".join(
        part for part in ("It paid $5.", expected, "It left.") if part
    )


def test_page_numbers_go_but_numbers_in_tables_stay() -> None:
    assert clean_text("Sales rose.\n3\nVotes 12 7\n1,204\nIt closed.") == (
        "Sales rose.\nVotes 12 7\n1,204\nIt closed."
    )


def test_offline_client_and_folder_agree() -> None:
    assert len(ALL) == len(set(ALL)) == 50
    pages = [path.name for path in (FOLDER / "raw" / "www.sec.gov").rglob("*.htm")]
    others = set(pages) - set(ALL)
    # Ten filings also have their index page and press release here.
    assert len(pages) == 70
    assert len([name for name in others if name.endswith("-index.htm")]) == 10
    assert set(ALL) < set(pages)


# --- found in the full corpus ---------------------------------------------------------------


@pytest.mark.parametrize(
    "heading",
    [
        # The end of a title on a line of its own.
        "Item 5.02\nDeparture of Directors or Principal Officers; Election of Directors; "
        "Appointment of Principal\nOfficers.",
        "Item 2.03.\nCreation of a Direct Financial Obligation or an Obligation under an "
        "Off-Balance Sheet\nAgreement of a Registrant.",
        # The end of a title in other words.
        "Item 2.03 Creation of a Direct Financial Obligation or an Obligation Under an "
        "Off-Balance Sheet Arrangement of the Registrant.",
        # A table of contents.
        "TABLE OF CONTENTS\nITEM 5.07. SUBMISSION OF MATTERS TO A VOTE OF SECURITY HOLDERS. 3\n"
        "SIGNATURES 5\nTable of Contents\n"
        "ITEM 5.07. SUBMISSION OF MATTERS TO A VOTE OF SECURITY HOLDERS.",
        # The number again, with the letters of the paragraphs.
        "Item 5.02. Departure of Directors or Certain Officers\n5.02(b), (c) and (e)",
        "Item 5.02. Departure of Directors or Certain Officers\n5.02(e).",
        # Other words for "Other Events".
        "Item 8.01 Other Event.",
        "Item 8.01. Other Items.",
        "Item 8.01\nOther Information.",
    ],
)
@pytest.mark.parametrize("between", ["\n", " "])
def test_nothing_of_a_heading_is_left(heading: str, between: str) -> None:
    assert clean_text(f"{heading}{between}On May 1, we met.") == "On May 1, we met."


def test_a_paragraph_letter_without_its_first_bracket_goes() -> None:
    assert clean_text("Item 5.02 Departure of Directors\nb) On May 3, he left.") == (
        "On May 3, he left."
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "We use our website to meet our disclosure obligations under Regulation FD. Look there.",
            "We use our website to meet our disclosure obligations. Look there.",
        ),
        (
            "This is no admission that anything here must be disclosed solely by reason of "
            "Regulation FD.",
            "This is no admission that anything here must be disclosed solely by reason.",
        ),
        (
            "It is a channel for purposes of the SEC’s Regulation Fair Disclosure (Reg. FD). "
            "Investors should look there.",
            "It is a channel for purposes. Investors should look there.",
        ),
        (
            "The following information is furnished pursuant to Regulation FD. Orders rose 5%.",
            "Orders rose 5%.",
        ),
        ("Regulation\nFD applies.\nOrders rose.", "applies.\nOrders rose."),
    ],
)
def test_the_regulation_that_names_an_item_goes(text: str, expected: str) -> None:
    assert clean_text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "The U.S. Federal Trade Commission filed a complaint on May 16.\nWe disagree with it.",
        "The plan was filed on May 12, Commission File No. 333-253077, and is included here.",
        "We changed our segments, as shown in our\nForm 8-K\nof May 1.\nSales did not change.",
    ],
)
def test_text_without_a_heading_is_not_taken_for_a_cover_page(text: str) -> None:
    """Text sent to the API often has no heading, and once these came back empty."""
    assert clean_text(text) == text


def test_the_commission_that_filed_is_not_a_cover_page() -> None:
    before = "The Federal Trade Commission filed a complaint."
    assert clean_text(f"{before}\nItem 8.01 Other Events\nWe disagree.") == (
        f"{before}\nWe disagree."
    )


def test_a_cover_page_without_a_heading_after_it_goes() -> None:
    cover = "FORM 8-K\nCommission File Number 1-2\nIndicate by check mark if it applies"
    assert clean_text(f"{cover}\nOn May 1, we met.") == "On May 1, we met."


def test_the_word_signature_alone_on_a_line_goes() -> None:
    contents = "TABLE OF CONTENTS\nItem 8.01 Other Events\nSignature"
    signed = "SIGNATURES\nAcme, Inc.\nPursuant to the requirements of the Securities Exchange Act of 1934"
    text = f"{contents}\nItem 8.01 Other Events.\nOn May 1, we met.\n{signed}"
    assert clean_text(text) == "On May 1, we met.\nAcme, Inc."


def test_no_double_spaces_where_words_were_removed() -> None:
    text = (
        "It could harm our business, results of operations and financial condition, as well as us."
    )
    assert clean_text(text) == "It could harm our business, as well as us."


@pytest.mark.parametrize(
    "line",
    [
        "Merger Agreement",
        "Other Indebtedness",
        "Equity Distribution Agreement",
        "Name Change",
        "Appointment of Chief Financial Officer",
    ],
)
def test_headings_in_the_words_of_the_company_stay(line: str) -> None:
    text = f"Item 1.01 Entry into a Material Definitive Agreement\n{line}\nOn May 1, we met."
    assert clean_text(text) == f"{line}\nOn May 1, we met."


# --- time -----------------------------------------------------------------------------------

LONG = 200_000
# What a text starts with, what is repeated until it is long, and how it ends.
CRAFTED = {
    "heading broken over many lines": ("item 1.01\n", ",1.01\n", ""),
    "furnished many times": ("item 1.01 ", "(furnished ", ")\nx"),
    "list of numbers, then furnished": ("item 1.01" + ",1.01" * 20_000, "(furnished", ")\nx"),
    "list of items in an open bracket": ("(as item 1.01", ",item 1.01", ""),
    "sentences in an open bracket": ("(as item 1.01 ", "item 1.01 x ", ""),
    "small words": ("item 1.01 x ", "of ", ""),
    "small phrases": ("item 1.01 x ", "pursuant to and in ", ""),
    "removed words in an open bracket": ("x (", "item 1.01 . ", ""),
    "small words before a regulation": ("", "under the ", "Regulation FD"),
    "a regulation many times": ("", "of the SEC’s Regulation FD (", ""),
    "dots before a title": ("." * 100_000, "other events ", ""),
}


@pytest.mark.parametrize(("start", "unit", "end"), CRAFTED.values(), ids=CRAFTED)
def test_no_text_takes_much_longer_than_its_length(start: str, unit: str, end: str) -> None:
    """The API cleans whatever it is sent, so nobody may be able to keep it busy with one text.
    Each of these once took between 5 seconds and hours. Now all take less than 0.5."""
    text = start + unit * ((LONG - len(start)) // len(unit)) + end
    before = time.process_time()
    clean_text(text)
    assert time.process_time() - before < 2.5


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("We paid (see Item 2.01 and Item 2.03(a) below) in cash.", "We paid in cash."),
        ("We paid (see Item 5.02(b) above, or Item 5.03(a) below) in cash.", "We paid in cash."),
        ("We paid (see the note) as Item 2.01 says.", "We paid (see the note) as says."),
        ("Notes.\n..... other events .....\nWe paid.", "Notes.\nWe paid."),
    ],
)
def test_brackets_and_titles_alone_on_a_line(text: str, expected: str) -> None:
    assert clean_text(text) == expected

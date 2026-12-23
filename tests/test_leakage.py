"""The label is printed in every filing, so none of it may survive cleaning.

The most important tests of the project: if one of these is wrong, every score is.
"""

import html
from pathlib import Path

import pytest

from filing_nlp.corpus.clean import clean_html, clean_text, decode_html
from filing_nlp.corpus.leakage import OFFICIAL_TITLES, find_traces
from filing_nlp.corpus.universe import load_universe
from filing_nlp.sec.client import SecClient

FOLDER = Path(__file__).parent / "fixtures" / "sec"


@pytest.fixture(scope="module")
def cleaned() -> dict[str, str]:
    with SecClient(FOLDER, offline=True) as sec:
        return {
            filing.accession: clean_html(decode_html(sec.document(filing)))
            for company in load_universe(FOLDER / "universe.csv")
            for filing in sec.filings(company.cik)
        }


def test_no_item_codes_or_titles_in_cleaned_text(cleaned: dict[str, str]) -> None:
    assert len(cleaned) == 50
    assert {key: found for key, text in cleaned.items() if (found := find_traces(text))} == {}


# Each kind of trace, put back by hand: the scan has to find it in text, and the cleaner has to
# remove it from a filing.

TRACES = {
    "heading": "Item 2.02 Results of Operations and Financial Condition.",
    "capitals": "ITEM 2.02. RESULTS OF OPERATIONS AND FINANCIAL CONDITION",
    "no-break spaces": "Item\u00a02.02.\u00a0\u00a0Results\u00a0of\u00a0Operations and Financial Condition",
    "thin space": "Item\u20098.01.",
    "zero-width space": "Item\u200b 2.\u200b02",
    "spaces inside": "I TEM 2 .02 R ESULTS OF O PERATIONS AND F INANCIAL C ONDITION",
    "no space": "Item2.02",
    "two items": "Items 2.02 and 9.01",
    "two items, second one first": "Items 7.01, 2.02",
    "second number on its own line": "and 7.01",
    "number and title": "7.01 Regulation FD",
    "with a letter": "Item 5.02(b)",
    "letter of a paragraph of an item": "(b) On May 1, Mr. Lee resigned.",
    "letters": "(d), (e)",
    "number and letters without the word item": "5.02(b), (c) and (e)",
    "regulation in a sentence": "This is given to comply with Regulation FD.",
    "regulation in full": "We use our website under the SEC’s Regulation Fair Disclosure (Reg. FD).",
    "regulation shortened": "We follow Reg FD.",
    "with number": "Item No. 5.02",
    "sentence": "This information is furnished under Item 2.02 of Form 8-K.",
    "title alone": "Regulation FD Disclosure",
    "title without a number in a sentence": "See Submission of Matters to a Vote of Security Holders above.",
    "short title alone": "Other Events",
    "short title in small letters on its own line": "other events",
    "short title in a sentence": "as described under “Other Events” below",
    "curly quotes": "Changes in Registrant’s Certifying Accountant",
    "straight quotes": "Changes in Registrant's Certifying Accountant",
    "exhibit list": "Item 9.01. Financial Statements and Exhibits.",
    "exhibit index": "EXHIBIT INDEX",
    "section heading": "Section 8 - Other Events",
    "section heading without title of an item": "Section 5 – Corporate Governance and Management",
}


@pytest.mark.parametrize("trace", TRACES.values(), ids=TRACES.keys())
def test_the_scan_finds_a_trace_put_back(cleaned: dict[str, str], trace: str) -> None:
    text = cleaned["0001104659-23-039242"]
    middle = text.index("\n", len(text) // 2)
    assert find_traces(text) == []
    assert find_traces(f"{text[:middle]}\n{trace}{text[middle:]}")


@pytest.mark.parametrize("trace", TRACES.values(), ids=TRACES.keys())
def test_the_cleaner_removes_a_trace_from_a_filing(trace: str) -> None:
    page = (
        "<html><body><p>FORM 8-K</p><p>(Commission File Number) 1-2</p><p>Item 8.01</p>"
        "<p>The company opened a plant in Ohio.</p>"
        f"<p>{html.escape(trace)}</p>"
        "<p>It hired 300 people.</p></body></html>"
    )
    text = clean_html(page)
    assert find_traces(text) == []
    assert text.startswith("The company opened a plant in Ohio.")


@pytest.mark.parametrize(
    "heading",
    [
        "<p><b>Item&nbsp;2.<span>02</span></b> <u>Results of Oper</u><u>ations and</u> Financial Condition</p>",
        "<div><font>I</font><font>TEM</font> <font>2.02</font></div><div>R<small>ESULTS OF</small> O<small>PERATIONS AND FINANCIAL CONDITION</small></div>",
        "<table><tr><td>Item 2.02</td><td>Results of Operations and Financial Condition.</td></tr></table>",
        "<table><tr><td><p>Item 2.02</p></td><td><p>Results of Operations</p><p>and Financial Condition.</p></td></tr></table>",
        "<p>Item 2.02<br/>Results of Operations and<br/>Financial Condition</p>",
        "<p>Item&#160;2.02&#8203;</p><p>&#8203;</p><p>Results of Operations and Financial Condition</p><p>.</p>",
        "<p>Section 2 &mdash; Financial Information</p><p>Item 2.02. Results of Operations and Financial Condition.</p>",
        "<p>Items 2.02\nand 7.01 Results of Operations and Financial Condition and Regulation FD Disclosure (Furnished herewith)</p>",
        "<p>Items 2.02<br/>and 7.01 Results of Operations and Financial Condition and Regulation FD Disclosure (Furnished<br/>herewith)</p>",
        "<p>Item</p><p>2.02</p><p>Results of Operations and Financial Condition</p>",
        # Titles that aren't the official ones, all taken from real filings.
        "<p>Item 5.02</p><p>Departure of Directors or Principal Officers; Election of Directors; Appointment of Principal Officers</p>",
        "<p>Item 2.03 Creation of a Direct Financial Obligation or an Obligation under an Off-Balance Sheet Arrangement</p>",
        "<p>Item 7.01</p><p>Other Events.</p>",
        "<p>Item 2.02. Results of Operations and Financial Condition (Acme, Inc.) and</p><p>Item 7.01. Regulation FD Disclosure (Acme, Inc. and Acme, L.P.).</p>",
        "<p>Item 2.02Results of Operations and Financial Condition and Exhibits</p>",
        "<p>Item 5.02(b)</p><p>(b)</p>",
    ],
)
def test_headings_leave_nothing_behind(heading: str) -> None:
    page = (
        "<html><body><p>FORM 8-K</p><p>Commission File Number 1-2</p>"
        f"{heading}<p>On May 1, the company said sales rose.</p>"
        f"{heading}<p>It also opened a plant.</p></body></html>"
    )
    assert clean_html(page) == "On May 1, the company said sales rose.\nIt also opened a plant."


def test_every_official_title_is_removed_in_every_style() -> None:
    for code, title in OFFICIAL_TITLES.items():
        for heading in (
            f"Item {code} {title}.",
            f"ITEM {code}\n{title.upper()}",
            f"Item {code}. {title.lower()}",
            title,
            title.upper(),
        ):
            text = clean_text(f"A plant opened.\n{heading}\nIt hired 300 people.")
            assert find_traces(text) == [], heading
            assert text == ("A plant opened." if code == "9.01" and "item" in heading.lower() else
                            "A plant opened.\nIt hired 300 people."), heading  # fmt: skip


@pytest.mark.parametrize(
    "text",
    [
        "Mr. Lee has no interest that must be disclosed under Item 404(a) of Regulation S-K.",
        "Schedules were left out under Item 601(b)(2) of Regulation S-K.",
        "See the risks in Item 1A of the annual report on Form 10-K.",
        "Section 5.02 of the Merger Agreement applies, and earnings were $5.02 per share.",
        "Damage from storms, war or other events outside our control could follow.",
        "A bankruptcy or receivership of the borrower is a default.",
        "Shareholders voted on the election of directors.",
        "A copy is attached as Exhibit 99.1.",
        "Acme, Inc., a Delaware corporation, and Citibank, N.A., as agent; see note (1).",
        "Restructuring charges .33 - .37 and a ratio of 3.01 to 1.00",
        "Votes 5.02 7.01 1,204",
        "The loss came from these significant items: $(2.02) per share from the pension plan.",
        "The plant met every regulation. FDA approval followed.",
    ],
)
def test_ordinary_sentences_are_neither_flagged_nor_changed(text: str) -> None:
    assert find_traces(text) == []
    assert clean_text(text) == text

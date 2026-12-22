"""The demo page: what it shows for a pasted text and for an accession number."""

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from filing_nlp import schemas
from filing_nlp.corpus.clean import clean_html, clean_text, decode_html
from filing_nlp.interfaces import StubPredictor
from filing_nlp.serve import classify
from filing_nlp.serve.filings import FilingStore

APP = Path(__file__).parents[1] / "demo" / "app.py"
FIXTURES = Path(__file__).parent / "fixtures" / "sec"
APPLE = "0000320193-25-000007"

# The heading is removed by cleaning; the rest would change if read as markdown or HTML.
PASTED = (
    "Item 2.02 Results of Operations and Financial Condition.\n"
    "**Sales** <b>rose</b> [sharply](http://example.com) this quarter."
)


@pytest.fixture(autouse=True)
def fresh(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    st.cache_resource.clear()  # The page keeps its classifier from one test to the next.
    yield
    st.cache_resource.clear()


def open_page(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> AppTest:
    """The page as `streamlit run demo/app.py -- <arguments>` starts it."""
    monkeypatch.setattr(sys, "argv", [str(APP), *arguments])
    return AppTest.from_file(str(APP), default_timeout=60).run()


def paste(page: AppTest, text: str) -> AppTest:
    page.text_area[0].input(text)
    return page.button[0].click().run()


def look_up(page: AppTest, accession: str) -> AppTest:
    page.radio[0].set_value("Accession number").run()
    page.text_input[0].input(accession)
    return page.button[0].click().run()


def shown(page: AppTest) -> list[str]:
    """What the page shows as plain text, never read as markdown or HTML."""
    return [element.value for element in page.text]


def test_a_pasted_text_is_classified(monkeypatch: pytest.MonkeyPatch) -> None:
    page = paste(open_page(monkeypatch), PASTED)

    assert not page.exception
    assert not page.error
    assert "Earnings results" in shown(page)
    table = page.dataframe[0].value
    labels = schemas.load_labels()
    assert list(table["Label"]) == [label.short_name for label in labels]
    assert list(table["Probability"]) == [0.9 if x.key == "item_2_02" else 0.1 for x in labels]
    assert list(table["Threshold"]) == [0.5] * len(labels)
    assert list(table["Given"]) == ["yes" if x.key == "item_2_02" else "" for x in labels]


def test_the_cleaned_text_is_shown_as_text(monkeypatch: pytest.MonkeyPatch) -> None:
    page = paste(open_page(monkeypatch), PASTED)

    cleaned = clean_text(PASTED)
    assert "Item 2.02" not in cleaned
    assert cleaned in shown(page)
    assert not any("Sales" in element.value for element in page.markdown)


def test_the_stub_is_the_default_and_the_page_says_what_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = open_page(monkeypatch)

    [warning] = page.warning
    assert "not predictions" in warning.value
    assert "Model: stub" in shown(page)


def test_another_model_is_chosen_by_argument_and_loaded_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = []

    class Trained(StubPredictor):
        def __init__(self) -> None:
            super().__init__()
            self.version = "trained-1"

    def open_classifier(model: str, *, data: str | None = None) -> classify.Classifier:
        opened.append((model, data))
        return classify.Classifier(Trained(), FilingStore(FIXTURES))

    monkeypatch.setattr(classify, "open_classifier", open_classifier)
    page = open_page(monkeypatch, "--model", "a-folder", "--data", "another-folder")
    paste(page, "Sales rose.")
    paste(page, "Sales fell.")

    assert opened == [("a-folder", "another-folder")]
    assert "Model: trained-1" in shown(page)
    assert not page.warning


def test_a_filing_is_classified_by_its_accession_number(monkeypatch: pytest.MonkeyPatch) -> None:
    # Spaces around it come along when a number is copied from a web page.
    page = look_up(open_page(monkeypatch, "--data", str(FIXTURES)), f" {APPLE} ")

    [document] = FilingStore(FIXTURES).documents([APPLE])
    assert not page.exception
    assert not page.error
    assert "Earnings results" in shown(page)
    assert len(page.dataframe[0].value) == len(schemas.load_labels())
    assert clean_html(decode_html(document)) in shown(page)

"""The demo page says what is wrong in plain words, and never with a traceback."""

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from filing_nlp.serve.classify import MAX_TEXT_CHARS, Classifier

APP = Path(__file__).parents[1] / "demo" / "app.py"
FIXTURES = Path(__file__).parent / "fixtures" / "sec"
EXHIBITS_ONLY_TEXT = (
    "Item 9.01 Financial Statements and Exhibits.\n(d) Exhibits\n99.1 Press release"
)


@pytest.fixture(autouse=True)
def fresh(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def open_page(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> AppTest:
    monkeypatch.setattr(sys, "argv", [str(APP), *arguments])
    return AppTest.from_file(str(APP), default_timeout=60).run()


def submit(page: AppTest) -> AppTest:
    return page.button[0].click().run()


def said(page: AppTest) -> str:
    """The error on the page: a fixed headline, then the details as plain text."""
    assert not page.exception
    [error] = page.error
    return "\n".join([error.value, *(element.value for element in page.text)])


@pytest.mark.parametrize(
    ("accession", "message"),
    [
        ("**not a number**", "an accession number looks like"),
        ("", "Type an accession number first."),
        # Not among the saved filings, and SEC cannot be asked without SEC_USER_AGENT.
        ("0000320193-25-999999", "SEC_USER_AGENT"),
    ],
)
def test_a_filing_that_cannot_be_had_says_why(
    monkeypatch: pytest.MonkeyPatch, accession: str, message: str
) -> None:
    page = open_page(monkeypatch, "--data", str(FIXTURES))
    page.radio[0].set_value("Accession number").run()
    page.text_input[0].input(accession)
    submit(page)

    assert message in said(page)
    assert not page.dataframe


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("  \n ", "Paste some text first."),
        ("x" * (MAX_TEXT_CHARS + 1), f"the most is {MAX_TEXT_CHARS}"),
    ],
)
def test_a_text_that_cannot_be_used_says_why(
    monkeypatch: pytest.MonkeyPatch, text: str, message: str
) -> None:
    page = open_page(monkeypatch)
    page.text_area[0].input(text)
    submit(page)

    assert message in said(page)
    assert not page.dataframe


def test_nothing_left_after_cleaning_gives_no_probabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = open_page(monkeypatch)
    page.text_area[0].input(EXHIBITS_ONLY_TEXT)
    submit(page)

    assert not page.exception
    [note] = page.info
    assert "nothing to classify" in note.value
    assert not page.dataframe


def test_a_model_that_cannot_be_loaded_says_why(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    page = open_page(monkeypatch, "--model", str(tmp_path / "no_such_model"))

    assert "no such model folder" in said(page)
    assert not page.text_area


@pytest.mark.parametrize("arguments", [["--modle", "stub"], ["--model"]])
def test_an_argument_that_cannot_be_used_is_not_ignored(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str]
) -> None:
    page = open_page(monkeypatch, *arguments)

    assert arguments[0] in said(page)
    assert not page.text_area


def test_an_unexpected_error_shows_nothing_about_the_machine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(self: Classifier, texts: list[str]) -> None:
        raise RuntimeError("/Users/someone/private is broken")

    monkeypatch.setattr(Classifier, "classify_texts", fail)
    page = open_page(monkeypatch)
    page.text_area[0].input("Sales rose.")
    submit(page)

    assert "could not answer" in said(page)
    assert "private" not in said(page)

"""The committed test filings can stand in for a real download and cover what tests need."""

from collections import Counter
from pathlib import Path

import pytest

from filing_nlp.corpus.labels import drop_reason, labels_for
from filing_nlp.corpus.splits import is_heldout, load_split_rules, split_for
from filing_nlp.corpus.universe import load_universe
from filing_nlp.schemas import SPLITS, label_keys
from filing_nlp.sec.client import Filing, SecClient

FOLDER = Path(__file__).parent / "fixtures" / "sec"
RULES = load_split_rules()


@pytest.fixture(scope="module")
def filings() -> list[tuple[Filing, bytes]]:
    with SecClient(FOLDER, offline=True) as sec:
        return [
            (filing, sec.document(filing))
            for company in load_universe(FOLDER / "universe.csv")
            for filing in sec.filings(company.cik)
        ]


def test_all_fifty_are_read_offline(filings: list[tuple[Filing, bytes]]) -> None:
    listed = [x.split()[1] for x in (FOLDER / "accessions.txt").read_text().splitlines()]
    assert len(listed) == 50
    assert sorted(f.accession for f, _ in filings) == sorted(listed)
    assert all(b"<html" in document.lower() for _, document in filings)


def test_they_are_small() -> None:
    assert sum(p.stat().st_size for p in FOLDER.rglob("*") if p.is_file()) < 15_000_000


def test_every_split_and_heldout_companies(filings: list[tuple[Filing, bytes]]) -> None:
    found = Counter((split_for(f.accepted, RULES), is_heldout(f.cik, RULES)) for f, _ in filings)
    assert {split for split, _ in found} == set(SPLITS)
    # One held-out company has a filing from before 2023, which has to be dropped.
    assert all(found[split, True] >= 1 for split in SPLITS)


def test_every_label_is_in_every_split(filings: list[tuple[Filing, bytes]]) -> None:
    found = Counter(
        (label, split_for(f.accepted, RULES))
        for f, _ in filings
        if drop_reason(f.form, f.items) is None
        for label in labels_for(f.items)
    )
    assert all(found[label, "train"] >= 2 for label in label_keys())
    assert all(found[label, split] >= 1 for label in label_keys() for split in SPLITS)


def test_the_awkward_kinds_are_there(filings: list[tuple[Filing, bytes]]) -> None:
    assert Counter(drop_reason(f.form, f.items) for f, _ in filings) == {
        None: 48,
        "amendment": 1,
        "only exhibits": 1,
    }
    assert sum(len(f.items) >= 4 for f, _ in filings) >= 5
    # Since 2019 the cover page is tagged as inline XBRL. Before that it was plain HTML.
    tagged = Counter(b"<ix:" in document for _, document in filings)
    assert tagged[True] >= 5
    assert tagged[False] >= 5


def test_one_company_is_only_in_an_older_list() -> None:
    older = list((FOLDER / "raw").rglob("CIK*-submissions-*.json"))
    assert len(older) >= 1

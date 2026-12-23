"""`ask-eval`: recall@5 of the search on set questions."""

import json
from pathlib import Path
from typing import Any

import pytest
from test_index import WordCounter

from filing_nlp.cli import main
from filing_nlp.eval import retrieval
from filing_nlp.index.build import build_index
from filing_nlp.index.search import Hit, Index
from filing_nlp.schemas import read_corpus

FIXTURES = Path(__file__).parent / "fixtures"
QUESTIONS = FIXTURES / "retrieval_questions.jsonl"


@pytest.fixture(scope="module")
def corpus_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("corpus")
    fixtures = str(FIXTURES / "sec")
    assert main(["build-corpus", "--offline", "--fixtures", fixtures, "--out", str(out)]) == 0
    return out / "corpus.parquet"


@pytest.fixture(scope="module")
def index_folder(corpus_file: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("index")
    build_index(corpus_file, out, WordCounter())
    return out


@pytest.fixture(autouse=True)
def no_download(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retrieval, "LocalEmbedder", lambda device: WordCounter())


@pytest.fixture(scope="module")
def answered(index_folder: Path) -> list[dict[str, Any]]:
    """Four questions with the filings that the stand-in finds first."""
    with Index(index_folder, WordCounter()) as index:
        passages = index.all_passages()[::20][:4]
        return [
            {
                "question": passage.text,
                "names_company": number % 2 == 0,
                "accessions": [index.search(passage.text, 1)[0].accession],
            }
            for number, passage in enumerate(passages)
        ]


def write(path: Path, questions: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(question) + "\n" for question in questions))
    return path


def ask_eval(questions: Path, index: Path, corpus: Path, out: Path, *more: str) -> int:
    paths = ["--questions", str(questions), "--index", str(index), "--corpus", str(corpus)]
    return main(["ask-eval", *paths, "--out", str(out), *more])


def recall(out: Path, group: str = "all") -> float:
    report = json.loads((out / "search.json").read_text())
    value: float = report["groups"][group]["recall_at_5"]["value"]
    return value


def test_a_wrong_expected_filing_lowers_recall(
    answered: list[dict[str, Any]],
    index_folder: Path,
    corpus_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    good = write(tmp_path / "good.jsonl", answered)
    assert ask_eval(good, index_folder, corpus_file, tmp_path / "good") == 0
    assert "recall@5 1.000" in capsys.readouterr().out
    assert recall(tmp_path / "good") == 1
    # 0.025 ** (1 / 4) is 0.398: with four right answers, 60% wrong ones can't be ruled out.
    page = (tmp_path / "good" / "search.md").read_text()
    assert "All questions: with 4 questions, up to 60% of such questions" in page

    with Index(index_folder, WordCounter()) as index:
        hits = index.search(answered[0]["question"], 5, one_per_filing=True)
    found = {hit.accession for hit in hits}
    wrong = next(name for name in read_corpus(corpus_file)["accession"] if name not in found)
    changed = [{**answered[0], "accessions": [wrong]}, *answered[1:]]
    bad = write(tmp_path / "bad.jsonl", changed)
    assert ask_eval(bad, index_folder, corpus_file, tmp_path / "bad") == 0
    assert recall(tmp_path / "bad") == pytest.approx(0.75)
    assert recall(tmp_path / "bad", "company_named") == pytest.approx(0.5)
    assert recall(tmp_path / "bad", "company_not_named") == 1
    page = (tmp_path / "bad" / "search.md").read_text()
    assert "## Not found" in page and wrong in page
    assert "All questions: with" not in page
    assert "Company not named: with 2 questions, up to 84%" in page
    assert str(tmp_path) not in page


def test_recall_is_the_share_of_the_expected_filings() -> None:
    def outcome(expected: str, found: str) -> retrieval.Outcome:
        return retrieval.Outcome("?", True, tuple(expected), tuple(found))

    assert outcome("a", "bcdea").recall == 1
    assert outcome("ab", "acdef").recall == 0.5
    assert outcome("abc", "xyz").recall == 0
    # (1 + 0.5 + 0) / 3
    found = retrieval.mean_recall([outcome("a", "a"), outcome("ab", "a"), outcome("a", "b")], 1)
    assert found.value == pytest.approx(0.5)
    assert 0 <= found.low < found.value < found.high <= 1


def test_only_the_first_five_filings_count(
    index_folder: Path, corpus_file: Path, tmp_path: Path
) -> None:
    question = "Which company announced quarterly results?"
    with Index(index_folder, WordCounter()) as index:
        hits = index.search(question, 6, one_per_filing=True)
    for place, expected in ((4, 1), (5, 0)):
        row = {"question": question, "names_company": False, "accessions": [hits[place].accession]}
        questions = write(tmp_path / "questions.jsonl", [row])
        assert ask_eval(questions, index_folder, corpus_file, tmp_path) == 0
        assert recall(tmp_path) == expected


def test_a_passage_that_is_not_in_the_filing_is_refused(
    index_folder: Path, corpus_file: Path
) -> None:
    texts = {row["accession"]: row["text"] for row in read_corpus(corpus_file).to_dicts()}
    with Index(index_folder, WordCounter()) as index:
        hit = index.search("votes for the directors", 1)[0]
    retrieval.check_quotes([hit], texts)
    moved = Hit(**{**vars(hit), "start": hit.start + 1, "end": hit.end + 1})
    with pytest.raises(retrieval.QuestionError, match="is not in the filing's text"):
        retrieval.check_quotes([moved], texts)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"accessions": ["0000000000-20-000000"]}, "not in"),
        ({"accessions": []}, "no filings"),
        ({"question": ""}, "no question"),
        ({"accessions": None}, "not a question"),
    ],
)
def test_questions_that_cannot_be_scored_are_refused(
    answered: list[dict[str, Any]],
    index_folder: Path,
    corpus_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    change: dict[str, Any],
    problem: str,
) -> None:
    questions = write(tmp_path / "questions.jsonl", [{**answered[0], **change}])
    assert ask_eval(questions, index_folder, corpus_file, tmp_path / "out") == 1
    assert problem in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_an_index_of_another_corpus_is_refused(
    answered: list[dict[str, Any]],
    index_folder: Path,
    corpus_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    other = tmp_path / "corpus.parquet"
    corpus = read_corpus(corpus_file)
    corpus.reverse().write_parquet(other)
    questions = write(tmp_path / "questions.jsonl", answered)
    assert ask_eval(questions, index_folder, other, tmp_path / "out") == 1
    assert "the index was not made from" in capsys.readouterr().err
    assert ask_eval(questions, tmp_path, corpus_file, tmp_path / "out") == 1  # no index there
    live = ["--mode", "live", "--max-calls", "1"]
    assert ask_eval(questions, index_folder, corpus_file, tmp_path / "out", *live) == 2


def test_a_limited_run_says_so(
    answered: list[dict[str, Any]], index_folder: Path, corpus_file: Path, tmp_path: Path
) -> None:
    questions = write(tmp_path / "questions.jsonl", answered)
    assert ask_eval(questions, index_folder, corpus_file, tmp_path, "--limit", "2") == 0
    assert "Not a full run" in (tmp_path / "search-first-2.md").read_text()
    assert not (tmp_path / "search.md").exists()


def test_there_are_fifty_questions_and_half_name_the_company() -> None:
    questions = retrieval.read_questions(QUESTIONS)
    assert len(questions) == 50
    assert sum(question.names_company for question in questions) == 25
    # No filing of the test years: the questions were written while those were still unread.
    years = {name[11:13] for question in questions for name in question.accessions}
    assert years <= {"19", "20", "21", "22", "23"}

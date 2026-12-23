"""`filing-nlp ask`: passages, answers and the check of their quotes. No real model is called."""

import hashlib
import json
import re
import shutil
import threading
from collections.abc import Iterator
from pathlib import Path

import duckdb
import pytest
from test_index import FIXTURES, WordCounter
from test_llm_provider import FakeServer, Reply, answer

from filing_nlp import cli
from filing_nlp.index.build import build_index
from filing_nlp.index.search import Index
from filing_nlp.llm.recordings import read_folder
from filing_nlp.retrieval import ask
from filing_nlp.retrieval.quotes import found_in
from filing_nlp.schemas import read_corpus, write_corpus

QUESTION = "Which companies announced quarterly results?"
PLACEHOLDER = "placeholder-for-the-key"
SOURCE = "The Board declared a quarterly dividend of $1.25 per share,\npayable on 1,000,000 shares."


@pytest.fixture(autouse=True)
def nothing_from_this_machine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_EXTRA_HEADERS", "LLM_COMMAND"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ask, "LocalEmbedder", lambda device: WordCounter())
    monkeypatch.chdir(tmp_path)


@pytest.fixture(scope="module")
def corpus_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("corpus")
    line = ["build-corpus", "--offline", "--fixtures", str(FIXTURES), "--out", str(out)]
    assert cli.main(line) == 0
    return out / "corpus.parquet"


@pytest.fixture(scope="module")
def folder(corpus_file: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("index")
    build_index(corpus_file, out, WordCounter())
    return out


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeServer]:
    fake = FakeServer()
    thread = threading.Thread(target=fake.server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    monkeypatch.setenv("LLM_BASE_URL", fake.url)
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setenv("LLM_API_KEY", PLACEHOLDER)
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def run(folder: Path, corpus_file: Path, *extra: str, question: str = QUESTION) -> int:
    return cli.main(["ask", question, "--index", str(folder), "--corpus", str(corpus_file), *extra])


def hits(folder: Path, count: int = 3) -> list[ask.Hit]:
    with Index(folder, WordCounter()) as index:
        return index.search(QUESTION, count, one_per_filing=True)


def first_words(text: str, count: int = 8) -> str:
    return " ".join(text.split()[:count])


def reply(text: str, *quotes: tuple[str, str]) -> str:
    listed = [{"accession": accession, "quote": quote} for accession, quote in quotes]
    return json.dumps({"answer": text, "quotes": listed})


def says(content: str) -> Reply:
    return Reply(body=answer(content=content))


# --- the check of a quote -------------------------------------------------------------------


@pytest.mark.parametrize(
    "quote",
    [
        "declared a quarterly dividend",
        "dividend of $1.25 per share, payable on",
        "$1.25 per share",
        "payable on 1,000,000 shares.",
    ],
)
def test_a_quote_is_found_word_for_word_whatever_the_line_breaks(quote: str) -> None:
    assert found_in(quote, SOURCE)


@pytest.mark.parametrize(
    "quote",
    [
        "declared a special dividend",  # one changed word
        "declared quarterly dividend",  # a word left out
        "Declared a quarterly dividend",  # another spelling
        "eclared a quarterly dividend",  # a cut word
        "declared a quarterly divi",
        "a quarterly dividend of $1.2",  # a cut number
        "25 per share, payable",
        "payable on 1,000",
        "quarterly dividend",  # too little to mean anything
        "",
    ],
)
def test_a_changed_or_cut_quote_is_not_found(quote: str) -> None:
    assert not found_in(quote, SOURCE)


@pytest.mark.parametrize(
    ("quote", "source"),
    [
        ("binding offer to acquire", "a non-binding offer to acquire"),
        ("an offer to non", "an offer to non-binding"),
        ("5% decline in sales", "a -5% decline in sales"),
    ],
)
def test_a_hyphen_or_a_minus_sign_cannot_be_left_off(quote: str, source: str) -> None:
    assert not found_in(quote, source)
    assert found_in(source, source)


def test_an_answer_with_exact_quotes_is_accepted(folder: Path) -> None:
    shown = hits(folder)
    quote = first_words(shown[0].text)

    accepted = ask.judge(reply("It did.", (shown[0].accession, quote)), shown)

    assert accepted.answer == "It did."
    assert [(q.accession, q.text) for q in accepted.quotes] == [(shown[0].accession, quote)]


def test_one_changed_word_rejects_the_whole_answer(folder: Path) -> None:
    shown = hits(folder)
    good = first_words(shown[0].text)
    words = first_words(shown[1].text).split()
    words[3] = "zebra"

    with pytest.raises(ask.Rejected, match="word for word"):
        ask.judge(
            reply("Both.", (shown[0].accession, good), (shown[1].accession, " ".join(words))), shown
        )


def test_a_quote_must_come_from_the_filing_it_is_said_to(folder: Path) -> None:
    shown = hits(folder)
    elsewhere = next(hit for hit in shown[1:] if not found_in(first_words(hit.text), shown[0].text))

    with pytest.raises(ask.Rejected, match="word for word"):
        ask.judge(reply("It did.", (shown[0].accession, first_words(elsewhere.text))), shown)
    with pytest.raises(ask.Rejected, match="not among"):
        ask.judge(reply("It did.", ("0000000000-24-000000", "three made up words")), shown)


@pytest.mark.parametrize(
    ("content", "why"),
    [
        ("It did.", "could not be read"),
        ('{"answer": "It did."}', "could not be read"),
        ('{"answer": "It did.", "quotes": []}', "quoted nothing"),
    ],
)
def test_an_answer_without_quotes_is_rejected(folder: Path, content: str, why: str) -> None:
    with pytest.raises(ask.Rejected, match=why):
        ask.judge(content, hits(folder))


def test_a_filing_named_in_the_answer_needs_a_quote(folder: Path) -> None:
    shown = hits(folder)
    quoted = (shown[0].accession, first_words(shown[0].text))

    with pytest.raises(ask.Rejected, match=shown[1].accession):
        ask.judge(reply(f"So did {shown[1].accession}.", quoted), shown)


# --- the command ----------------------------------------------------------------------------


def test_without_a_key_the_passages_are_the_answer(
    folder: Path, corpus_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(folder, corpus_file, "--top-k", "3") == 0

    printed = capsys.readouterr().out
    assert "No recorded answer" in printed
    for hit in hits(folder):
        assert hit.accession in printed
        assert first_words(hit.text) in " ".join(printed.split())


def test_mock_runs_the_whole_line(
    folder: Path, corpus_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(folder, corpus_file, "--mode", "mock") == 0

    printed = capsys.readouterr().out
    assert "made up" in printed
    assert "word for word" in printed


def test_a_live_answer_is_recorded_and_replays_without_a_key(
    folder: Path,
    corpus_file: Path,
    server: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    best = hits(folder, 5)[0]
    server.replies = [says(reply("One did.", (best.accession, first_words(best.text))))]

    assert run(folder, corpus_file, "--mode", "live", "--max-calls", "1") == 0
    live = capsys.readouterr().out
    monkeypatch.delenv("LLM_API_KEY")
    assert run(folder, corpus_file) == 0

    assert capsys.readouterr().out == live
    assert "One did." in live
    assert len(server.seen) == 1
    assert server.seen[0].body["thinking"] == {"type": "disabled"}
    sent = server.seen[0].body["messages"][1]["content"]
    assert QUESTION in sent and best.text in sent
    records, _ = read_folder(tmp_path / "recordings" / "ask")
    assert len(records) == 1
    # Every quote in the saved answers is found in its filing.
    sources = {row["accession"]: row["text"] for row in read_corpus(corpus_file).to_dicts()}
    for record in records:
        for quote in json.loads(record.answer)["quotes"]:
            assert found_in(quote["quote"], sources[quote["accession"]])


def test_a_rejected_answer_is_not_shown(
    folder: Path,
    corpus_file: Path,
    server: FakeServer,
    capsys: pytest.CaptureFixture[str],
) -> None:
    best = hits(folder, 5)[0]
    server.replies = [says(reply("Invented claim.", (best.accession, "words nobody ever filed")))]

    assert run(folder, corpus_file, "--mode", "live", "--max-calls", "1") == 1

    printed = capsys.readouterr().out
    assert "rejected" in printed and "word for word" in printed
    assert "Invented claim." not in printed
    assert best.accession in printed


def test_an_answer_made_from_other_passages_is_not_replayed(
    folder: Path,
    corpus_file: Path,
    server: FakeServer,
    capsys: pytest.CaptureFixture[str],
) -> None:
    best = hits(folder, 5)[0]
    server.replies = [says(reply("One did.", (best.accession, first_words(best.text))))]
    assert run(folder, corpus_file, "--mode", "live", "--max-calls", "1") == 0
    capsys.readouterr()

    assert run(folder, corpus_file, "--top-k", "2") == 0

    printed = capsys.readouterr().out
    assert "other passages" in printed
    assert "One did." not in printed


def test_an_index_of_another_corpus_is_refused(
    folder: Path, corpus_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = tmp_path / "other.parquet"
    write_corpus(read_corpus(corpus_file).head(5), other)

    assert run(folder, other) == 1
    assert "another corpus" in capsys.readouterr().err


def test_a_missing_index_or_corpus_says_what_to_do(
    folder: Path, corpus_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(tmp_path / "nowhere", corpus_file) == 1
    assert "filing-nlp index" in capsys.readouterr().err
    copied = shutil.copytree(folder, tmp_path / "copied")
    assert run(copied, tmp_path / "missing.parquet") == 1
    assert "missing.parquet" in capsys.readouterr().err


def test_an_empty_question_is_refused(folder: Path, corpus_file: Path) -> None:
    assert run(folder, corpus_file, question="   ") == 2


def test_an_index_that_does_not_hold_the_filings_words_is_refused(
    folder: Path,
    corpus_file: Path,
    server: FakeServer,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    copied = shutil.copytree(folder, tmp_path / "copied")
    with duckdb.connect(str(copied / "index.duckdb")) as db:
        db.execute("update passages set text = 'words that are in no filing'")

    assert run(copied, corpus_file, "--mode", "live", "--max-calls", "1") == 1

    assert "build it again" in capsys.readouterr().err
    assert server.seen == []  # nothing is paid for before the passages are checked


def test_the_committed_answers_are_one_for_each_set_question() -> None:
    """A change of the prompt or of a question would leave nothing to replay without a key."""
    root = Path(__file__).parents[1]
    lines = (root / "tests" / "fixtures" / "retrieval_questions.jsonl").read_text("utf-8")
    questions = [json.loads(line)["question"] for line in lines.splitlines()]
    records, cut_short = read_folder(root / ask.DEFAULT_FOLDER)

    assert cut_short == []
    assert sorted(record.accession for record in records) == sorted(
        "q-" + hashlib.sha256(question.encode()).hexdigest()[:16] for question in questions
    )
    assert {record.prompt_hash for record in records} == {ask.load_prompt().hash}
    assert len({record.model for record in records}) == 1
    assert not any(record.made_up for record in records)
    # The repository is public: no address and no path of the machine that made them.
    saved = "".join(record.model_dump_json() for record in records)
    assert re.findall(r"[\w.+-]+@[\w-]+\.\w+|/Users/|/home/", saved) == []

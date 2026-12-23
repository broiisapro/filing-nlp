"""The search index: exact passages, a pinned model, and the same results every time.

A stand-in for the embedding model counts words, so nothing is downloaded here.
"""

import re
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from filing_nlp.cli import main
from filing_nlp.index import build as build_module
from filing_nlp.index.build import INDEX_NAME, build_index
from filing_nlp.index.embed import MODEL, REVISION, Vectors
from filing_nlp.index.passages import LONGEST, split_passages
from filing_nlp.index.search import Index, IndexProblem
from filing_nlp.schemas import file_sha256, read_corpus

FIXTURES = Path(__file__).parent / "fixtures" / "sec"


class WordCounter:
    """Texts that share words are close."""

    name = "word-counter"
    revision = "1"
    dimension = 64

    def __init__(self) -> None:
        self.seen: list[str] = []

    def passages(self, texts: list[str]) -> Vectors:
        self.seen += texts
        found = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]{4,}", text.lower()):
                found[row, sum(word.encode()) * 7 % self.dimension] += 1
        lengths = np.linalg.norm(found, axis=1, keepdims=True)
        return found / np.maximum(lengths, 1e-9)

    def question(self, text: str) -> Vectors:
        return self.passages([text])[0]


@pytest.fixture(scope="module")
def corpus_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("corpus")
    assert main(["build-corpus", "--offline", "--fixtures", str(FIXTURES), "--out", str(out)]) == 0
    return out / "corpus.parquet"


@pytest.fixture(scope="module")
def folder(corpus_file: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("index")
    build_index(corpus_file, out, WordCounter())
    return out


# --- passages -------------------------------------------------------------------------------


def test_every_passage_is_its_slice_of_the_source(corpus_file: Path, folder: Path) -> None:
    texts = {row["accession"]: row["text"] for row in read_corpus(corpus_file).to_dicts()}
    with Index(folder, WordCounter()) as index:
        passages = index.all_passages()
    assert {passage.accession for passage in passages} == set(texts)
    for passage in passages:
        assert passage.text == texts[passage.accession][passage.start : passage.end]
        assert passage.text == passage.text.strip() != ""


@pytest.mark.parametrize(
    "text",
    [
        "One line.",
        "First.\nSecond.\n" * 200,
        "A sentence with some words in it. " * 300,
        "x" * 5000,
        "word " * 2000,
        "Café “naïve” 😀 costs 5 €.\n" * 100,
        "Short.\n" + "A long paragraph goes on. " * 100 + "\nShort.",
    ],
    ids=["one line", "lines", "sentences", "no spaces", "no sentences", "not ascii", "mixed"],
)
def test_passages_cover_the_text_in_order(text: str) -> None:
    spans = split_passages(text)
    assert all(0 < end - start <= LONGEST for start, end in spans)
    assert all(first[1] <= second[0] for first, second in pairwise(spans))
    covered = "".join(text[start:end] for start, end in spans)
    assert "".join(covered.split()) == "".join(text.split())


def test_short_lines_are_kept_together_and_sentences_whole() -> None:
    assert split_passages("Votes\nFor 10\nAgainst 2") == [(0, 22)]
    text = "The company sold a plant in Ohio to a buyer. " * 60
    pieces = [text[start:end] for start, end in split_passages(text)]
    assert len(pieces) > 1
    assert all(piece.endswith("buyer.") for piece in pieces)


def test_an_empty_text_has_no_passages() -> None:
    assert split_passages(" \n ") == []


# --- search ---------------------------------------------------------------------------------


def test_a_passage_finds_itself_first(folder: Path) -> None:
    with Index(folder, WordCounter()) as index:
        for passage in index.all_passages()[::15]:
            best = index.search(passage.text, 1)[0]
            assert best.score >= index.search(passage.text, 3)[-1].score
            assert best.score > 0.8


def test_hits_carry_what_a_quote_needs(folder: Path, corpus_file: Path) -> None:
    corpus = {row["accession"]: row for row in read_corpus(corpus_file).to_dicts()}
    with Index(folder, WordCounter()) as index:
        hits = index.search("Which company announced quarterly results?", 5)
    assert len(hits) == 5
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)
    for hit in hits:
        row = corpus[hit.accession]
        assert (hit.company, hit.accepted, hit.labels) == (
            row["company"],
            row["acceptance_ts"],
            tuple(row["labels"]),
        )
        assert hit.text in row["text"]


def test_one_hit_for_each_filing(folder: Path) -> None:
    with Index(folder, WordCounter()) as index:
        hits = index.search("votes for and against the directors", 10, one_per_filing=True)
        assert index.search("votes for and against the directors", 1) == hits[:1]
    assert len({hit.accession for hit in hits}) == len(hits) == 10


def test_a_rebuild_gives_the_same_results(folder: Path, corpus_file: Path, tmp_path: Path) -> None:
    build_index(corpus_file, tmp_path, WordCounter())
    questions = ["new chief financial officer", "merger agreement", "notes due 2030", "dividend"]
    with Index(folder, WordCounter()) as one, Index(tmp_path, WordCounter()) as two:
        assert one.all_passages() == two.all_passages()
        for question in questions:
            assert one.search(question, 10) == two.search(question, 10)


def test_company_and_date_help_to_find_but_are_not_quoted(
    corpus_file: Path, tmp_path: Path
) -> None:
    model = WordCounter()
    build_index(corpus_file, tmp_path, model)
    filings = {row["accession"]: row for row in read_corpus(corpus_file).to_dicts()}
    with Index(tmp_path, model) as index:
        passages = index.all_passages()
    assert len(model.seen) == len(passages)
    for seen, passage in zip(model.seen, passages, strict=True):
        first, _, rest = seen.partition("\n")
        assert first.startswith(filings[passage.accession]["company"] + ", ")
        assert re.search(r", [A-Z][a-z]+ \d{1,2}, 20\d\d$", first)
        assert rest == passage.text


# --- what an index was made from ------------------------------------------------------------


def test_the_index_knows_its_corpus_and_model(folder: Path, corpus_file: Path) -> None:
    with Index(folder, WordCounter()) as index:
        assert index.corpus_sha256 == file_sha256(corpus_file)
        assert (index.model, index.revision) == ("word-counter", "1")


def test_another_model_is_refused(folder: Path) -> None:
    other = WordCounter()
    other.revision = "2"
    with pytest.raises(IndexProblem, match="word-counter"):
        Index(folder, other)


def test_a_missing_index_says_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(IndexProblem, match="filing-nlp index"):
        Index(tmp_path, WordCounter())


def test_the_real_model_is_pinned_by_commit() -> None:
    assert MODEL.count("/") == 1
    assert re.fullmatch(r"[0-9a-f]{40}", REVISION)


# --- the command ----------------------------------------------------------------------------


@pytest.fixture
def command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build_module, "LocalEmbedder", lambda device: WordCounter())


@pytest.mark.usefixtures("command")
def test_the_command_builds_an_index(
    corpus_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "new" / "index"
    assert main(["index", "--corpus", str(corpus_file), "--out", str(out)]) == 0
    assert "46 filings" in capsys.readouterr().out
    assert [path.name for path in out.iterdir()] == [INDEX_NAME]


@pytest.mark.usefixtures("command")
def test_a_limited_index_does_not_replace_a_whole_one(corpus_file: Path, tmp_path: Path) -> None:
    line = ["index", "--corpus", str(corpus_file), "--out", str(tmp_path)]
    assert main([*line, "--limit", "5"]) == 0
    assert main(line) == 0
    assert main([*line, "--limit", "5"]) == 2
    with Index(tmp_path, WordCounter()) as index:
        assert len({passage.accession for passage in index.all_passages()}) == 46


@pytest.mark.usefixtures("command")
def test_a_failed_build_leaves_the_old_index(
    corpus_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    line = ["index", "--corpus", str(corpus_file), "--out", str(tmp_path)]
    assert main(line) == 0
    before = file_sha256(tmp_path / INDEX_NAME)

    def broken(self: WordCounter, texts: list[str]) -> Vectors:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(WordCounter, "passages", broken)
    with pytest.raises(RuntimeError):
        main(line)
    assert file_sha256(tmp_path / INDEX_NAME) == before
    assert [path.name for path in tmp_path.iterdir()] == [INDEX_NAME]


def test_a_missing_corpus_is_explained_before_a_model_is_loaded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build_module, "LocalEmbedder", lambda device: pytest.fail("loaded"))
    missing = tmp_path / "corpus.parquet"
    assert main(["index", "--corpus", str(missing), "--out", str(tmp_path)]) == 1
    assert "corpus.parquet" in capsys.readouterr().err


def test_a_filing_twice_is_refused(corpus_file: Path, tmp_path: Path) -> None:
    rows = pl.read_parquet(corpus_file)
    pl.concat([rows, rows.head(1)]).write_parquet(tmp_path / "corpus.parquet")
    with pytest.raises(ValueError, match="accession"):
        build_index(tmp_path / "corpus.parquet", tmp_path, WordCounter())

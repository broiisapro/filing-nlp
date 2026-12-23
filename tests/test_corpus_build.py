"""`fetch` and `build-corpus`, on the 50 test filings and a fake SEC that serves them."""

import json
import shutil
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import httpx
import polars as pl
import pytest

from filing_nlp import schemas
from filing_nlp.cli import main
from filing_nlp.corpus import build as build_module
from filing_nlp.corpus.build import build_corpus
from filing_nlp.corpus.fetch import fetch
from filing_nlp.corpus.filings import list_filings
from filing_nlp.corpus.leakage import find_traces
from filing_nlp.corpus.splits import check_splits, is_heldout, load_split_rules
from filing_nlp.corpus.universe import Company, load_universe
from filing_nlp.sec.client import Filing, SecClient

FOLDER = Path(__file__).parent / "fixtures" / "sec"
RULES = load_split_rules()
COMPANIES = load_universe(FOLDER / "universe.csv")
OFFLINE = ["--offline", "--fixtures", str(FOLDER)]


class FakeSec:
    """Serves the test filings and can be told to fail."""

    def __init__(self) -> None:
        self.files = {}
        for line in (FOLDER / "manifest.jsonl").read_text().splitlines():
            entry = json.loads(line)
            self.files[entry["url"]] = (FOLDER / entry["path"]).read_bytes()
        self.asked: list[str] = []
        self.kill_at: int | None = None
        self.status: dict[str, int] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if len(self.asked) == self.kill_at:
            raise KeyboardInterrupt
        self.asked.append(url)
        if url in self.status:
            return httpx.Response(self.status[url])
        return (
            httpx.Response(200, content=self.files[url])
            if url in self.files
            else httpx.Response(404)
        )

    def open(self, root: Path) -> SecClient:
        return SecClient(
            root,
            user_agent="Test Person test@example.com",
            transport=httpx.MockTransport(self),
            sleep=lambda seconds: None,
        )


@pytest.fixture
def server() -> FakeSec:
    return FakeSec()


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    out = tmp_path_factory.mktemp("built")
    assert main(["build-corpus", *OFFLINE, "--out", str(out)]) == 0
    yield out / "corpus.parquet"


def documents(urls: list[str]) -> list[str]:
    return [url for url in urls if "/Archives/" in url]


# --- build ----------------------------------------------------------------------------------


def test_offline_build_writes_a_valid_corpus(built: Path) -> None:
    corpus = schemas.read_corpus(built)
    check_splits(corpus, RULES)
    # 50 without the amendment, the one with only exhibits, a held-out company's filing from
    # 2019, and Apple's filing of 2025 that repeats the words of 2022.
    assert corpus.height == 46
    assert "0000320193-22-000006" in corpus["accession"].to_list()
    assert "0000320193-25-000007" not in corpus["accession"].to_list()
    assert [text for text in corpus["text"] if find_traces(text)] == []


def test_every_split_has_rows_and_every_label_is_in_train(built: Path) -> None:
    corpus = schemas.read_corpus(built)
    assert set(corpus["split"]) == set(schemas.SPLITS)
    train = corpus.filter(pl.col("split") == "train")
    assert set(train["labels"].explode()) == set(schemas.label_keys())


def test_building_twice_gives_the_same_bytes(built: Path, tmp_path: Path) -> None:
    assert main(["build-corpus", *OFFLINE, "--out", str(tmp_path)]) == 0
    assert (tmp_path / "corpus.parquet").read_bytes() == built.read_bytes()


def test_cleaning_in_several_processes_gives_the_same(
    built: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build_module, "PARALLEL_FROM", 10)
    assert main(["build-corpus", *OFFLINE, "--out", str(tmp_path)]) == 0
    assert (tmp_path / "corpus.parquet").read_bytes() == built.read_bytes()


def test_counts_are_printed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["build-corpus", *OFFLINE, "--out", str(tmp_path)]) == 0
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    corpus = schemas.read_corpus(tmp_path / "corpus.parquet")
    assert "leakage check: 0 hits" in lines
    assert "50 8-K filings listed, 47 to clean" in lines
    for reason in ("amendment", "only exhibits", "held-out company before validation"):
        assert f"{reason} 1" in lines
    assert "in test, same text as in an earlier split 1" in lines
    for label in schemas.label_keys():
        counts = [
            corpus.filter((pl.col("split") == split) & pl.col("labels").list.contains(label)).height
            for split in schemas.SPLITS
        ]
        assert f"{label} {counts[0]} {counts[1]} {counts[2]}" in lines
    assert any(schemas.file_sha256(tmp_path / "corpus.parquet") in line for line in lines)


def test_a_leak_stops_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean = build_module.clean_html
    monkeypatch.setattr(
        build_module, "clean_html", lambda page: "Item 2.02 Results\n" + clean(page)
    )
    assert main(["build-corpus", *OFFLINE, "--out", str(tmp_path)]) == 1
    output = capsys.readouterr()
    assert "leakage check: 47 hits" in output.out
    assert "0000320193-22-000006" in output.err
    assert not (tmp_path / "corpus.parquet").exists()


def test_build_without_fetched_files_says_what_to_do(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["build-corpus", "--data", str(tmp_path), "--out", str(tmp_path)]) == 1
    assert "filing-nlp fetch" in capsys.readouterr().err


def test_limit_uses_the_first_companies(tmp_path: Path) -> None:
    assert main(["build-corpus", *OFFLINE, "--out", str(tmp_path), "--limit", "12"]) == 0
    corpus = schemas.read_corpus(tmp_path / "corpus.parquet")
    assert set(corpus["cik"]) <= {company.cik for company in COMPANIES[:12]}


# --- fetch ----------------------------------------------------------------------------------


def test_fetch_then_build(server: FakeSec, tmp_path: Path, built: Path) -> None:
    with server.open(tmp_path) as sec:
        assert fetch(sec, tmp_path, COMPANIES, RULES) == 0
    # Only what the corpus uses is downloaded, so 47 of the 50 documents.
    assert len(documents(server.asked)) == 47
    assert load_universe(tmp_path / "universe.csv") == COMPANIES
    assert main(["build-corpus", "--data", str(tmp_path), "--out", str(tmp_path)]) == 0
    assert (tmp_path / "corpus.parquet").read_bytes() == built.read_bytes()


@pytest.mark.parametrize("kill_at", [5, 60, 90])
def test_a_killed_fetch_continues_without_downloading_twice(
    server: FakeSec, tmp_path: Path, kill_at: int
) -> None:
    server.kill_at = kill_at
    with server.open(tmp_path) as sec, pytest.raises(KeyboardInterrupt):
        fetch(sec, tmp_path, COMPANIES, RULES)
    assert len(server.asked) == kill_at
    server.kill_at = None
    with server.open(tmp_path) as sec:
        assert fetch(sec, tmp_path, COMPANIES, RULES) == 0
    assert len(server.asked) == len(set(server.asked))
    assert len(documents(server.asked)) == 47


def test_a_half_finished_fetch_is_not_built(
    server: FakeSec, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    server.kill_at = 60
    with server.open(tmp_path) as sec, pytest.raises(KeyboardInterrupt):
        fetch(sec, tmp_path, COMPANIES, RULES)
    assert main(["build-corpus", "--data", str(tmp_path), "--out", str(tmp_path)]) == 1
    assert "filing-nlp fetch" in capsys.readouterr().err
    assert not (tmp_path / "corpus.parquet").exists()


def test_a_small_fetch_does_not_hide_that_a_larger_one_was_killed(
    server: FakeSec, tmp_path: Path
) -> None:
    with server.open(tmp_path) as sec:
        assert fetch(sec, tmp_path, COMPANIES[:3], RULES) == 0
    server.kill_at = len(server.asked) + 20
    with server.open(tmp_path) as sec, pytest.raises(KeyboardInterrupt):
        fetch(sec, tmp_path, COMPANIES, RULES)
    assert main(["build-corpus", "--data", str(tmp_path), "--out", str(tmp_path)]) == 1


def test_a_limited_fetch_does_not_shrink_a_larger_corpus(server: FakeSec, tmp_path: Path) -> None:
    with server.open(tmp_path) as sec:
        assert fetch(sec, tmp_path, COMPANIES, RULES) == 0
        assert fetch(sec, tmp_path, COMPANIES[:3], RULES, limited=True) == 0
        assert load_universe(tmp_path / "universe.csv") == COMPANIES
        # Without a limit, a shorter list is a new choice of companies.
        assert fetch(sec, tmp_path, COMPANIES[:3], RULES) == 0
        assert load_universe(tmp_path / "universe.csv") == COMPANIES[:3]


def test_a_limited_fetch_does_not_forget_what_is_not_available(
    server: FakeSec, tmp_path: Path
) -> None:
    gone = next(url for url in server.files if url.endswith("delta_i8k.htm"))
    del server.files[gone]
    with server.open(tmp_path) as sec:
        assert fetch(sec, tmp_path, COMPANIES, RULES) == 0
        assert fetch(sec, tmp_path, COMPANIES[:1], RULES, limited=True) == 0
    assert main(["build-corpus", "--data", str(tmp_path), "--out", str(tmp_path)]) == 0


def test_the_test_corpus_does_not_replace_the_real_one(
    server: FakeSec, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with server.open(tmp_path) as sec:
        assert fetch(sec, tmp_path, COMPANIES, RULES) == 0
    (tmp_path / "corpus.parquet").write_bytes(b"real")
    assert main(["build-corpus", *OFFLINE, "--out", str(tmp_path)]) == 2
    assert "--out" in capsys.readouterr().err
    assert (tmp_path / "corpus.parquet").read_bytes() == b"real"


def test_a_limited_build_does_not_replace_a_corpus(
    server: FakeSec, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with server.open(tmp_path) as sec:
        assert fetch(sec, tmp_path, COMPANIES, RULES) == 0
    line = ["build-corpus", "--data", str(tmp_path), "--out"]
    assert main([*line, str(tmp_path)]) == 0
    full = (tmp_path / "corpus.parquet").read_bytes()
    assert main([*line, str(tmp_path), "--limit", "5"]) == 2
    assert "--out" in capsys.readouterr().err
    assert (tmp_path / "corpus.parquet").read_bytes() == full
    # Elsewhere it works, and a full build may always replace a corpus.
    assert main([*line, str(tmp_path / "trial"), "--limit", "5"]) == 0
    assert main([*line, str(tmp_path / "trial")]) == 0
    assert (tmp_path / "trial" / "corpus.parquet").read_bytes() == full


def test_build_lists_filings_from_the_same_day_as_fetch(server: FakeSec, tmp_path: Path) -> None:
    """Fetch skips lists that end before 2019. Build must not ask for them."""
    lists = "https://data.sec.gov/submissions/"
    main_list = json.loads(server.files[lists + "CIK0000320193.json"])
    old = {"name": "CIK0000320193-submissions-009.json", "filingCount": 1}
    main_list["filings"]["files"] = [{**old, "filingFrom": "1994-01-26", "filingTo": "2015-10-22"}]
    server.files[lists + "CIK0000320193.json"] = json.dumps(main_list).encode()
    apple = [company for company in COMPANIES if company.cik == 320193]
    with server.open(tmp_path) as sec:
        assert fetch(sec, tmp_path, apple, RULES) == 0
    assert not any(url.endswith("009.json") for url in server.asked)
    assert main(["build-corpus", "--data", str(tmp_path), "--out", str(tmp_path)]) == 0


def test_a_document_sec_does_not_have_is_counted(
    server: FakeSec, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gone = next(url for url in server.files if url.endswith("delta_i8k.htm"))
    del server.files[gone]
    with server.open(tmp_path) as sec:
        assert fetch(sec, tmp_path, COMPANIES, RULES) == 0
    assert "1 not available" in capsys.readouterr().out
    assert main(["build-corpus", "--data", str(tmp_path), "--out", str(tmp_path)]) == 0
    assert "document not available 1" in " ".join(capsys.readouterr().out.split())


def test_one_broken_document_does_not_stop_the_rest(
    server: FakeSec, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = next(url for url in server.files if url.endswith("delta_i8k.htm"))
    server.status[broken] = 500
    with server.open(tmp_path) as sec:
        assert fetch(sec, tmp_path, COMPANIES, RULES) == 1
    assert len(set(documents(server.asked))) == 47
    assert "again" in capsys.readouterr().err


def test_fetch_gives_up_when_everything_fails(server: FakeSec, tmp_path: Path) -> None:
    server.status = {url: 500 for url in server.files if "/Archives/" in url}
    with server.open(tmp_path) as sec:
        assert fetch(sec, tmp_path, COMPANIES, RULES) == 1
    assert len(set(documents(server.asked))) == 3


def test_a_refusal_stops_the_fetch(
    server: FakeSec, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    server.status = {url: 403 for url in server.files if "/Archives/" in url}
    with server.open(tmp_path) as sec:
        assert fetch(sec, tmp_path, COMPANIES, RULES) == 1
    assert len(documents(server.asked)) == 1
    assert "SEC_USER_AGENT" in capsys.readouterr().err


def test_offline_fetch_checks_the_files(capsys: pytest.CaptureFixture[str]) -> None:
    before = sorted(p.name for p in FOLDER.iterdir())
    assert main(["fetch", *OFFLINE]) == 0
    assert "47 documents" in capsys.readouterr().out
    assert sorted(p.name for p in FOLDER.iterdir()) == before


def test_offline_fetch_notices_a_missing_file(tmp_path: Path) -> None:
    copy = tmp_path / "sec"
    shutil.copytree(FOLDER, copy)
    lines = (copy / "manifest.jsonl").read_text().splitlines()
    (copy / "manifest.jsonl").write_text(
        "".join(line + "\n" for line in lines if "delta_i8k.htm" not in line)
    )
    assert main(["fetch", "--offline", "--fixtures", str(copy)]) == 1


# --- which filings --------------------------------------------------------------------------


class Lists:
    def __init__(self, *filings: Filing) -> None:
        self.all = filings

    def filings(self, cik: int, *, since: datetime | None = None) -> list[Filing]:
        return [filing for filing in self.all if filing.cik == cik]


SEEN = next(cik for cik in range(1, 99) if not is_heldout(cik, RULES))
SEEN_2 = next(cik for cik in range(SEEN + 1, 99) if not is_heldout(cik, RULES))
HELD = next(cik for cik in range(1, 99) if is_heldout(cik, RULES))


def filing(cik: int, year: int = 2024, form: str = "8-K", number: int = 1) -> Filing:
    accession = f"0000000001-{year % 100:02d}-{number:06d}"
    when = datetime(year, 6, 1, tzinfo=UTC)
    return Filing(accession, cik, f"Company {cik}", form, when, ("8.01",), "a.htm")


def companies(*ciks: int) -> list[Company]:
    return [Company(cik, "T", f"Company {cik}", COMPANIES[0].as_of) for cik in ciks]


def reasons(sec: Lists, *ciks: int) -> list[tuple[int, str | None]]:
    return [(f.cik, reason) for f, reason in list_filings(sec, companies(*ciks), RULES)]


def test_a_filing_of_two_companies_is_used_once() -> None:
    sec = Lists(filing(SEEN), filing(SEEN_2))
    assert reasons(sec, SEEN_2, SEEN) == [
        (SEEN_2, None),
        (SEEN, "also listed under another company"),
    ]


@pytest.mark.parametrize("year", [2020, 2024])
def test_a_filing_shared_with_a_heldout_company_is_not_used(year: int) -> None:
    """Under the other company it would bring a held-out company's text into train, and in test
    it is neither from a seen nor from an unseen company."""
    sec = Lists(filing(SEEN, year), filing(HELD, year))
    shared = "shared by held-out and other companies"
    assert reasons(sec, SEEN, HELD) == [(SEEN, shared), (HELD, shared)]


def test_other_forms_and_years_are_not_listed_at_all() -> None:
    sec = Lists(filing(SEEN, 2026), filing(SEEN, form="10-Q", number=2), filing(SEEN, number=3))
    assert reasons(sec, SEEN) == [(SEEN, None)]


def test_an_empty_text_is_dropped_and_counted(tmp_path: Path) -> None:
    result = build_corpus([(filing(SEEN), b"<p>Item 8.01 Other Events</p>")], RULES)
    assert result.corpus.height == 0
    assert result.dropped == {"no text left": 1}

"""Press releases for the guidance task: found on the index page, read, split and saved."""

import argparse
from pathlib import Path

import polars as pl
import pytest
from test_corpus_build import COMPANIES, FOLDER, RULES, FakeSec

from filing_nlp.corpus import build, fetch
from filing_nlp.corpus.filings import list_filings
from filing_nlp.corpus.guidance import (
    GUIDANCE_NAME,
    NoRelease,
    index_url,
    read_releases,
    release_file,
    release_text,
    write_releases,
)
from filing_nlp.corpus.splits import check_splits
from filing_nlp.schemas import SchemaError
from filing_nlp.sec.client import Filing, SecClient


def arguments(**changes: object) -> argparse.Namespace:
    values = {
        "task": "guidance",
        "offline": True,
        "fixtures": str(FOLDER),
        "data": "data",
        "universe": str(FOLDER / "universe.csv"),
        "out": "data",
        "limit": None,
    }
    return argparse.Namespace(**{**values, **changes})


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("releases")
    assert build.run(arguments(out=str(out))) == 0
    return out / GUIDANCE_NAME


@pytest.fixture(scope="module")
def with_results() -> list[Filing]:
    with SecClient(FOLDER, offline=True) as sec:
        listed = list_filings(sec, COMPANIES, RULES)
    return [filing for filing, reason in listed if reason is None and "2.02" in filing.items]


# --- the index page -------------------------------------------------------------------------


def page(*files: tuple[str, str]) -> bytes:
    rows = "".join(
        f'<tr><td>{n}</td><td>A file</td><td><a href="/Archives/edgar/data/1/2/{name}">{name}</a>'
        f"</td><td>{kind}</td><td>10</td></tr>"
        for n, (kind, name) in enumerate(files, start=1)
    )
    return f'<table class="tableFile"><tr><th>Seq</th></tr>{rows}</table>'.encode()


@pytest.mark.parametrize("kind", ["EX-99.1", "EX-99.01", "EX-99"])
def test_the_first_exhibit_99_is_the_release(kind: str) -> None:
    files = page(("8-K", "a.htm"), ("EX-10.1", "b.htm"), (kind, "c.htm"), ("EX-99.2", "d.htm"))
    assert release_file(files) == "c.htm"


def test_the_exact_number_goes_before_a_plain_99() -> None:
    assert release_file(page(("EX-99", "a.htm"), ("EX-99.1", "b.htm"))) == "b.htm"


@pytest.mark.parametrize("kind", ["EX-99..1", "EX-99.", "EX-99.15", "EX-99.Q120 EARNINGS"])
def test_a_filer_s_own_number_will_do_if_there_is_no_other(kind: str) -> None:
    """Microsoft, Texas Instruments, Johnson & Johnson and Arista have each filed one of these."""
    assert release_file(page(("8-K", "a.htm"), (kind, "b.htm"), ("EX-99.2", "c.htm"))) == "b.htm"
    assert release_file(page((kind, "b.htm"), ("EX-99.1", "c.htm"))) == "c.htm"


def test_a_picture_beside_the_text_is_passed_over() -> None:
    assert release_file(page(("EX-99.1", "a.pdf"), ("EX-99.1", "a.htm"))) == "a.htm"


@pytest.mark.parametrize(
    ("files", "reason"),
    [
        ([("8-K", "a.htm")], "no exhibit 99"),
        ([("8-K", "a.htm"), ("EX-10.1", "b.htm")], "no exhibit 99"),
        ([("8-K", "a.htm"), ("EX-99.1", "b.pdf")], "exhibit 99 is not a text"),
    ],
)
def test_why_there_is_no_release(files: list[tuple[str, str]], reason: str) -> None:
    with pytest.raises(NoRelease, match=f"^{reason}$"):
        release_file(page(*files))


def test_a_page_that_is_no_index_is_an_error_and_not_a_missing_exhibit() -> None:
    with pytest.raises(SchemaError):
        release_file(b"<html><body>Please try again later</body></html>")


# --- the text -------------------------------------------------------------------------------


def test_html_keeps_rows_of_a_table_on_one_line() -> None:
    html = b"<p>We raise our outlook.</p><table><tr><td>EPS</td><td>$5.10</td></tr></table>"
    assert release_text("a.htm", html) == "We raise our outlook.\nEPS $5.10"


def test_the_wrapper_that_edgar_puts_around_a_file_goes() -> None:
    top = b"<DOCUMENT>\n<TYPE>EX-99.1\n<SEQUENCE>2\n<FILENAME>a.htm\n<DESCRIPTION>EX-99.1\n<TEXT>\n"
    end = b"\n</TEXT>\n</DOCUMENT>\n"
    assert release_text("a.htm", top + b"<html><p>Sales rose.</p></html>" + end) == "Sales rose."
    assert release_text("a.txt", top + b"Sales rose." + end) == "Sales rose."


def test_plain_text_keeps_its_lines() -> None:
    assert release_text("a.txt", b"We raise\nour   outlook <by 5%>.\n\n") == (
        "We raise\nour outlook <by 5%>."
    )


# --- fetch and build ------------------------------------------------------------------------


def test_ten_releases_are_built_offline(built: Path, with_results: list[Filing]) -> None:
    releases = read_releases(built)
    assert sorted(releases["accession"]) == sorted(filing.accession for filing in with_results)
    assert releases.height == 10
    assert set(releases["split"]) == {"train", "validation", "test"}
    assert releases["heldout_company"].any()
    check_splits(releases, RULES)
    assert releases["text"].str.len_chars().min() > 2000
    assert releases["url"].str.contains("/Archives/edgar/data/").all()


def test_the_same_bytes_twice(built: Path, tmp_path: Path) -> None:
    assert build.run(arguments(out=str(tmp_path))) == 0
    assert (tmp_path / GUIDANCE_NAME).read_bytes() == built.read_bytes()


def test_fetch_asks_only_for_the_index_and_the_release(
    tmp_path: Path, with_results: list[Filing], built: Path
) -> None:
    server = FakeSec()
    with server.open(tmp_path) as sec:
        assert fetch.fetch(sec, tmp_path, COMPANIES, RULES, releases=True) == 0
    asked = [url for url in server.asked if "/Archives/" in url]
    assert len(asked) == len(set(asked)) == 2 * len(with_results)
    server.asked.clear()
    with server.open(tmp_path) as sec:
        assert fetch.fetch(sec, tmp_path, COMPANIES, RULES, releases=True) == 0
    assert server.asked == []
    assert build.run(arguments(offline=False, data=str(tmp_path), out=str(tmp_path))) == 0
    assert (tmp_path / GUIDANCE_NAME).read_bytes() == built.read_bytes()


def test_every_reason_is_counted(
    tmp_path: Path, with_results: list[Filing], capsys: pytest.CaptureFixture[str]
) -> None:
    server = FakeSec()
    first, second, third, fourth, *_ = with_results
    server.status[index_url(first)] = 404
    server.files[index_url(second)] = page(("8-K", "a.htm"))
    server.files[index_url(third)] = page(("EX-99.1", "a.pdf"))
    server.files[index_url(fourth)] = page(("EX-99.1", "scan.htm"))
    scan = index_url(fourth).rsplit("/", 1)[0] + "/scan.htm"
    server.files[scan] = b"<html><body>Exhibit 99.1<img src='a.jpg'></body></html>"
    with server.open(tmp_path) as sec:
        assert fetch.fetch(sec, tmp_path, COMPANIES, RULES, releases=True) == 0
    capsys.readouterr()
    assert build.run(arguments(offline=False, data=str(tmp_path), out=str(tmp_path))) == 0
    printed = " ".join(capsys.readouterr().out.split())
    for reason in (
        "not available at SEC 1",
        "no exhibit 99 1",
        "exhibit 99 is not a text 1",
        "hardly any text in exhibit 99 1",
        "4 of 10 filings had no usable exhibit",
    ):
        assert reason in printed
    assert read_releases(tmp_path / GUIDANCE_NAME).height == 6


def test_a_killed_fetch_is_not_built(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    server = FakeSec()
    server.kill_at = 60
    with server.open(tmp_path) as sec, pytest.raises(KeyboardInterrupt):
        fetch.fetch(sec, tmp_path, COMPANIES, RULES, releases=True)
    assert build.run(arguments(offline=False, data=str(tmp_path), out=str(tmp_path))) == 1
    assert "fetch" in capsys.readouterr().err
    assert not (tmp_path / GUIDANCE_NAME).exists()


def test_a_limited_build_does_not_replace_the_releases(tmp_path: Path, built: Path) -> None:
    whole = tmp_path / GUIDANCE_NAME
    whole.write_bytes(built.read_bytes())
    assert build.run(arguments(out=str(tmp_path), limit=2)) == 2
    assert whole.read_bytes() == built.read_bytes()


# --- the file -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        pl.lit("").alias("text"),
        pl.lit("later").alias("split"),
        pl.lit("0000320193-25-000007").alias("accession"),
        pl.lit(None, dtype=pl.Int64).alias("cik"),
        pl.lit(1).alias("extra"),
    ],
    ids=["empty text", "unknown split", "accession twice", "no company", "extra column"],
)
def test_a_wrong_file_is_refused(change: pl.Expr, built: Path, tmp_path: Path) -> None:
    wrong = pl.read_parquet(built).with_columns(change)
    with pytest.raises(SchemaError):
        write_releases(wrong, tmp_path / "wrong.parquet")

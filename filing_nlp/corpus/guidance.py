"""Press releases of filings that report results, for the guidance task.

The release is exhibit 99.1, or the first exhibit 99 where a company numbers them in its own way.
EDGAR's index page of a filing lists its files with their types, so the exhibit is found there and
not by its name. `fetch` and `build-corpus` do the rest.
"""

import re
from pathlib import Path
from urllib.parse import unquote

import polars as pl
from selectolax.lexbor import LexborHTMLParser

from filing_nlp.corpus.clean import decode_html, html_to_text, tidy_lines
from filing_nlp.schemas import SPLITS, SchemaError
from filing_nlp.sec.client import Filing, SecClient, document_url

GUIDANCE_NAME = "guidance.parquet"
RESULTS = "2.02"

# The best first. About one filing in ten has only "EX-99", and one in a hundred something else.
_TYPES = (re.compile(r"EX-99\.0?1"), re.compile(r"EX-99"), re.compile(r"EX-99.*"))
_WRAPPER = re.compile(r"\s*<DOCUMENT>.{0,2000}?<TEXT>|</TEXT>\s*</DOCUMENT>\s*$", re.DOTALL)
_TEXT = re.compile(r".+\.(?:html?|txt)", re.IGNORECASE)
# A scanned release has a title at most.
MIN_LETTERS = 200

SCHEMA: dict[str, pl.DataType] = {
    "accession": pl.String(),
    "cik": pl.Int64(),
    "company": pl.String(),
    "acceptance_ts": pl.Datetime("us", "UTC"),
    "url": pl.String(),
    "text": pl.String(),
}
COLUMNS = {**SCHEMA, "split": pl.String(), "heldout_company": pl.Boolean()}


class NoRelease(Exception):
    """A filing without a press release that can be read. The message is the reason."""


def reports_results(filing: Filing) -> bool:
    return RESULTS in filing.items


def index_url(filing: Filing) -> str:
    return document_url(filing.cik, filing.accession, f"{filing.accession}-index.htm")


def release_file(page: bytes) -> str:
    """The name of the release, from a filing's index page."""
    files = []
    for row in LexborHTMLParser(decode_html(page)).css("table.tableFile tr"):
        cells, link = row.css("td"), row.css_first("a")
        if len(cells) >= 4 and link is not None:
            name = unquote((link.attributes.get("href") or "").rpartition("/")[2])
            files.append((cells[3].text(strip=True).upper(), name))
    if not files:
        raise SchemaError("this is not the index page of a filing")
    exhibits = [name for kind in _TYPES for found, name in files if kind.fullmatch(found)]
    if not exhibits:
        raise NoRelease("no exhibit 99")
    readable = next((name for name in exhibits if _TEXT.fullmatch(name)), None)
    if readable is None:
        raise NoRelease("exhibit 99 is not a text")
    return readable


def release(sec: SecClient, filing: Filing) -> tuple[str, bytes]:
    """The address of a filing's release and the release as SEC sent it."""
    try:
        name = release_file(sec.get(index_url(filing)))
    except SchemaError as error:
        raise SchemaError(f"{index_url(filing)}: {error}") from error
    url = document_url(filing.cik, filing.accession, name)
    return url, sec.get(url)


def release_text(url: str, content: bytes) -> str:
    text = _WRAPPER.sub("", decode_html(content))
    return tidy_lines(text) if url.lower().endswith(".txt") else html_to_text(text)


def is_readable(text: str) -> bool:
    return sum(char.isalpha() for char in text) >= MIN_LETTERS


def validate_releases(df: pl.DataFrame) -> None:
    if dict(df.schema) != COLUMNS:
        raise SchemaError(f"press releases: expected {COLUMNS}, got {dict(df.schema)}")
    empty = [name for name in df.columns if df[name].null_count()]
    if empty:
        raise SchemaError(f"press releases: null values in {', '.join(empty)}")
    if df["accession"].is_duplicated().any():
        raise SchemaError("press releases: an accession is listed more than once")
    if not df["split"].is_in(SPLITS).all():
        raise SchemaError(f"press releases: split must be one of {SPLITS}")
    if not all(map(is_readable, df["text"])):
        raise SchemaError("press releases: a text is empty or far too short")


def read_releases(path: Path | str) -> pl.DataFrame:
    df = pl.read_parquet(path)
    validate_releases(df)
    return df


def write_releases(df: pl.DataFrame, path: Path | str) -> None:
    validate_releases(df)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)

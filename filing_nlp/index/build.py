"""The `index` command: cut the corpus into passages and save them with their vectors."""

import argparse
import sys
import tempfile
import time
from pathlib import Path

import duckdb
import polars as pl

from filing_nlp.corpus.splits import NEW_YORK
from filing_nlp.index.embed import Embedder, LocalEmbedder
from filing_nlp.index.passages import split_passages
from filing_nlp.index.search import INDEX_NAME
from filing_nlp.schemas import SchemaError, file_sha256, read_corpus

# So many at a time, to show progress.
STEP = 6400


def _passages(corpus: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for filing in corpus.iter_rows(named=True):
        day = filing["acceptance_ts"].astimezone(NEW_YORK)
        # Most filings only say "the Company". For the vector, say which one and when.
        about = f"{filing['company']}, {day:%B} {day.day}, {day.year}\n"
        for start, end in split_passages(filing["text"]):
            text = filing["text"][start:end]
            rows.append((filing["accession"], start, end, text, about + text))
    return pl.DataFrame(
        rows, schema=["accession", "start", "end", "text", "for_vector"], orient="row"
    )


def _vectors(texts: list[str], embedder: Embedder) -> pl.Series:
    began = time.monotonic()
    parts = []
    for start in range(0, len(texts), STEP):
        vectors = embedder.passages(texts[start : start + STEP])
        parts.append(pl.Series("vector", vectors, dtype=pl.Array(pl.Float32, embedder.dimension)))
        done = min(start + STEP, len(texts))
        print(f"{done} of {len(texts)} after {time.monotonic() - began:.0f} s", flush=True)
    return pl.concat(parts)


def build_index(
    corpus_file: Path, out: Path, embedder: Embedder, limit: int | None = None
) -> tuple[int, int]:
    """Write the index and return how many filings and passages it holds."""
    corpus = read_corpus(corpus_file).sort("accession")[:limit]
    passages = _passages(corpus)
    passages = passages.with_columns(_vectors(passages["for_vector"].to_list(), embedder))
    about = {
        "corpus_sha256": file_sha256(corpus_file),
        "model": embedder.name,
        "revision": embedder.revision,
    }
    out.mkdir(parents=True, exist_ok=True)
    # Under its final name only once complete.
    with tempfile.TemporaryDirectory(dir=out, prefix=".index-") as unfinished:
        path = Path(unfinished) / INDEX_NAME
        with duckdb.connect(str(path)) as db:
            db.execute("set timezone = 'UTC'")
            db.register("corpus", corpus.to_arrow())
            db.register("found", passages.to_arrow())
            db.execute(
                "create table filings as select accession, company, acceptance_ts as accepted, "
                "labels from corpus order by accession"
            )
            db.execute(
                f'create table passages as select accession, start, "end", text, '
                f"vector::float[{embedder.dimension}] as vector "
                f"from found order by accession, start"
            )
            db.execute("create table about (key varchar, value varchar)")
            db.executemany("insert into about values (?, ?)", list(about.items()))
        path.replace(out / INDEX_NAME)
    return corpus.height, passages.height


def run(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if args.limit is not None and (out / INDEX_NAME).exists():
        print(
            f"{out} already holds an index, which --limit would replace with a smaller one; "
            "choose another --out",
            file=sys.stderr,
        )
        return 2
    if not Path(args.corpus).is_file():
        print(f"no corpus at {args.corpus}; run `filing-nlp build-corpus` first", file=sys.stderr)
        return 1
    try:
        filings, passages = build_index(
            Path(args.corpus), out, LocalEmbedder(args.device), args.limit
        )
    except (OSError, SchemaError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"{passages} passages of {filings} filings written to {out / INDEX_NAME}")
    return 0

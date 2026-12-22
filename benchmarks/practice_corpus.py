"""Blow a small corpus up to test memory and time before the real training run.

    uv run python benchmarks/practice_corpus.py --corpus small.parquet --out practice.parquet

Every copy's text is repeated until it fills the encoder's window, so each batch is as large as a
batch can get. The copies teach nothing: never read a score from a model trained on them.
"""

import argparse
import math
from pathlib import Path

import polars as pl

from filing_nlp import schemas

# Even at one token a word this is past 512 tokens.
WORDS = 600


def fill(text: str) -> str:
    return " ".join([text] * math.ceil(WORDS / len(text.split())))


def copies(corpus: pl.DataFrame, split: str, count: int, first_number: int) -> pl.DataFrame:
    """`count` filings of this split, going round the originals, each with its own accession."""
    rows = corpus.filter(pl.col("split") == split)
    if rows.is_empty():
        raise SystemExit(f"the corpus has no {split} filings")
    chosen = rows[[i % rows.height for i in range(count)]]
    numbers = range(first_number, first_number + count)
    return chosen.with_columns(
        pl.Series("accession", [f"9999999999-99-{number:06d}" for number in numbers]),
        pl.Series("text", [fill(text) for text in chosen["text"]]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=1000)
    parser.add_argument("--validation", type=int, default=200)
    args = parser.parse_args()

    corpus = schemas.read_corpus(args.corpus)
    made = pl.concat(
        [
            copies(corpus, "train", args.train, 0),
            copies(corpus, "validation", args.validation, args.train),
        ]
    )
    schemas.write_corpus(made, args.out)
    print(f"{made.height} copies written to {args.out}")


if __name__ == "__main__":
    main()

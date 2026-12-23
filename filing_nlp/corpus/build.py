"""The `build-corpus` command: from fetched filings to `corpus.parquet`, without the network."""

import argparse
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path

import polars as pl

from filing_nlp.corpus.clean import clean_html, decode_html
from filing_nlp.corpus.fetch import UNIVERSE_NAME, read_unavailable
from filing_nlp.corpus.filings import list_filings
from filing_nlp.corpus.labels import labels_for
from filing_nlp.corpus.leakage import find_traces
from filing_nlp.corpus.splits import (
    SplitRules,
    assign_splits,
    check_splits,
    load_split_rules,
    remove_copies,
)
from filing_nlp.corpus.universe import load_universe
from filing_nlp.schemas import SPLITS, SchemaError, file_sha256, label_keys, write_corpus
from filing_nlp.sec.cache import CacheError, NotInCache
from filing_nlp.sec.client import Filing, SecClient, SecError

CORPUS_NAME = "corpus.parquet"

# Starting processes takes longer than cleaning a few filings.
PARALLEL_FROM = 1000
BATCH = 2000

_COLUMNS: dict[str, pl.DataType] = {
    "accession": pl.String(),
    "cik": pl.Int64(),
    "company": pl.String(),
    "acceptance_ts": pl.Datetime("us", "UTC"),
    "text": pl.String(),
    "labels": pl.List(pl.String()),
}


@dataclass
class Result:
    corpus: pl.DataFrame
    dropped: Counter[str] = field(default_factory=Counter)
    leaks: dict[str, list[str]] = field(default_factory=dict)
    """What still names the label, by accession. Must be empty."""


def _clean(document: bytes) -> tuple[str, list[str]]:
    text = clean_html(decode_html(document))
    return text, find_traces(text)


def _clean_all(
    documents: Iterable[tuple[Filing, bytes]],
) -> Iterator[tuple[Filing, tuple[str, list[str]]]]:
    pool: ProcessPoolExecutor | None = None
    try:
        # In batches, so that the raw files are never all in memory.
        for batch in batched(documents, BATCH):
            filings, pages = zip(*batch, strict=True)
            if len(batch) >= PARALLEL_FROM:
                pool = pool or ProcessPoolExecutor()
                yield from zip(filings, pool.map(_clean, pages, chunksize=25), strict=True)
            else:
                yield from zip(filings, map(_clean, pages), strict=True)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)


def build_corpus(documents: Iterable[tuple[Filing, bytes]], rules: SplitRules) -> Result:
    dropped: Counter[str] = Counter()
    leaks = {}
    rows = []
    for filing, (text, traces) in _clean_all(documents):
        if not text:
            dropped["no text left"] += 1
            continue
        if traces:
            leaks[filing.accession] = traces
        rows.append(
            {
                "accession": filing.accession,
                "cik": filing.cik,
                "company": filing.company,
                "acceptance_ts": filing.accepted,
                "text": text,
                "labels": labels_for(filing.items),
            }
        )
    corpus, outside = assign_splits(pl.DataFrame(rows, schema=_COLUMNS), rules)
    corpus, copies = remove_copies(corpus)
    dropped.update(outside)
    for split, count in copies.items():
        dropped[f"in {split}, same text as in an earlier split"] = count
    return Result(corpus, dropped, leaks)


def _print_counts(corpus: pl.DataFrame, dropped: Counter[str]) -> None:
    print("\ndropped")
    for reason, count in dropped.most_common():
        print(f"  {reason:<48}{count:>7}")

    def by_split(rows: pl.DataFrame) -> str:
        found = Counter(rows["split"])
        return "".join(f"{found[split]:>12}" for split in SPLITS)

    print(f"\n{'':<20}" + "".join(f"{split:>12}" for split in SPLITS))
    print(f"{'filings':<20}{by_split(corpus)}")
    print(f"{'unseen companies':<20}{by_split(corpus.filter(pl.col('heldout_company')))}")
    for key in label_keys():
        print(f"{key:<20}{by_split(corpus.filter(pl.col('labels').list.contains(key)))}")


def _build(root: Path, out: Path, limit: int | None) -> int:
    rules = load_split_rules()
    companies = load_universe(root / UNIVERSE_NAME)[:limit]
    unavailable = read_unavailable(root)
    dropped: Counter[str] = Counter()
    with SecClient(root, offline=True) as sec:
        listed = list_filings(sec, companies, rules)
        dropped.update(reason for _, reason in listed if reason)
        wanted = [filing for filing, reason in listed if reason is None]
        here = [filing for filing in wanted if filing.accession not in unavailable]
        if len(here) < len(wanted):
            dropped["document not available"] = len(wanted) - len(here)
        print(f"{len(listed)} 8-K filings listed, {len(here)} to clean", flush=True)
        result = build_corpus(((filing, sec.document(filing)) for filing in here), rules)

    _print_counts(result.corpus, dropped + result.dropped)
    print(f"\nleakage check: {len(result.leaks)} hits")
    if result.leaks:
        for accession, traces in list(result.leaks.items())[:20]:
            print(f"{accession}: {traces[:3]}", file=sys.stderr)
        print(f"{CORPUS_NAME} was not written", file=sys.stderr)
        return 1
    check_splits(result.corpus, rules)
    path = out / CORPUS_NAME
    write_corpus(result.corpus, path)
    print(f"{result.corpus.height} filings written to {path}\nsha256 {file_sha256(path)}")
    return 0


def run(args: argparse.Namespace) -> int:
    root = Path(args.fixtures if args.offline else args.data)
    if args.offline and (Path(args.out) / UNIVERSE_NAME).exists():
        print(f"{args.out} holds fetched filings; choose another --out", file=sys.stderr)
        return 2
    if args.limit is not None and (Path(args.out) / CORPUS_NAME).exists():
        print(
            f"{args.out} already holds a corpus, which a build with --limit would replace; "
            "choose another --out",
            file=sys.stderr,
        )
        return 2
    try:
        return _build(root, Path(args.out), args.limit)
    except (FileNotFoundError, NotInCache) as error:
        print(f"{error}\nrun `filing-nlp fetch` until it finishes, then build", file=sys.stderr)
    except (SchemaError, SecError, CacheError) as error:
        print(error, file=sys.stderr)
    return 1

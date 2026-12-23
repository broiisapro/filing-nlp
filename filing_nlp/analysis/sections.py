"""Compare labels with the documents: which labels could a reader of the text have found?

The labels are the items EDGAR lists for a filing. This looks at the headings printed in the
filing itself and sorts every label:

- not in the document: there is no heading for it, so EDGAR's list and the filing disagree
- only a reference: its section says no more than "see Item 1.01"
- not read: its section lies wholly in the middle of a long text, which the model skips
- read: everything else

    python -m filing_nlp.analysis.sections --corpus … --preds … --model-folder … --out reports
"""

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import polars as pl

from filing_nlp import schemas
from filing_nlp.corpus import clean
from filing_nlp.corpus.labels import IGNORED_ITEMS, labels_for
from filing_nlp.eval import ledger
from filing_nlp.eval.files import write_json
from filing_nlp.eval.report import load_all, whole_split
from filing_nlp.sec.client import SecClient

MISSING, REFERENCE, NOT_READ, READ = "not in the document", "only a reference", "not read", "read"
# A section with more words of its own than this says something itself.
_REFERENCE_CHARS = 300
_START_CHARS = 60


def sections(html: str) -> dict[str, str]:
    """The text under each item heading, by item code. Uses the headings `clean` recognises."""
    lines = [
        part
        for line in clean._join_split_headings(clean.html_to_text(html).split("\n"))
        for part in clean._split_glued_headings(line)
    ]
    found: dict[str, list[str]] = {}
    current: list[str] = []
    for line in lines:
        heading = clean._heading(line)
        if heading:
            current = [re.sub(r"\s", "", code) for code in clean._number.findall(heading.group())]
            for code in current:
                found.setdefault(code, [])
            line = clean._after_title(line[heading.end() :])
        elif clean._SIGNED.search(line):
            current = []
        elif current and not any(found[code] for code in current):
            line = clean._after_title(line)
        if line.strip():
            for code in current:
                found[code].append(line.strip())
    return {code: "\n".join(text) for code, text in found.items()}


def _only_reference(code: str, text: str) -> bool:
    named = {re.sub(r"\s", "", number) for number in clean._number.findall(text)}
    return len(text) < _REFERENCE_CHARS and bool(named - {code} - IGNORED_ITEMS)


def place(label: str, found: Mapping[str, str], text: str, unread: tuple[int, int] | None) -> str:
    """Where the evidence for one label of a filing is. `text` is the cleaned text models get."""
    own = {code: body for code, body in found.items() if labels_for([code]) == [label]}
    if not own:
        return MISSING
    if all(_only_reference(code, body) for code, body in own.items()):
        return REFERENCE
    if unread is None:
        return READ
    for body in own.values():
        words = clean.clean_text(body)
        start = text.find(words[:_START_CHARS]) if words else -1
        # A section that can't be found again counts as read, so "not read" is a lower bound.
        if start == -1 or start < unread[0] or start + len(words) > unread[1]:
            return READ
    return NOT_READ


def unread_parts(
    texts: Iterable[str], tokenizer: Any, max_tokens: int, tail_tokens: int
) -> list[tuple[int, int] | None]:
    """The characters between the start and the end that a model keeps of each long text."""
    room = max_tokens - tokenizer.num_special_tokens_to_add()
    parts: list[tuple[int, int] | None] = []
    for text in texts:
        spans = tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )["offset_mapping"]
        fits = len(spans) <= room
        parts.append(None if fits else (spans[room - tail_tokens - 1][1], spans[-tail_tokens][0]))
    return parts


def _count(places: Iterable[str], missed: Iterable[bool]) -> dict[str, dict[str, int]]:
    pairs = Counter(zip(places, missed, strict=True))
    return {
        name: {"labels": pairs[name, True] + pairs[name, False], "missed": pairs[name, True]}
        for name in (MISSING, REFERENCE, NOT_READ, READ)
        if pairs[name, True] + pairs[name, False]
    }


def check(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    corpus = schemas.read_corpus(args.corpus)
    rows = corpus.filter(pl.col("split") == args.split)
    corpus_hash = schemas.file_sha256(args.corpus)
    candidates = [c for c in load_all(args.models, corpus, args.preds, args.split).values() if c]
    run = whole_split(args.split, rows["accession"], corpus_hash)
    for candidate in candidates:
        if run.counts_as_test and not ledger.was_scored(
            candidate.name, candidate.version, corpus_hash, rows.height
        ):
            print(f"{candidate.name} has not been scored yet, run eval first", file=sys.stderr)
            return 1

    wanted = set(rows["accession"])
    found: dict[str, dict[str, str]] = {}
    listed: dict[str, tuple[str, ...]] = {}
    with SecClient(args.corpus.parent, offline=True) as sec:
        for cik in rows["cik"].unique().sort():
            for filing in sec.filings(cik, since=rows["acceptance_ts"].min()):  # type: ignore[arg-type]
                if filing.accession in wanted:
                    found[filing.accession] = sections(clean.decode_html(sec.document(filing)))
                    listed[filing.accession] = filing.items

    setup = json.loads((args.model_folder / "training.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.model_folder)
    text = dict(zip(rows["accession"], rows["text"], strict=True))
    unread = dict(
        zip(
            text,
            unread_parts(text.values(), tokenizer, setup["max_tokens"], setup["tail_tokens"]),
            strict=True,
        )
    )

    keys = schemas.label_keys()
    models: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        cut = unread if candidate.name == args.cut_model else {}
        accessions, truth = candidate.rows.accessions, candidate.rows.truth
        places, missed = [], []
        for row, column in zip(*truth.nonzero(), strict=True):
            name = accessions[row]
            places.append(place(keys[column], found[name], text[name], cut.get(name)))
            missed.append(not candidate.decided[row, column])
        models[candidate.name] = {
            "model_version": candidate.version,
            "labels": _count(places, missed),
        }

    labels = dict(zip(rows["accession"], rows["labels"], strict=True))
    differ = [
        {
            "accession": name,
            "on_edgar": sorted(listed[name]),
            "in_the_document": sorted(found[name]),
        }
        for name in sorted(text)
        if labels_for(found[name]) != sorted(labels[name])
    ]
    report = {
        "split": args.split,
        "corpus_sha256": corpus_hash,
        "filings": len(text),
        "filings_with_an_unread_part": sum(part is not None for part in unread.values()),
        "filings_where_edgar_and_the_document_differ": differ,
        "models": models,
    }
    out = Path(args.out) / f"label-checks{run.suffix}.json"
    write_json(report, out)
    print(f"{len(differ)} of {len(text)} filings: EDGAR and the document differ. {out}")
    for name, model in models.items():
        for where, count in model["labels"].items():
            share = count["missed"] / count["labels"]
            print(f"{name}: {where}: {count['missed']} of {count['labels']} missed, {share:.1%}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m filing_nlp.analysis.sections")
    parser.add_argument("--corpus", type=Path, required=True, help="next to the raw documents")
    parser.add_argument("--preds", type=Path, required=True)
    parser.add_argument("--models", type=lambda names: names.split(","), default=["ft"])
    parser.add_argument("--model-folder", type=Path, required=True, help="of the encoder")
    parser.add_argument("--cut-model", default="ft", help="the model that skips the middle")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path, default=Path("reports"))
    return check(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())

"""Compare versions of the encoder filing by filing, apart for the long ones.

The first model is the main one, which reads the start and the end of a long filing. For every
other model this counts the filings that get different labels from it. For all of them it counts
missed and wrongly added labels, once on the filings the main model can read whole and once on
those it can't.

    python -m filing_nlp.analysis.versions --corpus … --preds … --model-folder … \
        --models ft,ft-onnx,ft-chunk --out reports/variants

It reads finished predictions and records no run on the test split. Models that `eval` has not
scored there yet are refused.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from filing_nlp import schemas
from filing_nlp.analysis.sections import unread_parts
from filing_nlp.eval import ledger, metrics
from filing_nlp.eval.candidates import Candidate
from filing_nlp.eval.comparison import table
from filing_nlp.eval.files import write_json
from filing_nlp.eval.report import load_all, whole_split

GROUPS = {"long": "too long for the main model to read whole", "short": "read whole"}


def mistakes(candidate: Candidate, chosen: NDArray[np.bool_]) -> dict[str, Any]:
    truth, decided = candidate.rows.truth[chosen], candidate.decided[chosen]
    scores = metrics.score(truth, decided, schemas.label_keys())
    added = (decided & ~truth).sum(axis=0)
    return {
        "missed": int((truth & ~decided).sum()),
        "added": int(added.sum()),
        "added_per_label": dict(zip(schemas.label_keys(), added.tolist(), strict=True)),
        "micro_f1": scores.micro_f1,
        "macro_f1": scores.macro_f1,
    }


def compare(candidates: list[Candidate], long: NDArray[np.bool_]) -> dict[str, Any]:
    """`long` says for each filing whether the first model has to skip part of it."""
    main = candidates[0]
    groups = {name: chosen for name, chosen in (("long", long), ("short", ~long)) if chosen.any()}
    return {
        "filings": len(long),
        "against": {
            "model": main.name,
            "filings_with_other_labels": {
                other.name: int((other.decided != main.decided).any(axis=1).sum())
                for other in candidates[1:]
            },
            "short_filings_with_other_probabilities": {
                other.name: int((other.rows.probs != main.rows.probs)[~long].any(axis=1).sum())
                for other in candidates[1:]
            },
        },
        **{
            name: {
                "filings": int(chosen.sum()),
                "models": {candidate.name: mistakes(candidate, chosen) for candidate in candidates},
            }
            for name, chosen in groups.items()
        },
    }


def render(report: dict[str, Any]) -> str:
    main, lines = report["against"]["model"], []
    for name, count in report["against"]["filings_with_other_labels"].items():
        changed = report["against"]["short_filings_with_other_probabilities"][name]
        lines += [
            f"{name}: {count:,} of {report['filings']:,} filings get other labels than from "
            f"{main}. Of the filings {main} reads whole, {changed:,} get other probabilities.",
            "",
        ]
    for group, meaning in GROUPS.items():
        if group not in report:
            continue
        models = report[group]["models"]
        lines += [f"{report[group]['filings']:,} filings {meaning}:", ""]
        lines += table(
            ["", *models],
            [
                ["Labels missed", *(f"{model['missed']:,}" for model in models.values())],
                ["Wrong labels added", *(f"{model['added']:,}" for model in models.values())],
                ["Micro F1", *(f"{model['micro_f1']:.3f}" for model in models.values())],
                ["Macro F1", *(f"{model['macro_f1']:.3f}" for model in models.values())],
            ],
        )
    return "\n".join(lines)


def check(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    corpus = schemas.read_corpus(args.corpus)
    rows = corpus.filter(pl.col("split") == args.split)
    corpus_hash = schemas.file_sha256(args.corpus)
    loaded = load_all(args.models, corpus, args.preds, args.split)
    candidates = [candidate for candidate in loaded.values() if candidate]
    if len(candidates) < len(args.models):
        return 1
    run = whole_split(args.split, rows["accession"], corpus_hash)
    if run.counts_as_test:
        for candidate in candidates:
            if not ledger.was_scored(candidate.name, candidate.version, corpus_hash, rows.height):
                print(f"{candidate.name} has not been scored yet, run eval first", file=sys.stderr)
                return 1

    setup = json.loads((args.model_folder / "training.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.model_folder)
    text = dict(zip(rows["accession"], rows["text"], strict=True))
    texts = [text[accession] for accession in candidates[0].rows.accessions]
    unread = unread_parts(texts, tokenizer, setup["max_tokens"], setup["tail_tokens"])
    report = {
        "split": args.split,
        "corpus_sha256": corpus_hash,
        "versions": {candidate.name: candidate.version for candidate in candidates},
        **compare(candidates, np.array([part is not None for part in unread])),
    }
    out = args.out / f"long-filings{run.suffix}.json"
    write_json(report, out)
    print(render(report))
    print(f"written to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m filing_nlp.analysis.versions")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--preds", type=Path, required=True)
    parser.add_argument(
        "--models", type=lambda names: names.split(","), required=True, help="the main one first"
    )
    parser.add_argument("--model-folder", type=Path, required=True, help="of the main model")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path, default=Path("reports/variants"))
    return check(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())

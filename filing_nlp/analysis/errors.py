"""`filing-nlp errors`: a model's most confident mistakes, and the labels it confuses.

A mistake is one label of one filing: a label the model added, or one it missed.
"""

import argparse
import hashlib
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from filing_nlp import schemas
from filing_nlp.eval import ledger, metrics
from filing_nlp.eval.candidates import Candidate
from filing_nlp.eval.files import write_json, write_text
from filing_nlp.eval.report import Run, load_all, names_problem

TOP = 50
SNIPPET_CHARS = 300
PAIRS_SHOWN = 15


def confidence(
    probs: NDArray[np.float64], thresholds: NDArray[np.float64], decided: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """How far each probability is from its threshold, from 0 (at it) to 1 (as far as possible).

    Thresholds differ a lot between labels. With a threshold of 0.1, a label missed at 0.09
    was nearly given, and 1 - 0.09 would make that look like a very sure mistake.
    """
    distance = np.where(decided, probs - thresholds, thresholds - probs)
    room = np.where(decided, 1 - thresholds, thresholds)
    return np.divide(distance, room, out=np.ones_like(probs), where=room > 0)


def _shuffled(accession: str, key: str) -> str:
    """A fixed random order for mistakes that are equally confident."""
    return hashlib.sha256(f"{accession} {key}".encode()).hexdigest()


def _snippet(text: str) -> str:
    line = " ".join(text.split())
    return line if len(line) <= SNIPPET_CHARS else line[:SNIPPET_CHARS].rstrip() + "…"


def _names(row: NDArray[np.bool_]) -> list[str]:
    return [key for key, yes in zip(schemas.label_keys(), row, strict=True) if yes]


def _mistakes(
    candidate: Candidate, wrong: NDArray[np.bool_], corpus: pl.DataFrame, limit: int
) -> list[dict[str, Any]]:
    keys, rows, decided = schemas.label_keys(), candidate.rows, candidate.decided
    thresholds = np.array([candidate.thresholds[key] for key in keys])
    sure = confidence(rows.probs, thresholds, decided)
    places = sorted(
        zip(*np.nonzero(wrong), strict=True),
        key=lambda at: (-sure[at], _shuffled(rows.accessions[at[0]], keys[at[1]])),
    )
    filings = {
        row["accession"]: row
        for row in corpus.select("accession", "cik", "company", "text").iter_rows(named=True)
    }
    listed = []
    for row, column in places[:limit]:
        accession = rows.accessions[row]
        filing = filings[accession]
        listed.append(
            {
                "accession": accession,
                "company": filing["company"],
                "url": "https://www.sec.gov/Archives/edgar/data/"
                f"{filing['cik']}/{accession.replace('-', '')}/",
                "unseen_company": bool(rows.heldout_company[row]),
                "label": keys[column],
                "kind": "added" if decided[row, column] else "missed",
                "confidence": round(float(sure[row, column]), 4),
                "probability": float(rows.probs[row, column]),
                "threshold": float(thresholds[column]),
                "actual": _names(rows.truth[row]),
                "predicted": _names(decided[row]),
                "snippet": _snippet(filing["text"]),
            }
        )
    return listed


def error_report(
    candidate: Candidate, corpus: pl.DataFrame, run: Run, limit: int
) -> dict[str, Any]:
    """Abstentions are only counted. The model gave no answer, so it wasn't sure of one."""
    keys, rows, decided = schemas.label_keys(), candidate.rows, candidate.decided
    answered = ~rows.abstained[:, np.newaxis]
    found = rows.truth & decided
    missed = rows.truth & ~decided & answered
    added = ~rows.truth & decided
    wrong = missed | added
    # For each missed label, the labels added to the same filing.
    instead = missed.T.astype(np.int64) @ added.astype(np.int64)
    nothing = missed[~added.any(axis=1)].sum(axis=0)
    pairs: list[dict[str, Any]] = [
        {"actual": keys[i], "predicted": keys[j], "filings": int(instead[i, j])}
        for i, j in zip(*np.nonzero(instead), strict=True)
    ]
    return {
        "model": candidate.name,
        "model_version": candidate.version,
        "split": run.split,
        "practice": run.practice,
        "corpus_sha256": run.corpus_sha256,
        "yes_or_no": candidate.yes_or_no,
        "filings": len(rows.accessions),
        "abstained": int(rows.abstained.sum()),
        "filings_with_a_mistake": int(wrong.any(axis=1).sum()),
        "mistakes_in_all": int(wrong.sum()),
        "mistakes": _mistakes(candidate, wrong, corpus, limit),
        "confused": sorted(pairs, key=lambda pair: -pair["filings"]),
        "labels": {
            key: {
                "filings": int(rows.truth[:, i].sum()),
                "found": int(found[:, i].sum()),
                "missed": int(missed[:, i].sum()),
                "missed_with_nothing_instead": int(nothing[i]),
                "added": int(added[:, i].sum()),
                "taken_for": {keys[j]: int(n) for j, n in enumerate(instead[i]) if n},
            }
            for i, key in enumerate(keys)
        },
    }


def _plain(text: str) -> str:
    """Filing text as Markdown that shows it unchanged."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"([\\`*_\[\]#|~])", r"\\\1", text)


def _matrix(labels: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Confusion counts, labels with the most filings first."""
    order = sorted(labels, key=lambda key: -labels[key]["filings"])
    header = ["Actual label", "Filings", "Found", "Nothing instead", *(f"`{key}`" for key in order)]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for key in order:
        label = labels[key]
        cells = [f"`{key}`", label["filings"], label["found"], label["missed_with_nothing_instead"]]
        cells += ["" if other == key else label["taken_for"].get(other, 0) for other in order]
        lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    return [*lines, ""]


def _listing(mistakes: Sequence[Mapping[str, Any]], names: Mapping[str, str]) -> list[str]:
    lines = []
    for number, mistake in enumerate(mistakes, 1):
        given = ", ".join(f"`{key}`" for key in mistake["predicted"]) or "none"
        unseen = ", unseen company" if mistake["unseen_company"] else ""
        lines += [
            f"{number}. **{mistake['kind'].capitalize()} `{mistake['label']}`** "
            f"({names[mistake['label']]}), confidence {mistake['confidence']:.2f}: probability "
            f"{mistake['probability']:.3f}, threshold {mistake['threshold']:.3f}  ",
            f"   {_plain(mistake['company'])}, [{mistake['accession']}]({mistake['url']}){unseen}. "
            f"Actual: {', '.join(f'`{key}`' for key in mistake['actual'])}. Predicted: {given}.",
            "",
            f"   > {_plain(mistake['snippet'])}",
            "",
        ]
    return lines


def render(report: Mapping[str, Any]) -> str:
    names = {label.key: label.short_name for label in schemas.load_labels()}
    lines = [f"# Mistakes of {report['model']} on the {report['split']} split", ""]
    if report["practice"]:
        lines += ["**Practice run** on the few filings kept with the code for tests.", ""]
    lines += [
        f"Version `{report['model_version']}`. {report['filings_with_a_mistake']} of "
        f"{report['filings']} filings have at least one wrong label, "
        f"{report['mistakes_in_all']} wrong labels in all. "
        f"{report['abstained']} filings got no usable answer and are not counted here.",
        "",
        "## Labels that get confused",
        "",
        "Each row is a label that filings have. The label columns count the filings where it was "
        "missed and that other label was wrongly given. A filing with two wrongly given labels "
        "counts in both columns.",
        "",
        *_matrix(report["labels"]),
    ]
    if report["confused"]:
        lines += ["Most often:", ""]
        lines += [
            f"- `{pair['actual']}` ({names[pair['actual']]}) taken for `{pair['predicted']}` "
            f"({names[pair['predicted']]}): {pair['filings']}"
            for pair in report["confused"][:PAIRS_SHOWN]
        ]
        lines.append("")
    lines += [f"## The {len(report['mistakes'])} most confident mistakes", ""]
    if report["yes_or_no"]:
        lines += [
            "This model only answers yes or no, so all its mistakes are equally confident. "
            "These are a fixed random pick.",
            "",
        ]
    else:
        lines += [
            "Confidence is how far the probability is on the wrong side of the label's threshold: "
            "0 is right at it, 1 is as far as possible.",
            "",
        ]
    return "\n".join([*lines, *_listing(report["mistakes"], names)])


def _analyse(args: argparse.Namespace) -> int:
    corpus = schemas.read_corpus(args.corpus)
    loaded = load_all(args.models, corpus, args.preds, args.split)
    candidates = [candidate for candidate in loaded.values() if candidate is not None]
    if not candidates:
        print("errors failed: none of these models has predictions", file=sys.stderr)
        return 1
    run = Run(
        split=args.split,
        practice=ledger.is_practice(candidates[0].rows.accessions),
        limit=None,
        corpus_sha256=schemas.file_sha256(args.corpus),
        seed=metrics.BOOTSTRAP_SEED,
    )
    for candidate in candidates:
        # Mistakes on the test filings give the score away, so the scoring must be on record.
        if run.counts_as_test and not ledger.was_scored(
            candidate.name, candidate.version, run.corpus_sha256, len(candidate.rows.accessions)
        ):
            print(
                f"errors failed: {candidate.name} ({candidate.version}) has not been scored on "
                "all of these test filings. Run filing-nlp eval first, which records it.",
                file=sys.stderr,
            )
            return 1
    out = Path(args.out)
    for candidate in candidates:
        report = error_report(candidate, corpus, run, args.limit or TOP)
        name = f"errors-{candidate.name}{run.suffix}"
        write_json(report, out / f"{name}.json")
        write_text(render(report), out / f"{name}.md")
        print(f"{candidate.name}: {report['mistakes_in_all']} mistakes, {out / f'{name}.md'}")
    return 0


def run(args: argparse.Namespace) -> int:
    if problem := names_problem(args.models):
        print(f"errors: {problem}", file=sys.stderr)
        return 2
    try:
        return _analyse(args)
    except (OSError, ValueError, pl.exceptions.PolarsError) as error:
        print(f"errors failed: {error}", file=sys.stderr)
        return 1

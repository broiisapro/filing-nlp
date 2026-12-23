"""`filing-nlp ask-eval`: does the search find the filings that answer a question?

Each line of the questions file has a question, the accession numbers of all filings that
answer it, and whether the question names the company, which makes it easier. The questions
were written from the filings, in other words than theirs, before any search was run.

No LLM is asked. The search hands `ask` its passages, so what isn't found here can't be quoted.
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl

from filing_nlp import schemas
from filing_nlp.eval import ledger
from filing_nlp.eval.comparison import table, with_interval
from filing_nlp.eval.files import write_json, write_text
from filing_nlp.eval.metrics import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    Interval,
    interval,
    sample_weights,
)
from filing_nlp.index.embed import LocalEmbedder
from filing_nlp.index.search import Hit, Index, IndexProblem

FOUND_IN = 5


class QuestionError(ValueError):
    """The questions cannot be used with this corpus."""


@dataclass(frozen=True)
class Question:
    question: str
    names_company: bool
    accessions: tuple[str, ...]


@dataclass(frozen=True)
class Outcome:
    question: str
    names_company: bool
    expected: tuple[str, ...]
    found: tuple[str, ...]
    """The filings the search gave, best first."""

    @property
    def recall(self) -> float:
        """The share of the expected filings among those found."""
        return len(set(self.expected) & set(self.found)) / len(self.expected)


def read_questions(path: Path | str) -> list[Question]:
    questions = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        try:
            found = json.loads(line)
            question = Question(
                found["question"], found["names_company"], tuple(found["accessions"])
            )
        except (ValueError, TypeError, KeyError) as error:
            raise QuestionError(f"{path}, line {number}: not a question: {error}") from error
        if not question.question or not question.accessions:
            raise QuestionError(f"{path}, line {number}: no question or no filings")
        if len(set(question.accessions)) < len(question.accessions):
            raise QuestionError(f"{path}, line {number}: a filing is listed twice")
        questions.append(question)
    if not questions:
        raise QuestionError(f"{path} has no questions")
    if len({question.question for question in questions}) < len(questions):
        raise QuestionError(f"{path} has the same question twice")
    return questions


def check_quotes(hits: Sequence[Hit], texts: Mapping[str, str]) -> None:
    """Every passage must be found word for word where the index says it is."""
    for hit in hits:
        if texts[hit.accession][hit.start : hit.end] != hit.text:
            raise QuestionError(f"a passage of {hit.accession} is not in the filing's text")


def mean_recall(outcomes: Sequence[Outcome], seed: int) -> Interval:
    """The average over questions, with an interval from resampling the questions."""
    recalls = np.array([outcome.recall for outcome in outcomes], dtype=np.float64)
    sampled = sample_weights(len(recalls), BOOTSTRAP_SAMPLES, seed) @ recalls / len(recalls)
    return interval(np.array([recalls.mean()]), sampled)


def _groups(outcomes: Sequence[Outcome]) -> dict[str, list[Outcome]]:
    return {
        "all": list(outcomes),
        "company_named": [outcome for outcome in outcomes if outcome.names_company],
        "company_not_named": [outcome for outcome in outcomes if not outcome.names_company],
    }


def _never_wrong(titles: Mapping[str, str], groups: Mapping[str, Any]) -> list[str]:
    """Redrawing right answers never gives a wrong one, so such an interval has no width."""
    lines = []
    for group, scores in groups.items():
        if scores and scores["recall_at_5"]["low"] == 1:
            number = scores["questions"]
            # At this share of wrong answers, seeing none has a chance of 2.5%.
            share = 1 - 0.025 ** (1 / number)
            lines += [
                f"{titles[group]}: with {number} questions, up to {share:.0%} of such questions "
                "could still go wrong. The interval can't show that, because none did here.",
                "",
            ]
    return lines


def render(report: Mapping[str, Any]) -> str:
    titles = {
        "all": "All questions",
        "company_named": "Company named in the question",
        "company_not_named": "Company not named",
    }
    rows = [
        [titles[group], str(scores["questions"]), with_interval(scores["recall_at_5"])]
        for group, scores in report["groups"].items()
        if scores
    ]
    missed = [
        [outcome["question"], ", ".join(outcome["expected"])]
        for outcome in report["outcomes"]
        if not set(outcome["expected"]) & set(outcome["found"])
    ]
    # The middle part of an accession number is the year.
    years = {name[11:13] for outcome in report["outcomes"] for name in outcome["expected"]}
    lines = ["# Search: are the right filings found?", ""]
    if report["limit"]:
        lines += [f"**Not a full run.** Only the first {report['limit']} questions.", ""]
    lines += table(["Questions", "Number", "Recall@5"], rows)
    lines += [
        "Recall@5 is the share of the expected filings among the first five found, averaged over "
        "the questions. Ranges in brackets are 95% intervals from "
        f"{report['bootstrap']['samples']:,} random redraws of the questions.",
        "",
        f"The expected filings are from 20{min(years)} to 20{max(years)}. Every passage found was "
        "checked: it is in its filing word for word.",
        "",
        *_never_wrong(titles, report["groups"]),
        "Every question has an answer in these filings. What the search does when there is none "
        "is not measured.",
        "",
    ]
    if missed:
        lines += ["## Not found", "", *table(["Question", "Expected"], missed)]
    lines += [
        f"{report['filings']:,} filings searched, corpus `{report['corpus_sha256'][:12]}`, model "
        f"`{report['model']}`, code `{(report['commit'] or 'unknown')[:12]}`"
        f"{' with uncommitted changes' if report['uncommitted_changes'] else ''}, "
        f"{report['time']}.",
        "",
    ]
    return "\n".join(lines)


def _evaluate(args: argparse.Namespace) -> None:
    questions = read_questions(args.questions)
    limit = args.limit if args.limit and args.limit < len(questions) else None
    questions = questions[:limit]
    corpus = schemas.read_corpus(args.corpus)
    texts = dict(corpus.select("accession", "text").iter_rows())
    unknown = {name for question in questions for name in question.accessions} - set(texts)
    if unknown:
        raise QuestionError(f"{len(unknown)} expected filings are not in {args.corpus}")
    sha256 = schemas.file_sha256(args.corpus)

    outcomes = []
    with Index(Path(args.index), LocalEmbedder(args.device)) as index:
        if index.corpus_sha256 != sha256:
            raise QuestionError(f"the index was not made from {args.corpus}; build it again")
        for question in questions:
            hits = index.search(question.question, FOUND_IN, one_per_filing=True)
            check_quotes(hits, texts)
            found = tuple(hit.accession for hit in hits)
            outcomes.append(
                Outcome(question.question, question.names_company, question.accessions, found)
            )
        model, revision = index.model, index.revision

    seed = BOOTSTRAP_SEED if args.seed is None else args.seed
    commit, changed = ledger.current_commit()
    report: dict[str, Any] = {
        "groups": {
            group: {"questions": len(some), "recall_at_5": asdict(mean_recall(some, seed))}
            if some
            else None
            for group, some in _groups(outcomes).items()
        },
        "limit": limit,
        "filings": len(texts),
        "corpus_sha256": sha256,
        "questions_sha256": schemas.file_sha256(args.questions),
        "model": model,
        "revision": revision,
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "uncommitted_changes": changed,
        "bootstrap": {"samples": BOOTSTRAP_SAMPLES, "seed": seed, "level": 0.95},
        "outcomes": [{**asdict(outcome), "recall": outcome.recall} for outcome in outcomes],
    }
    suffix = f"-first-{limit}" if limit else ""
    out = Path(args.out)
    write_json(report, out / f"search{suffix}.json")
    write_text(render(report), out / f"search{suffix}.md")
    print(
        f"recall@5 {with_interval(report['groups']['all']['recall_at_5'])} on "
        f"{len(outcomes)} questions, {out / f'search{suffix}.md'}"
    )
    print("quotes: every passage found is in its filing word for word")


def run(args: argparse.Namespace) -> int:
    if args.mode == "live":
        print("ask-eval scores the search and asks no LLM: leave --mode out", file=sys.stderr)
        return 2
    try:
        _evaluate(args)
    except (OSError, ValueError, IndexProblem, duckdb.Error, pl.exceptions.PolarsError) as error:
        print(f"ask-eval failed: {error}", file=sys.stderr)
        return 1
    return 0

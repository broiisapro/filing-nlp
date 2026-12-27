"""`filing-nlp eval --task guidance`: score models on the listed test releases.

The labels to score by were made by a language model, or by a person with `label-tool`. The
file says which, and so does every report: a score is agreement with whoever gave the labels.

Each model's file, `<preds>/<name>.parquet`, has one row per release with the columns in
`COLUMNS`. A null label means the model gave no usable answer, which counts as wrong. Two
baselines need no such file: `most-common` and `keyword-rule`.

Made-up answers, from a mock run or from a model trained on made-up labels, are refused: they
are not results, so they get no row, no report and no line in the record of test runs.
"""

import argparse
import json
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from filing_nlp import schemas
from filing_nlp.eval import keyword_rule, ledger, metrics
from filing_nlp.eval.agreement import NO_ANSWER, agreement
from filing_nlp.eval.candidates import CandidateError, predictions_path
from filing_nlp.eval.comparison import table, with_interval
from filing_nlp.eval.files import write_json, write_text
from filing_nlp.labeling import release_list
from filing_nlp.labeling.guidance import LABELS
from filing_nlp.labeling.model_labels import (
    FILE_NAME,
    LANGUAGE_MODEL,
    ModelLabel,
    read_model_labels,
)

COLUMNS = ("accession", "model", "model_version", "split", "label")
NOT_DEFINED = "not defined"
MOST_COMMON, KEYWORD_RULE = "most-common", "keyword-rule"
UNREADABLE = "no readable answer"
# How `predict-llm` starts the version of answers that no model wrote.
MADE_UP_VERSIONS = ("llm-mock-", "llm-made-up-")
# What `predict` puts in the name of a model that learned from made-up labels.
MADE_UP_NAME = "made-up"
FEW = 30  # with fewer releases of a label, the page warns about its F1
MADE_BY_A_MODEL = (
    "**A language model made these labels, not a person.** Every score below is agreement with "
    "a language model's labels. It doesn't show how often a person would agree."
)


@dataclass(frozen=True)
class Labels:
    name: str
    version: str
    answers: list[str | None]


@dataclass(frozen=True)
class Given:
    """The labels to score by."""

    accessions: list[str]
    labels: list[str]
    drawn: int
    sha256: str
    labelled_by: str
    made: list[ModelLabel]  # how they came about, if a language model made them

    @property
    def practice(self) -> bool:
        return ledger.is_practice(self.accessions)

    @property
    def suffix(self) -> str:
        """Only a run on every listed release gets the plain file names."""
        parts = ["practice"] if self.practice else []
        parts += [f"first-{len(self.labels)}"] if len(self.labels) < self.drawn else []
        return "".join(f"-{part}" for part in parts)


def _labelled_by(path: Path) -> str:
    with path.open(encoding="utf-8") as file:
        first = file.readline()
    try:
        return str(json.loads(first)["labelled_by"]) if first else release_list.PERSON
    except (ValueError, TypeError, KeyError) as error:
        raise release_list.SampleError(f"{path} does not say who gave the labels") from error


def read_given(path: Path, limit: int | None) -> Given:
    """The labels in the order of the list. At most the first `limit`."""
    labelled_by = _labelled_by(path)
    made: list[ModelLabel] = []
    if labelled_by == LANGUAGE_MODEL:
        sample = release_list.read_sample(release_list.sample_path(path))
        made = read_model_labels(sample, path)
        labels = {entry.accession: entry.label for entry in made}
    else:
        sample, answers = release_list.load(path)
        labels = {accession: answer.label for accession, answer in answers.items()}
    done = [accession for accession in sample.accessions if accession in labels][:limit]
    if not done:
        raise release_list.SampleError(f"{path} has no answers yet")
    if done != sample.accessions[: len(done)]:
        raise release_list.SampleError(f"{path} has a gap: go through the releases in order")
    return Given(
        accessions=done,
        labels=[labels[accession] for accession in done],
        drawn=len(sample.accessions),
        sha256=schemas.file_sha256(path),
        labelled_by=labelled_by,
        made=made[:limit],
    )


def most_common(given: Given) -> Labels:
    """The label given most often, for every release: the best that one fixed answer can do."""
    best = max(LABELS, key=given.labels.count)
    return Labels(MOST_COMMON, f"always-{best}", [best] * len(given.labels))


def by_keywords(accessions: list[str]) -> Labels:
    """The committed answers of the keyword rule."""
    path = keyword_rule.ANSWERS
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    said = {line["accession"]: line["label"] for line in lines}
    if {line["rule"] for line in lines} != {keyword_rule.RULE}:
        raise CandidateError(f"{path} comes from another version of the rule")
    if missing := [accession for accession in accessions if accession not in said]:
        raise CandidateError(f"{path}: {len(missing)} releases have no row, such as {missing[0]}")
    return Labels(KEYWORD_RULE, f"rule-{keyword_rule.RULE}", [said[name] for name in accessions])


def passes(made: list[ModelLabel], seed: int) -> dict[str, Any]:
    """How far the two passes agree with each other, and what the third reading did."""
    first = [entry.first_label or UNREADABLE for entry in made]
    second = [entry.second_label or UNREADABLE for entry in made]
    found = asdict(agreement(first, second, (*LABELS, UNREADABLE), seed=seed))
    settled = [entry for entry in made if entry.settled]
    return {
        "releases": len(made),
        "same_label": found["accuracy"],
        "kappa": found["kappa"],
        "unreadable": {"first": first.count(UNREADABLE), "second": second.count(UNREADABLE)},
        "settled": len(settled),
        "settled_as": {
            "first": sum(entry.label == entry.first_label for entry in settled),
            "second": sum(entry.label == entry.second_label for entry in settled),
            "neither": sum(
                entry.label not in (entry.first_label, entry.second_label) for entry in settled
            ),
        },
        "table": {
            row: {column: count for column, count in counts.items() if column != NO_ANSWER}
            for row, counts in found["table"].items()
        },
    }


def load_labels(name: str, folder: Path | str, accessions: list[str]) -> Labels | None:
    """What a model said about these releases, or None if it has no file yet.

    The file may have more releases than these, but none of these may be missing.
    """
    path = predictions_path(folder, name)
    if not path.is_file():
        return None
    df = pl.read_parquet(path)
    if set(df.columns) != set(COLUMNS):
        raise CandidateError(f"{path}: expected the columns {', '.join(COLUMNS)}")
    if any(df[column].null_count() for column in COLUMNS if column != "label"):
        raise CandidateError(f"{path}: only a label may be missing")
    if df["accession"].is_duplicated().any():
        raise CandidateError(f"{path}: a release is listed more than once")
    if set(df["model"]) != {name}:
        raise CandidateError(f"{path} does not hold predictions of {name!r} only")
    if df["model_version"].n_unique() != 1:
        raise CandidateError(f"{path}: more than one model version")
    if unknown := set(df["label"].drop_nulls()) - set(LABELS):
        raise CandidateError(f"{path}: unknown labels {sorted(map(str, unknown))}")
    said = dict(df.select("accession", "label").iter_rows())
    if missing := [accession for accession in accessions if accession not in said]:
        raise CandidateError(f"{name}: {len(missing)} releases have no row, such as {missing[0]}")
    return Labels(name, df["model_version"][0], [said[accession] for accession in accessions])


def refuse_made_up(model: Labels) -> None:
    """Made-up answers are never scored."""
    if model.version.startswith(MADE_UP_VERSIONS) or MADE_UP_NAME in model.name:
        raise CandidateError(
            f"the answers of {model.name} are made up (version {model.version}), "
            "so they are not scored"
        )


def _report(model: Labels, given: Given, seed: int) -> dict[str, Any]:
    commit, changed = ledger.current_commit()
    return {
        "task": "guidance",
        "model": model.name,
        "model_version": model.version,
        "releases": len(given.labels),
        "drawn": given.drawn,
        "practice": given.practice,
        "labelled_by": given.labelled_by,
        "labels_sha256": given.sha256,
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "uncommitted_changes": changed,
        "test_runs": None if given.practice else ledger.runs(model.name)[0],
        "bootstrap": {"samples": metrics.BOOTSTRAP_SAMPLES, "seed": seed, "level": 0.95},
        "abstained": model.answers.count(None),
        **asdict(agreement(given.labels, model.answers, tuple(LABELS), seed=seed)),
    }


def _how_made(made: Mapping[str, Any]) -> list[str]:
    """The section on the labels themselves."""
    releases, settled, taken = made["releases"], made["settled"], made["settled_as"]
    kappa = with_interval(made["kappa"]) if made["kappa"] else NOT_DEFINED
    unread = made["unreadable"]
    columns = [name for name in (*LABELS, UNREADABLE) if name in LABELS or any(unread.values())]
    return [
        "## How the labels were made",
        "",
        "Two language models each labelled every release, neither seeing the other's answer. "
        "Where they differed, the first of them read the release again with both answers and "
        "settled it.",
        "",
        f"- The two passes gave the same label for {releases - settled} of {releases} releases "
        f"({1 - settled / releases:.1%}). Cohen's kappa between them is {kappa}.",
        f"- {settled} releases were settled: {taken['first']} as the first pass had it, "
        f"{taken['second']} as the second had it, {taken['neither']} as neither. The model that "
        "settled them is the one of the first pass, so it was judging its own answers.",
        "- Both models come from the same maker and can make the same mistakes. High agreement "
        "doesn't show that the labels are right. No person has checked them.",
        "",
        "Rows are the first pass, columns the second.",
        "",
        *table(
            ["First pass", *columns],
            [[row, *(str(made["table"][row][column]) for column in columns)] for row in columns],
        ),
    ]


def render(
    reports: Mapping[str, Mapping[str, Any] | None], made: Mapping[str, Any] | None = None
) -> str:
    """`reports` holds every model asked for, None for one without a file. `made` says how the
    labels came about, if a language model made them."""
    scored = {name: report for name, report in reports.items() if report is not None}
    first = next(iter(scored.values()))
    releases, drawn = first["releases"], first["drawn"]
    who = f"a {first['labelled_by']}"
    lines = [f"# Guidance in press releases: models against {who}'s labels", ""]
    if first["labelled_by"] == LANGUAGE_MODEL:
        lines += [MADE_BY_A_MODEL, ""]
    if releases < drawn:
        lines += [f"**Not a full run.** {releases} of the {drawn} releases are scored.", ""]
    if first["practice"]:
        lines += [
            "**Practice run.** These are the few releases kept with the code for tests. "
            "The numbers say nothing about how good the models are.",
            "",
        ]
    rows = []
    for name, report in reports.items():
        if report is None:
            rows.append([name, "pending", *["-"] * 4])
            continue
        kappa = report["kappa"]
        rows.append(
            [
                name,
                f"`{report['model_version']}`",
                with_interval(report["accuracy"]),
                with_interval(kappa) if kappa else NOT_DEFINED,
                with_interval(report["macro_f1"]),
                f"{report['abstained']} of {releases}",
            ]
        )
    lines += table(
        ["Model", "Version", f"Same label as {who}", "Kappa", "Macro F1", "No answer"], rows
    )
    lines += table(
        ["Label", "Releases", *(f"F1 {name}" for name in scored)],
        [
            [
                label,
                str(first["per_label"][label]["support"]),
                *(f"{report['per_label'][label]['f1']:.3f}" for report in scored.values()),
            ]
            for label in LABELS
        ],
    )
    support = {label: first["per_label"][label]["support"] for label in LABELS}
    given = [label for label in LABELS if support[label]]
    rarest = min(given, key=lambda label: support[label])
    if support[rarest] < FEW:
        lines += [
            f"`{rarest}` has only {support[rarest]} of the {releases} releases, so its F1 is "
            "rough, and macro F1 counts it as much as the others.",
            "",
        ]
    empty = [label for label in LABELS if support[label] == 0]
    if empty:
        names = ", ".join(f"`{label}`" for label in empty)
        lines += [f"No release here has {names}. Each counts as F1 = 0 in macro F1.", ""]
    if MOST_COMMON in scored:
        lines += [
            f"`{MOST_COMMON}` gives every release the label that is most common among these "
            "labels. It had to see them to know which, so it is the best that one fixed answer "
            "can do, and its kappa is always 0.",
            "",
        ]
    if KEYWORD_RULE in scored:
        lines += [
            f'`{KEYWORD_RULE}` looks for wording such as "raises guidance". It was written from '
            "releases of the training split and committed with its answers before any of these "
            "labels had been looked at. The labelling had started seconds earlier.",
            "",
        ]
    if made:
        lines += _how_made(made)
    for name, report in scored.items():
        columns = [*LABELS, NO_ANSWER]
        lines += [f"## {name}", "", f"Rows are {who}'s labels, columns the model's.", ""]
        lines += table(
            [f"Label by {who}", *columns],
            [[label, *(str(report["table"][label][c]) for c in columns)] for label in LABELS],
        )
    lines += [
        "## How to read this",
        "",
        "- Kappa is agreement beyond chance: 0 is what guessing with the same label shares "
        "would reach, 1 is the same label every time.",
        "- Macro F1 is the plain average over the five labels, so rare ones count as much as "
        "common ones.",
        f"- Ranges in brackets are 95% intervals from {first['bootstrap']['samples']:,} random "
        "redraws of the releases. They cover the choice of releases, not mistakes in the labels.",
        "- A release without a usable answer stays in and counts as wrong.",
    ]
    if first["labelled_by"] != LANGUAGE_MODEL:
        lines += ["- The labels are one person's reading of each release."]
    lines += [
        "",
        f"Labels `{first['labels_sha256'][:12]}`, code `{(first['commit'] or 'unknown')[:12]}`"
        f"{' with uncommitted changes' if first['uncommitted_changes'] else ''}, {first['time']}.",
        "",
    ]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    """Called by `eval`, which reports errors."""
    given = read_given(Path(args.labels or keyword_rule.FOLDER / FILE_NAME), args.limit)

    def load(name: str) -> Labels | None:
        if name == MOST_COMMON:
            return most_common(given)
        if name == KEYWORD_RULE:
            return by_keywords(given.accessions)
        return load_labels(name, args.preds, given.accessions)

    models = {name: load(name) for name in args.models}
    for name, model in models.items():
        if model is None:
            path = predictions_path(args.preds, name)
            print(f"{name}: no predictions at {path}, treated as pending", file=sys.stderr)
    found = [model for model in models.values() if model is not None]
    if not found:
        print("eval failed: none of these models has predictions", file=sys.stderr)
        return 1
    for model in found:
        refuse_made_up(model)
    if not given.practice:
        ledger.record(
            [(model.name, model.version) for model in found], given.sha256, len(given.labels)
        )
    seed = metrics.BOOTSTRAP_SEED if args.seed is None else args.seed
    reports = {model.name: _report(model, given, seed) for model in found}
    out = Path(args.out)
    against = f"against a {given.labelled_by}'s labels"
    for name, report in reports.items():
        path = out / f"eval-guidance-{name}{given.suffix}.json"
        write_json(report, path)
        kappa = report["kappa"]
        print(
            f"{name}, {against}: kappa {with_interval(kappa) if kappa else NOT_DEFINED}, "
            f"macro F1 {with_interval(report['macro_f1'])}, {path}"
        )
    made = passes(given.made, seed) if given.made else None
    if made:
        path = out / f"guidance-labels{given.suffix}.json"
        write_json({"labelled_by": given.labelled_by, "labels_sha256": given.sha256, **made}, path)
        print(f"labels: {made['settled']} of {made['releases']} settled, {path}")
    page = out / f"comparison-guidance{given.suffix}.md"
    write_text(render({name: reports.get(name) for name in args.models}, made), page)
    print(f"comparison: {page}")
    return 0

"""`filing-nlp eval --task guidance`: score labels for press releases against the ones given
by hand.

Each model's file, `<preds>/<name>.parquet`, has one row per release with the columns in
`COLUMNS`. A null label means the model gave no usable answer, which counts as wrong.
"""

import argparse
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from filing_nlp import schemas
from filing_nlp.eval import ledger, metrics
from filing_nlp.eval.agreement import NO_ANSWER, agreement
from filing_nlp.eval.candidates import CandidateError, predictions_path
from filing_nlp.eval.comparison import table, with_interval
from filing_nlp.eval.files import write_json, write_text
from filing_nlp.labeling import release_list
from filing_nlp.labeling.guidance import LABELS

COLUMNS = ("accession", "model", "model_version", "split", "label")
NOT_DEFINED = "not defined"


@dataclass(frozen=True)
class Labels:
    name: str
    version: str
    answers: list[str | None]


@dataclass(frozen=True)
class GoldSet:
    accessions: list[str]
    labels: list[str]
    drawn: int
    sha256: str

    @property
    def practice(self) -> bool:
        return ledger.is_practice(self.accessions)

    @property
    def suffix(self) -> str:
        """Only a run on the whole hand-labelled set gets the plain file names."""
        parts = ["practice"] if self.practice else []
        parts += [f"first-{len(self.labels)}"] if len(self.labels) < self.drawn else []
        return "".join(f"-{part}" for part in parts)


def read_gold(path: Path, limit: int | None) -> GoldSet:
    """The answers given by hand, in the order of the sample. At most the first `limit`."""
    sample, answers = release_list.load(path)
    done = [accession for accession in sample.accessions if accession in answers][:limit]
    if not done:
        raise release_list.SampleError(f"{path} has no answers yet")
    if done != sample.accessions[: len(done)]:
        raise release_list.SampleError(f"{path} has a gap: go through the releases in order")
    return GoldSet(
        accessions=done,
        labels=[answers[accession].label for accession in done],
        drawn=len(sample.accessions),
        sha256=schemas.file_sha256(path),
    )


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


def _report(model: Labels, by_hand: GoldSet, seed: int) -> dict[str, Any]:
    commit, changed = ledger.current_commit()
    return {
        "task": "guidance",
        "model": model.name,
        "model_version": model.version,
        "releases": len(by_hand.labels),
        "drawn": by_hand.drawn,
        "practice": by_hand.practice,
        "gold_sha256": by_hand.sha256,
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "uncommitted_changes": changed,
        "test_runs": None if by_hand.practice else ledger.runs(model.name)[0],
        "bootstrap": {"samples": metrics.BOOTSTRAP_SAMPLES, "seed": seed, "level": 0.95},
        "abstained": model.answers.count(None),
        **asdict(agreement(by_hand.labels, model.answers, tuple(LABELS), seed=seed)),
    }


def render(reports: Mapping[str, Mapping[str, Any] | None]) -> str:
    """`reports` holds every model asked for, None for one without a file."""
    scored = {name: report for name, report in reports.items() if report is not None}
    first = next(iter(scored.values()))
    releases, drawn = first["releases"], first["drawn"]
    lines = ["# Guidance in press releases: models against labels given by hand", ""]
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
    lines += table(["Model", "Version", "Same label", "Kappa", "Macro F1", "No answer"], rows)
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
    empty = [label for label in LABELS if first["per_label"][label]["support"] == 0]
    if empty:
        names = ", ".join(f"`{label}`" for label in empty)
        lines += [f"No release here has {names}. Each counts as F1 = 0 in macro F1.", ""]
    for name, report in scored.items():
        columns = [*LABELS, NO_ANSWER]
        lines += [f"## {name}", "", "Rows are the labels given by hand, columns the model's.", ""]
        lines += table(
            ["By hand", *columns],
            [[label, *(str(report["table"][label][c]) for c in columns)] for label in LABELS],
        )
    lines += [
        "## How to read this",
        "",
        "- Kappa is agreement beyond chance: 0 is what two people guessing would reach, "
        "1 is the same label every time.",
        "- Macro F1 is the plain average over the five labels, so rare ones count as much as "
        "common ones.",
        f"- Ranges in brackets are 95% intervals from {first['bootstrap']['samples']:,} random "
        "redraws of the releases.",
        "- A release without a usable answer stays in and counts as wrong.",
        "- The labels by hand are one person's reading of each release.",
        "",
        f"Labels `{first['gold_sha256'][:12]}`, code `{(first['commit'] or 'unknown')[:12]}`"
        f"{' with uncommitted changes' if first['uncommitted_changes'] else ''}, {first['time']}.",
        "",
    ]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    """Called by `eval`, which reports errors."""
    by_hand = read_gold(Path(args.gold), args.limit)
    models = {name: load_labels(name, args.preds, by_hand.accessions) for name in args.models}
    for name, model in models.items():
        if model is None:
            path = predictions_path(args.preds, name)
            print(f"{name}: no predictions at {path}, treated as pending", file=sys.stderr)
    found = [model for model in models.values() if model is not None]
    if not found:
        print("eval failed: none of these models has predictions", file=sys.stderr)
        return 1
    if not by_hand.practice:
        ledger.record(
            [(model.name, model.version) for model in found], by_hand.sha256, len(by_hand.labels)
        )
    seed = metrics.BOOTSTRAP_SEED if args.seed is None else args.seed
    reports = {model.name: _report(model, by_hand, seed) for model in found}
    out = Path(args.out)
    for name, report in reports.items():
        path = out / f"eval-guidance-{name}{by_hand.suffix}.json"
        write_json(report, path)
        kappa = report["kappa"]
        print(
            f"{name}: kappa {with_interval(kappa) if kappa else NOT_DEFINED}, "
            f"macro F1 {with_interval(report['macro_f1'])}, {path}"
        )
    page = out / f"comparison-guidance{by_hand.suffix}.md"
    write_text(render({name: reports.get(name) for name in args.models}), page)
    print(f"comparison: {page}")
    return 0

"""`filing-nlp eval`: score models on the same filings and compare them.

Every model's rows are checked before anything is scored, and a real run on the test split
is recorded before any score is written.
"""

import argparse
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from filing_nlp import schemas
from filing_nlp.eval import guidance, ledger, metrics
from filing_nlp.eval.candidates import Candidate, load_candidate, predictions_path
from filing_nlp.eval.comparison import NOT_APPLICABLE, render
from filing_nlp.eval.files import write_json, write_text

_NAME = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
_QUANTIZED = "-onnx"
# The most macro F1 that the smaller, faster version of a model may lose.
MOST_LOST = 0.01


@dataclass(frozen=True)
class Sample:
    """Part of a split: the filings that one model has answers for."""

    chosen_by: str
    filings: int
    of: int


@dataclass(frozen=True)
class Run:
    """What was scored. The same for every model in the comparison."""

    split: str
    practice: bool
    limit: int | None  # None when every filing of the split was scored
    corpus_sha256: str
    seed: int
    sample: Sample | None = None

    @property
    def suffix(self) -> str:
        """Only a full run on the real test filings gets the plain file names."""
        parts = [] if self.split == "test" else [self.split]
        parts += ["practice"] if self.practice else []
        parts += [f"first-{self.limit}"] if self.limit else []
        parts += [f"sample-{self.sample.filings}"] if self.sample else []
        return "".join(f"-{part}" for part in parts)

    @property
    def counts_as_test(self) -> bool:
        return self.split == "test" and not self.practice


def whole_split(split: str, accessions: Iterable[str], corpus_sha256: str) -> Run:
    """A run on every filing of a split, for commands that only read finished predictions."""
    practice = ledger.is_practice(accessions)
    return Run(split, practice, None, corpus_sha256, metrics.BOOTSTRAP_SEED)


def names_problem(names: list[str]) -> str | None:
    """Model names become file names, so only plain ones are allowed, and each once."""
    for name, count in Counter(names).items():
        if not _NAME.fullmatch(name):
            return f"not a model name: {name!r}"
        if count > 1:
            return f"{name} is listed twice"
    return None


def load_all(
    names: list[str],
    corpus: pl.DataFrame,
    folder: Path | str,
    split: str,
    sample_from: str | None = None,
) -> dict[str, Candidate | None]:
    """Every model's answers, None for a model without predictions, which is also printed.

    Only the model named by `sample_from` may leave filings out.
    """
    loaded = {
        name: load_candidate(name, corpus, folder, split, partial=name == sample_from)
        for name in names
    }
    for name, candidate in loaded.items():
        if candidate is None:
            path = predictions_path(folder, name)
            print(f"{name}: no predictions at {path}, treated as pending", file=sys.stderr)
    return loaded


def _groups(candidate: Candidate) -> dict[str, NDArray[np.bool_]]:
    unseen = candidate.rows.heldout_company
    return {"all_companies": np.ones_like(unseen), "unseen_companies": unseen}


def _calibration(candidate: Candidate, chosen: NDArray[np.bool_]) -> Any:
    if candidate.yes_or_no:
        return NOT_APPLICABLE
    answered = chosen & ~candidate.rows.abstained
    if not answered.any():
        return NOT_APPLICABLE
    errors = metrics.calibration_errors(
        candidate.rows.probs[answered], candidate.rows.truth[answered], schemas.label_keys()
    )
    return {"mean": float(np.mean(list(errors.values()))), "per_label": errors}


def _score_group(
    candidate: Candidate, chosen: NDArray[np.bool_], seed: int
) -> dict[str, Any] | None:
    """None if the split has no such filings."""
    if not chosen.any():
        return None
    truth, decided = candidate.rows.truth[chosen], candidate.decided[chosen]
    scores = metrics.score(truth, decided, schemas.label_keys())
    intervals = metrics.bootstrap_intervals(truth, decided, seed=seed)
    return {
        "filings": scores.filings,
        "abstained": int(candidate.rows.abstained[chosen].sum()),
        **{name: asdict(interval) for name, interval in intervals.items()},
        "micro_precision": scores.micro_precision,
        "micro_recall": scores.micro_recall,
        "calibration_error": _calibration(candidate, chosen),
        "per_label": {key: asdict(label) for key, label in scores.per_label.items()},
    }


def model_report(candidate: Candidate, run: Run) -> dict[str, Any]:
    commit, changed = ledger.current_commit()
    return {
        "model": candidate.name,
        "model_version": candidate.version,
        "split": run.split,
        "limit": run.limit,
        "sample": asdict(run.sample) if run.sample else None,
        "practice": run.practice,
        "corpus_sha256": run.corpus_sha256,
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "uncommitted_changes": changed,
        "test_runs": ledger.runs(candidate.name)[0] if run.counts_as_test else None,
        "bootstrap": {"samples": metrics.BOOTSTRAP_SAMPLES, "seed": run.seed, "level": 0.95},
        "thresholds": candidate.thresholds,
        **{
            group: _score_group(candidate, chosen, run.seed)
            for group, chosen in _groups(candidate).items()
        },
    }


def differences(candidates: list[Candidate], seed: int) -> dict[str, list[dict[str, Any]]]:
    """For each group of companies, every later model minus every earlier one."""
    found: dict[str, list[dict[str, Any]]] = {}
    for earlier, later in combinations(candidates, 2):
        for group, chosen in _groups(later).items():
            if not chosen.any():
                continue
            gaps = metrics.paired_differences(
                later.rows.truth[chosen], later.decided[chosen], earlier.decided[chosen], seed=seed
            )
            found.setdefault(group, []).append(
                {"model": later.name, "minus": earlier.name, "gaps": gaps}
            )
    return found


def read_notes(folder: Path, candidates: list[Candidate]) -> dict[str, str]:
    """What `about-<name>.md` in the reports folder says about how a model was run.

    The text has to name the model version it is about. Notes on another version are left out,
    so a page never describes a run that isn't the one it scores.
    """
    notes = {}
    for candidate in candidates:
        path = folder / f"about-{candidate.name}.md"
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if candidate.version in text:
            notes[candidate.name] = text
        else:
            print(f"{path} is not about {candidate.version}, so it is left out", file=sys.stderr)
    return notes


def quantization_check(macro_f1: Mapping[str, float]) -> list[tuple[str, bool]]:
    """For each `-onnx` model whose original was scored too: what it loses, and if that passes."""
    checks = []
    for name, value in macro_f1.items():
        original = name.replace(_QUANTIZED, "", 1)
        if original == name or original not in macro_f1:
            continue
        change = value - macro_f1[original]
        # 0.85 - 0.84 is a little under 0.01 in floating point, and still a whole point.
        passes = change > -MOST_LOST + 1e-9
        points = f"{100 * change:+.2f}" if round(100 * change, 2) else "0.00"
        verdict = "passes" if passes else "fails"
        line = f"{name} against {original}: macro F1 {points} points, {verdict}"
        checks.append((f"{line} (it may lose less than {100 * MOST_LOST:.1f})", passes))
    return checks


def _evaluate(args: argparse.Namespace) -> int:
    corpus = schemas.read_corpus(args.corpus)
    sample_from: str | None = args.sample_from
    loaded = load_all(args.models, corpus, args.preds, args.split, sample_from)
    whole = [candidate for candidate in loaded.values() if candidate is not None]
    if not whole:
        print("eval failed: none of these models has predictions", file=sys.stderr)
        return 1

    split = corpus.filter(pl.col("split") == args.split)["accession"].to_list()
    sample = None
    if sample_from:
        chooser = loaded[sample_from]
        if chooser is None:
            print(f"eval failed: {sample_from} has no answers to sample from", file=sys.stderr)
            return 1
        chosen = chooser.rows.accessions
        if len(chosen) < len(split):
            sample = Sample(chosen_by=sample_from, filings=len(chosen), of=len(split))
            whole = [
                candidate.only(np.isin(candidate.rows.accessions, chosen)) for candidate in whole
            ]
            print(f"sample: {sample.filings} of {sample.of} {args.split} filings")

    run = Run(
        split=args.split,
        practice=ledger.is_practice(split),
        limit=args.limit if args.limit and args.limit < len(split) else None,
        corpus_sha256=schemas.file_sha256(args.corpus),
        seed=metrics.BOOTSTRAP_SEED if args.seed is None else args.seed,
        sample=sample,
    )
    candidates = [candidate.only(slice(run.limit)) for candidate in whole]
    out = Path(args.out)
    notes = read_notes(out, candidates)
    if run.counts_as_test:
        ledger.record(
            [(candidate.name, candidate.version) for candidate in candidates],
            run.corpus_sha256,
            len(candidates[0].rows.accessions),
        )

    reports = {candidate.name: model_report(candidate, run) for candidate in candidates}
    comparison = render(
        {name: reports.get(name) for name in args.models},
        differences(candidates, run.seed),
        {name: ledger.runs(name) for name in reports} if run.counts_as_test else None,
        notes,
    )
    for name, report in reports.items():
        write_json(report, out / f"eval-{name}{run.suffix}.json")
    write_text(comparison, out / f"comparison{run.suffix}.md")
    for name, report in reports.items():
        macro = report["all_companies"]["macro_f1"]
        print(
            f"{name}: macro F1 {macro['value']:.3f}, 95% interval {macro['low']:.3f} to "
            f"{macro['high']:.3f}, {out / f'eval-{name}{run.suffix}.json'}"
        )
    print(f"comparison: {out / f'comparison{run.suffix}.md'}")
    checks = quantization_check(
        {name: report["all_companies"]["macro_f1"]["value"] for name, report in reports.items()}
    )
    for line, _ in checks:
        print(line)
    return 0 if all(passes for _, passes in checks) else 1


def run(args: argparse.Namespace) -> int:
    if problem := names_problem(args.models):
        print(f"eval: {problem}", file=sys.stderr)
        return 2
    if args.sample_from and args.sample_from not in args.models:
        print(f"eval: --sample-from {args.sample_from} is not one of --models", file=sys.stderr)
        return 2
    if args.sample_from and args.limit:
        print("eval: --sample-from and --limit can't be used together", file=sys.stderr)
        return 2
    by_hand = args.task == "guidance"
    if by_hand and (not args.gold or args.sample_from or args.split != "test"):
        print(
            "eval: --task guidance needs --gold and scores exactly those test releases, "
            "so --split and --sample-from don't apply",
            file=sys.stderr,
        )
        return 2
    try:
        return guidance.run(args) if by_hand else _evaluate(args)
    except (OSError, ValueError, pl.exceptions.PolarsError) as error:
        print(f"eval failed: {error}", file=sys.stderr)
        return 1

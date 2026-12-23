"""The Markdown page that puts the models side by side."""

from collections.abc import Mapping, Sequence
from typing import Any

from filing_nlp import schemas
from filing_nlp.eval.candidates import first_chars
from filing_nlp.eval.metrics import Interval

NOT_APPLICABLE = "not applicable"
GROUPS = {"all_companies": "All companies", "unseen_companies": "Unseen companies"}
PENDING = "pending"

_SPLIT_NOTES = {
    "train": "The models learned from these filings, so the scores are far too good.",
    "validation": "Thresholds were tuned on these filings, so the scores are a little too good.",
}


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(row) + " |" for row in [header, *rows]]
    return [lines[0], "|" + " --- |" * len(header), *lines[1:], ""]


def _with_interval(value: Mapping[str, float]) -> str:
    return f"{value['value']:.3f} ({value['low']:.3f} to {value['high']:.3f})"


def _filings(number: int) -> str:
    return f"{number:,} {'filing' if number == 1 else 'filings'}"


def _signed(value: float) -> str:
    text = f"{value:+.3f}"
    return "0.000" if float(text) == 0 else text


def _verdict(model: str, minus: str, gap: Interval) -> str:
    if not gap.excludes_zero:
        return "no clear difference"
    return f"{model if gap.value > 0 else minus} scores higher"


def _scores(reports: Mapping[str, Mapping[str, Any] | None], group: str) -> list[str]:
    header = ["Model", "Version", "Macro F1", "Micro F1", "All labels right"]
    header += ["Calibration error", "Abstained"]
    rows = []
    for name, report in reports.items():
        if report is None:
            rows.append([name, PENDING, *["-"] * (len(header) - 2)])
            continue
        scores = report[group]
        error = scores["calibration_error"]
        rows.append(
            [
                name,
                f"`{report['model_version']}`",
                *(
                    _with_interval(scores[key])
                    for key in ("macro_f1", "micro_f1", "subset_accuracy")
                ),
                error if error == NOT_APPLICABLE else f"{error['mean']:.3f}",
                f"{scores['abstained']} of {scores['filings']}",
            ]
        )
    return _table(header, rows)


def _gaps(found: Sequence[Mapping[str, Any]]) -> list[str]:
    rows = []
    for entry in found:
        model, minus = entry["model"], entry["minus"]
        row = [f"{model} minus {minus}"]
        for key in ("macro_f1", "micro_f1"):
            gap = entry["gaps"][key]
            interval = f"{_signed(gap.value)} ({_signed(gap.low)} to {_signed(gap.high)})"
            row += [interval, _verdict(model, minus, gap)]
        rows.append(row)
    return _table(["Difference", "Macro F1", "Reading", "Micro F1", "Reading"], rows)


def _per_label(scored: Mapping[str, Mapping[str, Any]], group: str) -> list[str]:
    first = next(iter(scored.values()))
    rows = [
        [
            f"{label.short_name} (`{label.key}`)",
            str(first[group]["per_label"][label.key]["support"]),
            *(f"{report[group]['per_label'][label.key]['f1']:.3f}" for report in scored.values()),
        ]
        for label in schemas.load_labels()
    ]
    return _table(["Label", "Filings", *(f"F1 {name}" for name in scored)], rows)


def render(
    reports: Mapping[str, Mapping[str, Any] | None],
    differences: Mapping[str, Sequence[Mapping[str, Any]]],
    test_runs: Mapping[str, tuple[int, int]] | None,
    notes: Mapping[str, str] | None = None,
) -> str:
    """`reports` holds every model asked for, None for one without predictions.

    `notes` says for some models how they were run, in Markdown.
    """
    scored = {name: report for name, report in reports.items() if report is not None}
    first = next(iter(scored.values()))
    split, limit, sample = first["split"], first["limit"], first["sample"]
    part = "the "
    if limit:
        part = f"the first {_filings(limit)} of the "
    elif sample:
        part = f"a sample of {_filings(sample['filings'])} of the "
    lines = [f"# Model comparison on {part}{split} split", ""]
    if limit:
        lines += ["**Not a full run.** The scores leave out the rest of the split.", ""]
    elif sample:
        lines += [
            f"**A sample, not a full run.** Every model is scored on the same filings: the "
            f"{sample['filings']:,} of {sample['of']:,} filings that `{sample['chosen_by']}` has "
            "answers for. The intervals cover the chance in drawing a random sample. They don't "
            "cover a sample picked in a way that favours some kinds of filing.",
            "",
        ]
    if first["practice"]:
        lines += [
            "**Practice run.** These are the few filings kept with the code for tests. "
            "The numbers say nothing about how good the models are.",
            "",
        ]
    if split in _SPLIT_NOTES:
        lines += [_SPLIT_NOTES[split], ""]

    for name in scored:
        if chars := first_chars(name):
            lines += [
                f"`{name}` reads only the first {chars} characters of each filing. It is there to "
                "catch leaks: if it did nearly as well as `tfidf`, the start of the text would "
                "be giving the labels away.",
                "",
            ]

    for group, title in GROUPS.items():
        lines += [f"## {title}", ""]
        if first[group] is None:
            lines += ["None among these filings." if limit or sample else "None in this split.", ""]
            continue
        if group == "unseen_companies":
            lines += ["Only companies that have no filing in the training data.", ""]
        lines += _scores(reports, group)
        if group in differences:
            lines += _gaps(differences[group])
        lines += _per_label(scored, group)
        empty = [key for key, label in first[group]["per_label"].items() if label["support"] == 0]
        if empty:
            names = ", ".join(f"`{key}`" for key in empty)
            lines += [f"No filing here has {names}. Each counts as F1 = 0 in macro F1.", ""]

    for name, text in (notes or {}).items():
        lines += [f"## How `{name}` was run", "", text.strip(), ""]

    samples = first["bootstrap"]["samples"]
    lines += [
        "## How to read this",
        "",
        "- Macro F1 is the plain average over labels, so rare labels count as much as common ones. "
        "Micro F1 counts every label of every filing once.",
        f"- Ranges in brackets are 95% intervals from {samples:,} random redraws of the filings. "
        "In a redraw, a label that no filing has counts as F1 = 0.",
        "- A model scores higher only if the interval of the difference leaves out zero. "
        "Both models are scored on the same redraws.",
        "- Filings a model gave no usable answer for stay in, as filings with no label predicted.",
        "- Calibration error is how far probabilities are from what happens, averaged over labels. "
        "It doesn't apply to a model that only answers yes or no.",
        "",
        f"Corpus `{first['corpus_sha256'][:12]}`, code `{(first['commit'] or 'unknown')[:12]}`"
        f"{' with uncommitted changes' if first['uncommitted_changes'] else ''}, {first['time']}.",
        "",
    ]
    if test_runs is not None:
        counts = "; ".join(
            f"{name}: {runs} {'run' if runs == 1 else 'runs'}, "
            f"{versions} {'version' if versions == 1 else 'versions'}"
            for name, (runs, versions) in test_runs.items()
        )
        lines += [
            f"Times the test split has been scored so far, this one included: {counts}. "
            "Each is listed in `reports/test-evaluations.jsonl`.",
            "",
        ]
    return "\n".join(lines)

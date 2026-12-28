"""Write the figures in README.md from committed files, and check that they still match.

    uv run python scripts/readme_numbers.py              rewrite the marked blocks
    uv run python scripts/readme_numbers.py --check      fail if the README differs
    uv run python scripts/readme_numbers.py --self-test  show that an edited number fails
    uv run python scripts/readme_numbers.py --release    also fail if the README is behind its
                                                         files or something is unmeasured

Every figure sits between `<!-- from-reports:NAME -->` and `<!-- /from-reports -->` and comes
from `reports/`, `configs/`, or `benchmarks/real-run.md` (the sizes of train and validation).
Outside those blocks and code, the README may not hold a number at all. A figure that nobody
has measured is written as "not measured yet" and listed as a gap.

Each block records a fingerprint of the files it was written from. While they are unchanged the
block must match them exactly. Once one changes, `--check` only says that the block is behind, so
that a change to a report is not stopped by a page it doesn't touch. `--release` fails then.
"""

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
# A block opens with its name, a mark of the files it was written from and a mark of its text.
BLOCK = re.compile(
    r"<!-- from-reports:([a-z-]+)(?: ([0-9a-f]+))?(?: ([0-9a-f]+))? -->\n(.*?)<!-- /from-reports -->",
    re.DOTALL,
)
SOURCE, WRITTEN, BODY = 2, 3, 4  # groups of BLOCK
# Names with digits in them that are not figures.
NOT_FIGURES = ("8-K/A", "8-K", "Python 3.12", "F1")
NOT_MEASURED = "not measured yet"
VARIANTS = "reports/variants/comparison.md"
INT8_SCORES = "reports/variants/eval-ft-onnx.json"
SEARCH = "reports/search.md"
RETRAINING = "docs/models.md"
TARGET_MS = 50
GUIDANCE_LABELS = "reports/guidance-labels.json"
GUIDANCE_SCORES = {
    "most-common, one fixed answer": "reports/eval-guidance-most-common.json",
    "keyword rule": "reports/eval-guidance-keyword-rule.json",
    "fine-tuned ModernBERT": "reports/eval-guidance-ft-guidance.json",
}
GUIDANCE_TRAINING = "reports/guidance-training.json"
SILVER_MODELS = "configs/silver-models.yaml"
MODELS = {
    "tfidf": "TF-IDF baseline",
    "ft": "Fine-tuned ModernBERT",
    "llm": "Prompt-only LLM",
    "tfidf-first-200": "TF-IDF on the first 200 characters (leak check)",
}


def read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def found(pattern: str, text: str, where: str) -> re.Match[str]:
    match = re.search(pattern, text, re.MULTILINE)
    if match is None:
        sys.exit(f"{where}: no longer says what the README is written from ({pattern})")
    return match


def tables(text: str) -> list[list[dict[str, str]]]:
    """Every markdown table in the text, as rows keyed by the column names."""
    result = []
    for block in re.findall(r"(?:^\|.*\|\n)+", text, re.MULTILINE):
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in block.split("\n")]
        header: list[str] = []
        for name in rows[0]:
            # Two columns may share a name. The later one becomes "<name> 2".
            header.append(f"{name} 2" if name in header else name)
        body = [row for row in rows[2:] if len(row) == len(header)]
        result.append([dict(zip(header, row, strict=True)) for row in body])
    return result


def section(text: str, heading: str, where: str) -> str:
    return str(found(rf"^## {re.escape(heading)}\n((?:(?!^## ).*\n?)*)", text, where)[1])


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "".join(f"| {' | '.join(line)} |\n" for line in lines)


class Comparison:
    """The tables of a comparison report for one group of companies."""

    def __init__(self, heading: str, path: str = "reports/comparison.md") -> None:
        self.path = path
        text = section(read(path), heading, path)
        scores, differences, labels = tables(text)
        self.scores = {row["Model"].strip("`"): row for row in scores}
        self.differences = {row["Difference"]: row for row in differences}
        self.labels = labels

    def filings(self) -> str:
        return f"{int(self.scores['ft']['Abstained'].split(' of ')[1]):,}"

    def difference(self, name: str, score: str, reading: str) -> str:
        """The difference as prose gives it, once its reading is checked to be what the prose says."""
        row = self.differences[name]
        column = "Reading" if score == "Macro F1" else "Reading 2"
        if row[column] != reading:
            sys.exit(
                f"{self.path}: {name}, {score} now reads '{row[column]}'. "
                "Rewrite the sentence about it in scripts/readme_numbers.py."
            )
        value, low, high = found(r"(\S+) \((\S+) to (\S+)\)", row[score], "comparison").groups()
        if reading == f"{name.split(' minus ')[1]} scores higher":
            value, low, high = (flip(value), flip(high), flip(low))
        return f"{value.lstrip('+')} ({low.lstrip('+')} to {high.lstrip('+')})"

    def score_table(self) -> str:
        columns = ["Macro F1", "Micro F1", "All labels right", "Calibration error"]
        rows = [[MODELS[key], *(self.scores[key][column] for column in columns)] for key in MODELS]
        return table(["Model", *columns], rows)


def flip(number: str) -> str:
    return number.translate(str.maketrans("+-", "-+"))


def llm_name() -> str:
    return str(found(r"^- Model: ([\w.-]+?),? ", read("reports/about-llm.md"), "about-llm")[1])


def llm_cost() -> tuple[str, str]:
    text = read("reports/about-llm.md")
    match = found(
        r"Cost: (\$[\d.]+) per 1,000 filings, (\$[\d.]+) for the split", text, "about-llm"
    )
    return match[1], match[2]


def result() -> str:
    every = Comparison("All companies")
    ft, tfidf = every.scores["ft"], every.scores["tfidf"]
    macro = every.difference("ft minus tfidf", "Macro F1", "ft scores higher")
    micro = every.difference("ft minus tfidf", "Micro F1", "ft scores higher")
    llm_macro = every.difference("llm minus ft", "Macro F1", "llm scores higher")
    ft_micro = every.difference("llm minus ft", "Micro F1", "ft scores higher")
    return (
        "**The fine-tuned encoder beats the TF-IDF baseline. It and the prompt-only LLM baseline "
        "split the result.**\n\n"
        f"On {every.filings()} test filings the encoder's macro F1 is "
        f"{ft['Macro F1'].split()[0]} against {tfidf['Macro F1'].split()[0]} for TF-IDF, ahead by "
        f"{macro}; on micro F1 it is ahead by {micro}. The LLM is ahead of the encoder on macro F1 "
        f"by {llm_macro}. The encoder is ahead of the LLM on micro F1 by {ft_micro}.\n\n"
        "**The LLM may have seen the test filings in training**, so its score may be flattered.\n"
    )


def comparison() -> str:
    every = Comparison("All companies")
    return (
        f"Test split, {every.filings()} filings. Brackets are 95% intervals.\n\n"
        + every.score_table()
        + f"\nThe prompt-only LLM is {llm_name()}. It only answers yes or no, so it has no "
        "calibration error.\n"
    )


def unseen() -> str:
    group = Comparison("Unseen companies")
    micro = group.difference("llm minus ft", "Micro F1", "llm scores higher")
    macro = group.difference("llm minus ft", "Macro F1", "no clear difference")
    ahead = group.difference("ft minus tfidf", "Macro F1", "ft scores higher")
    return (
        f"{group.filings()} of the test filings are from companies with no filing in the training "
        "data.\n\n"
        + group.score_table()
        + f"\nHere the encoder is still ahead of TF-IDF, by {ahead} on macro F1. The LLM is ahead "
        f"of the encoder on micro F1 by {micro}. On macro F1 the difference, LLM minus encoder, is "
        f"{macro}: no clear difference.\n"
    )


def benchmark_files(scores: str) -> list[Path]:
    """Benchmark reports of the model scored in `scores`."""
    version = json.loads(read(scores))["model_version"]
    return sorted((ROOT / "reports").glob(f"bench-{version}-*.json"))


def quiet_runs(scores: str) -> list[dict[str, Any]]:
    """Benchmarks of the model scored in `scores`, leaving out those run on a busy machine."""
    runs = []
    for path in benchmark_files(scores):
        run = json.loads(path.read_text(encoding="utf-8"))
        if not run["busy"] and run.get("load_average"):
            runs.append(run)
    return runs


def timing(run: dict[str, Any]) -> list[str]:
    """Median milliseconds for one filing, and filings a second in batches of 32."""
    sizes = {entry["batch_size"]: entry for entry in run["results"]}
    one = NOT_MEASURED
    if 1 in sizes:
        ms = sizes[1]["p50_ms"]
        one = f"{ms:.0f} ms" if ms >= 10 else f"{ms:.1f} ms"
    many = f"{sizes[32]['documents_per_second']:,.0f}" if 32 in sizes else NOT_MEASURED
    return [one, many]


def conditions(runs: list[dict[str, Any]]) -> str:
    """Where, when, on what and under how much other work the times were taken."""
    machines = dict.fromkeys(
        f"{run['machine']['processor']} with {run['machine']['cores']} cores and "
        f"{run['machine']['memory_gb']:g} GB"
        for run in runs
    )
    samples = dict.fromkeys(
        f"{run['text_characters']['documents']} test filings as they are (median "
        f"{run['text_characters']['p50']:,.0f} characters)"
        for run in runs
    )
    dates = dict.fromkeys(run["measured_at"][:10] for run in runs)
    load = max(run["load_average"]["before"][0] for run in runs)
    return (
        f"Measured on {'; '.join(machines)}, on {' and '.join(dates)}, on "
        f"{'; '.join(samples)}, with a load average of at most {load:.1f} when each run began."
    )


def target() -> str:
    """The speed this project set out to reach, against the slowest honest measurement."""
    tokens = yaml.safe_load(read("configs/train.yaml"))["max_tokens"]
    median = found(
        r"^\| PyTorch \| \*\*(\d+) ms\*\* \|", read("benchmarks/onnx.md"), "benchmarks/onnx.md"
    )[1]
    if int(median) <= TARGET_MS:
        sys.exit("benchmarks/onnx.md: the target is now met. Rewrite target() in this script.")
    return (
        f"The target of a median of at most {TARGET_MS} ms on the CPU, for a filing of {tokens} tokens, "
        f"is **not met**: the fine-tuned model takes {median} ms on filings that long "
        "([measured separately](benchmarks/onnx.md))."
    )


def speed() -> str:
    cost, split = llm_cost()
    runs = {
        "tfidf": quiet_runs("reports/eval-tfidf.json"),
        "ft": quiet_runs("reports/eval-ft.json"),
    }
    rows, gaps = [], []
    for key, name in (("tfidf", "TF-IDF baseline"), ("ft", "fine-tuned model")):
        if not runs[key]:
            rows.append([MODELS[key], NOT_MEASURED, NOT_MEASURED, "no API fee"])
            gaps.append(f"speed of the {name}")
        rows += [
            [f"{MODELS[key]}, {run['device'].upper()}", *timing(run), "no API fee"]
            for run in runs[key]
        ]
    rows.append([MODELS["llm"], "not compared", "not compared", cost])
    text = table(
        [
            "Model",
            "Median time for one filing",
            "Filings a second, batches of 32",
            "API cost per 1,000",
        ],
        rows,
    )
    measured = runs["tfidf"] + runs["ft"]
    if measured:
        text += "\n" + conditions(measured) + "\n"
    if runs["ft"]:
        text += "\n" + target() + "\n"
    memory = next((run for run in runs["ft"] if "peak_memory_bytes" in run), None)
    if memory is None:
        text += f"\nMemory used while serving: {NOT_MEASURED}.\n"
        gaps.append("memory used while serving")
    else:
        text += (
            f"\nPeak memory of the fine-tuned model on {memory['device'].upper()}: "
            f"{memory['peak_memory_bytes'] / 1e9:.2f} GB ({memory['peak_memory_scope']}).\n"
        )
    return (
        text
        + f"\nThe LLM's cost ({split} for the whole test split) is what the same tokens would cost "
        "at API prices, not money paid. It leaves out the tokens its command-line client adds. No "
        "speed is claimed for it.\n" + "".join(f"<!-- gap: {gap} -->\n" for gap in gaps)
    )


def variants() -> str:
    """The int8 copy and the model that reads long filings whole, against the main model."""
    every = Comparison("All companies", VARIANTS)
    ft, int8, chunk = every.scores["ft"], every.scores["ft-onnx"], every.scores["ft-chunk"]
    for score, column in (("Macro F1", "Reading"), ("Micro F1", "Reading 2")):
        if every.differences["ft-onnx minus ft"][column] != "no clear difference":
            sys.exit(f"{VARIANTS}: int8 now differs on {score}. Rewrite variants() in this script.")
    every.difference("ft-chunk minus ft", "Macro F1", "no clear difference")
    lower = every.difference("ft-chunk minus ft", "Micro F1", "ft scores higher")
    rows = [
        [name, row["Macro F1"], row["Micro F1"]]
        for name, row in (
            ("Main model", ft),
            ("Int8 copy", int8),
            ("Long filings read whole", chunk),
        )
    ]

    notes, onnx = read("reports/variants/README.md"), read("benchmarks/onnx.md")
    files = found(
        r"^\| Model file \| (\d+ MB) \| \d+ MB \| (\d+ MB) \|", onnx, "benchmarks/onnx.md"
    )
    changed = found(
        r"(\d[\d,]*) of the (\d[\d,]*) test filings get a different set", notes, VARIANTS
    )
    full = [
        int(found(rf"^\| {name} \| \*?\*?(\d+) ms", onnx, "benchmarks/onnx.md")[1])
        for name in ("ONNX int8", "PyTorch")
    ]
    speeds, gaps = (
        f"Its speed on filings as they are is {NOT_MEASURED}.",
        ["speed of the int8 copy"],
    )
    runs = {
        key: [run for run in quiet_runs(path) if run["device"] == "cpu"]
        for key, path in (("ft", "reports/eval-ft.json"), ("int8", INT8_SCORES))
    }
    if runs["ft"] and runs["int8"]:
        sizes = {key: {e["batch_size"]: e for e in run[0]["results"]} for key, run in runs.items()}
        one = [sizes[key][1]["p50_ms"] for key in ("int8", "ft")]
        many = [sizes[key][32]["documents_per_second"] for key in ("int8", "ft")]
        if full[0] <= full[1] or (one[0] < one[1] and many[0] > many[1]):
            sys.exit("The int8 copy is now faster somewhere. Rewrite variants() in this script.")
        group = sizes["int8"][32].get("filings_at_once", 32)
        grouped = f" (the model gets them {group} at a time)" if group < 32 else ""
        speeds = (
            f"On filings as they are, the median for one filing is {one[0]:.0f} ms against "
            f"{one[1]:.0f} ms, and in batches of 32{grouped} it does {many[0]:.1f} filings a second "
            f"against {many[1]:.1f}."
        )
        if all("peak_memory_bytes" in runs[key][0] for key in ("int8", "ft")):
            peaks = [runs[key][0]["peak_memory_bytes"] / 1e9 for key in ("int8", "ft")]
            speeds += (
                f" Its server peaked at {peaks[0]:.2f} GB in that run, against {peaks[1]:.2f} GB."
            )
        gaps = []

    windows = found(
        r"windows of (\d+) tokens that overlap by (\d+)",
        read("reports/variants/about-ft-chunk.md"),
        "reports/variants/about-ft-chunk.md",
    )
    long_part = section(notes, "Long filings read whole", VARIANTS)
    long_rows = {row[next(iter(row))]: row for row in tables(long_part)[0]}
    counts = [
        [name, long_rows[name]["Main model"], long_rows[name]["Read whole"]]
        for name in ("Labels missed", "Wrong labels added", "Micro F1")
    ]
    long_filings = found(r"^([\d,]+) test filings are too long", long_part, VARIANTS)[1]
    skipped = found(
        r"of the (\d+) labels whose section the main model skips, it misses (\d+) instead of (\d+)",
        long_part,
        VARIANTS,
    )
    added = int(long_rows["Wrong labels added"]["Read whole"]) - int(
        long_rows["Wrong labels added"]["Main model"]
    )
    return (
        "**Neither replaces the main model.** Each was judged on the validation filings first, and "
        f"the test split was scored afterwards. Test split, {every.filings()} filings, 95% "
        "intervals:\n\n"
        + table(["Version", "Macro F1", "Micro F1"], rows)
        + f"\n**The int8 copy is smaller, and overall no faster.** Storing the weights as 8-bit numbers takes "
        f"the model file from {files[1]} to {files[2]}. Its scores show no clear difference, though "
        f"{changed[1]} of the {changed[2]} test filings get a different set of labels. {speeds} On "
        f"filings that fill the model it takes {full[0]} ms against {full[1]} ms "
        "([measured separately](benchmarks/onnx.md)).\n\n"
        "**Reading long filings whole finds more and adds more.** `predict --long-docs chunk` reads "
        f"a long filing in windows of {windows[1]} tokens that overlap by {windows[2]}, and each "
        "label gets its highest probability from any window. The main model reads only the start and the "
        "end. Macro F1 shows no clear difference, "
        f"and micro F1 is lower by {lower}. On the {long_filings} long test filings:\n\n"
        + table(["", "Main model", "Read whole"], counts)
        + f"\nOf the {skipped[1]} labels whose section the main model skips, it misses "
        f"{skipped[2]} instead of {skipped[3]}. The price is {added} more wrong labels.\n\n"
        "Limits of both: neither was measured on an x86 processor, where int8 answers can come out "
        "a little differently. How much longer reading a filing whole takes was not measured. `serve` reads only the start and end of a long filing, and it gives "
        "an ONNX copy its filings in [smaller groups](docs/serving.md).\n"
        + "".join(f"<!-- gap: {gap} -->\n" for gap in gaps)
    )


def search() -> str:
    """How often the search finds the expected filing, from `reports/search.md`."""
    report = read(SEARCH)
    (rows,) = tables(report)[:1]
    years = found(r"The expected filings are from (\d{4}) to (\d{4})\.", report, SEARCH)
    unseen_wrong = found(r"up to (\d+%) of such questions could still go wrong", report, SEARCH)[1]
    searched = found(r"^([\d,]+) filings searched, corpus `\w+`, model `([^`]+)`", report, SEARCH)
    total = rows[0]["Number"]
    if not rows[1]["Recall@5"].startswith("1.000 "):
        sys.exit(f"{SEARCH}: a named company is now missed. Rewrite search() in this script.")
    return (
        f"The score is for finding the filing: {total} questions, written from filings before any "
        f"search was run, over {searched[1]} filings. The expected filings are from {years[1]} to "
        f"{years[2]}. Recall@5 is the share of the expected filings among the first five found. "
        "Brackets are 95% intervals.\n\n"
        + table(
            ["Questions", "Number", "Recall@5"],
            [[row["Questions"], row["Number"], row["Recall@5"]] for row in rows],
        )
        + "\nWhere the company is named nothing was missed, but with so few questions up to "
        f"{unseen_wrong} of such questions could still go wrong, which the interval cannot show. "
        f"The passages are compared with `{searched[2]}`, which runs on this computer.\n"
    )


def retraining() -> str:
    """What the same training gave when it was run again."""
    again = found(r"reached a validation macro-F1 of (0\.\d+)\.", read(RETRAINING), RETRAINING)[1]
    published = found(
        r"^\| \*\*1e-4\*\* \| \*\*(0\.\d+)\*\* \|",
        read("benchmarks/real-run.md"),
        "benchmarks/real-run.md",
    )[1]
    first, second = f"{float(published):.3f}", f"{float(again):.3f}"
    if first == second:
        sys.exit(f"{RETRAINING}: a repeat now gives the same score. Rewrite retraining().")
    return (
        "- Retraining does not reproduce the published model exactly: a repeat of the same training "
        f"on the same Mac gave {second} macro-F1 on validation, and the published model has {first}.\n"
    )


def silver_labels() -> str:
    """Who made the labels that the guidance model learned from."""
    made = json.loads(read(GUIDANCE_TRAINING))
    labels, trial, training = made["labels"], made["trial"], made["training"]
    maker = yaml.safe_load(read(SILVER_MODELS))["details"][labels["made_by"]]
    return (
        f"The fine-tuned model learned from {training['train']:,} releases from before "
        f"{labels['before_year']}, and its settings were chosen on {training['validation']:,} "
        f"more. **Those labels were made by another language model, "
        f"[{maker['model']}](https://huggingface.co/{maker['model']}), run on one Mac "
        f"({maker['precision']}). No person has checked them.** That model is a public fine-tune "
        f"of {maker['base_model']}. In a trial it gave the same label as a larger language model's "
        f"reading for {trial['same']} of {trial['releases']} releases, and for {trial['hard_same']} "
        f"of {trial['hard_releases']} harder ones. It was picked by that trial, so expect it to do "
        "worse on the rest.\n\n"
    )


def guidance() -> str:
    """The guidance task: who made the labels, how far they agreed, and the scores."""
    labels = json.loads(read(GUIDANCE_LABELS))
    runs = {name: json.loads(read(path)) for name, path in GUIDANCE_SCORES.items()}
    for path, report in zip(
        [GUIDANCE_LABELS, *GUIDANCE_SCORES.values()], [labels, *runs.values()], strict=True
    ):
        if report["labelled_by"] != "language model":
            sys.exit(f"{path}: not a language model's labels. Rewrite guidance() in this script.")
        if report["labels_sha256"] != labels["labels_sha256"]:
            sys.exit(f"{path}: scored against other labels than {GUIDANCE_LABELS} describes")

    def with_interval(score: dict[str, float]) -> str:
        return f"{score['value']:.3f} ({score['low']:.3f} to {score['high']:.3f})"

    total, settled = labels["releases"], labels["settled"]
    kappa = labels["kappa"]
    rows = [
        [
            name,
            with_interval(run["accuracy"]),
            with_interval(run["kappa"]),
            with_interval(run["macro_f1"]),
        ]
        for name, run in runs.items()
    ]
    lowered = next(iter(runs.values()))["per_label"]["lowered"]["support"]
    return (
        "Does a press release raise, lower or keep the company's own forecast? "
        "**The labels that answers are scored by were made by a language model, not a person.** "
        "A score is agreement with a language model's labels. It does not show how often a person "
        "would agree.\n\n"
        f"Two language models each labelled all {total} test releases, neither seeing the other's "
        f"answer. They gave the same label for {total - settled} of them "
        f"({labels['same_label']['value']:.1%}); Cohen's kappa between them is "
        f"{with_interval(kappa)}. The first of the two read the other {settled} again and settled "
        "them, judging its own answers. Both have the same maker, so their agreement does not show "
        "that the labels are right. No person has checked them.\n\n"
        + table(["Model", "Same label as a language model", "Kappa", "Macro F1"], rows)
        + f"\nBrackets are 95% intervals. Only {lowered} releases are labelled as lowering a "
        "forecast, so that label's score is rough.\n\n"
        + silver_labels()
        + "[How the task works](docs/guidance.md) and "
        "[the full comparison](reports/comparison-guidance.md).\n"
    )


def llm_run() -> str:
    return read("reports/about-llm.md")


def errors() -> str:
    checks = json.loads(read("reports/label-checks.json"))
    where = checks["models"]["ft"]["labels"]
    unread, rest = where["not read"], where["read"]
    report = read("reports/errors.md")
    shares = found(r"^\| of these, 7\.01 or 8\.01 \| (\d+%) \|", report, "reports/errors.md")[1]
    with (ROOT / "reports/error-kinds.csv").open(encoding="utf-8", newline="") as file:
        read_by_hand = sum(1 for _ in csv.DictReader(file))
    examples = section(report, "Five examples", "reports/errors.md").strip()
    return (
        f"- {shares} of the encoder's wrong labels are Regulation FD disclosure or other events, "
        "two items a company can use for almost any news.\n"
        f"- {checks['filings_with_an_unread_part']:,} of the {checks['filings']:,} test filings are "
        "too long for the encoder to read whole. It misses "
        f"{unread['missed']} of the {unread['labels']} labels "
        f"({unread['missed'] / unread['labels']:.0%}) whose section is in the part it skips, "
        f"against {rest['missed'] / rest['labels']:.0%} of the labels it can read.\n"
        f"- In {len(checks['filings_where_edgar_and_the_document_differ'])} test filings the "
        "headings in the document disagree with the items EDGAR lists, which is where the labels "
        "come from.\n\n"
        f"[The error report](reports/errors.md) sorts {read_by_hand} mistakes by cause. Five of "
        "them:\n\n" + examples + "\n"
    )


def splits() -> dict[str, str]:
    run = read("benchmarks/real-run.md")
    trained, validated = found(
        r"on ([\d,]+) training filings, checked on ([\d,]+) validation filings", run, "real-run"
    ).groups()
    return {
        "train": trained,
        "validation": validated,
        "test": Comparison("All companies").filings(),
    }


def data() -> str:
    rules = yaml.safe_load(read("configs/splits.yaml"))
    first = rules["first_day"].year
    last = {split: day.year for split, day in rules["last_day"].items()}
    years = {
        "train": f"{first} to {last['train']}",
        "validation": f"{last['validation']}",
        "test": f"{last['validation'] + 1} to {last['test']}",
    }
    sizes = splits()
    total = sum(int(size.replace(",", "")) for size in sizes.values())
    companies = len(read("configs/universe.csv").strip().splitlines()) - 1
    labels = yaml.safe_load(read("configs/labels.yaml"))["labels"]
    names = ", ".join(
        f"{label['short_name'][0].lower()}{label['short_name'][1:]} ({label['code']})"
        if label.get("code")
        else "any other item"
        for label in labels
    )
    return (
        f"- **Data:** {total:,} 8-K filings of {companies} large US companies from SEC EDGAR, "
        "main document only.\n"
        f"- **Labels ({len(labels)}, a filing can have several):** {names}.\n"
        f"- **Companies held out of training:** {rules['heldout']['share']:.0%}, chosen by a hash "
        "of their SEC number.\n\n"
        + table(
            ["Split", "Years", "Filings"],
            [[split, years[split], sizes[split]] for split in sizes],
        )
    )


def model() -> str:
    config = yaml.safe_load(read("configs/train.yaml"))
    report = json.loads(read("reports/eval-ft.json"))
    head = config["max_tokens"] - config["tail_tokens"] - 2
    return (
        f"- **Base model:** `{config['base_model']}` (Apache-2.0), revision "
        f"`{config['base_revision'][:8]}`, fine-tuned with one output per label.\n"
        f"- **Input:** the first {head} and the last {config['tail_tokens']} tokens of the cleaned "
        "text.\n"
        f"- **Training:** learning rate {config['learning_rate']:g}, batch {config['batch_size']}, "
        f"up to {config['epochs']} epochs, {config['precision']}, seed {config['seed']}, on an "
        "Apple-silicon GPU. Time and memory are in [the run notes](benchmarks/real-run.md).\n"
        "- **Thresholds:** one per label, chosen on validation.\n"
        f"- **Version:** `{report['model_version']}`, corpus `{report['corpus_sha256'][:12]}`.\n"
    )


def per_label() -> str:
    every = Comparison("All companies")
    rows = [
        [
            row["Label"].split(" (`")[0],
            row["Filings"],
            row["F1 tfidf"],
            row["F1 ft"],
            row["F1 llm"],
        ]
        for row in every.labels
    ]
    return (
        table(["Label", "Test filings", "F1 TF-IDF", "F1 fine-tuned", "F1 LLM"], rows)
        + "\nThe intervals for macro and micro F1 are in [Results](#results). Single labels have none.\n"
    )


BLOCKS = {
    "result": result,
    "comparison": comparison,
    "unseen": unseen,
    "speed": speed,
    "variants": variants,
    "search": search,
    "retraining": retraining,
    "guidance": guidance,
    "llm-run": llm_run,
    "errors": errors,
    "data": data,
    "model": model,
    "per-label": per_label,
}


COMPARISON = "reports/comparison.md"
ABOUT_LLM = "reports/about-llm.md"
SOURCES = {
    "result": [COMPARISON],
    "comparison": [COMPARISON, ABOUT_LLM],
    "unseen": [COMPARISON],
    "speed": [
        ABOUT_LLM,
        "reports/eval-ft.json",
        "reports/eval-tfidf.json",
        "benchmarks/onnx.md",
        "configs/train.yaml",
    ],
    "variants": [
        VARIANTS,
        "reports/variants/README.md",
        "reports/variants/about-ft-chunk.md",
        "reports/variants/eval-ft-onnx.json",
        "reports/eval-ft.json",
        "benchmarks/onnx.md",
    ],
    "llm-run": [ABOUT_LLM],
    "search": [SEARCH],
    "retraining": [RETRAINING, "benchmarks/real-run.md"],
    "guidance": [
        GUIDANCE_LABELS,
        *GUIDANCE_SCORES.values(),
        GUIDANCE_TRAINING,
        SILVER_MODELS,
    ],
    "errors": ["reports/label-checks.json", "reports/errors.md", "reports/error-kinds.csv"],
    "data": [
        COMPARISON,
        "benchmarks/real-run.md",
        "configs/labels.yaml",
        "configs/splits.yaml",
        "configs/universe.csv",
    ],
    "model": ["configs/train.yaml", "reports/eval-ft.json"],
    "per-label": [COMPARISON],
}


def fingerprint(name: str) -> str:
    digest = hashlib.sha256()
    paths = [path for pattern in SOURCES[name] for path in sorted(ROOT.glob(pattern))]
    if name == "speed":
        # Only the benchmarks the block reads: another model's must not put it out of date.
        paths += benchmark_files("reports/eval-tfidf.json") + benchmark_files(
            "reports/eval-ft.json"
        )
    if name == "variants":
        paths += benchmark_files("reports/eval-ft.json") + benchmark_files(INT8_SCORES)
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()[:12]


def text_mark(body: str) -> str:
    return hashlib.sha256(body.encode()).hexdigest()[:12]


def blocks_of(text: str) -> list[re.Match[str]]:
    matches = list(BLOCK.finditer(text))
    names = [match[1] for match in matches]
    if sorted(names) != sorted(BLOCKS):
        sys.exit(f"README: the blocks should be {sorted(BLOCKS)}, found {sorted(names)}")
    return matches


def render(text: str) -> str:
    """The README with every block written again from the files."""

    def block(match: re.Match[str]) -> str:
        name = match[1]
        body = BLOCKS[name]()
        opening = f"<!-- from-reports:{name} {fingerprint(name)} {text_mark(body)} -->\n"
        return opening + body + "<!-- /from-reports -->"

    blocks_of(text)
    return BLOCK.sub(block, text)


def behind(text: str) -> list[str]:
    """The blocks whose files have changed since they were written."""
    return [match[1] for match in blocks_of(text) if match[SOURCE] != fingerprint(match[1])]


def outside(text: str) -> str:
    """The README without its blocks, code, link addresses, comments and names with digits."""
    text = BLOCK.sub("", text)
    text = re.sub(r"^```.*?^```$", "", text, flags=re.MULTILINE | re.DOTALL)
    # Code in a line is left out unless all of it is a figure.
    text = re.sub(r"`(?!\$?[\d.,]+%?`)[^`\n]*`", "", text)
    text = re.sub(r"\]\([^)\s]*\)", "]", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    for name in NOT_FIGURES:
        text = text.replace(name, "")
    return text


def problems(text: str) -> list[str]:
    result = []
    stale = behind(text)
    for match in blocks_of(text):
        name, body = match[1], match[BODY]
        if match[WRITTEN] != text_mark(body):
            # Also for a block that is behind, which cannot be compared with its files.
            result.append(f"block {name} is not the text the script wrote: run it again")
        if name in stale:
            continue
        expected = BLOCKS[name]()
        if body != expected:
            pairs = zip(body.splitlines(), expected.splitlines(), strict=False)
            line = next((f"'{a}' should be '{b}'" for a, b in pairs if a != b), "lines differ")
            result.append(f"block {name} does not match its files: {line}")
    result += [
        f"a number outside the blocks: {line.strip()}"
        for line in outside(text).splitlines()
        if re.search(r"\d", line)
    ]
    return result


def uncaught_edit(text: str) -> tuple[str | None, int]:
    """Change one digit of every number in turn. The first edit the check lets through, if any."""
    code = [m.span() for m in re.finditer(r"^```.*?^```$", text, re.MULTILINE | re.DOTALL)]
    code += [m.span() for m in re.finditer(r"`[^`\n]*`|\]\([^)\s]*\)|<!--.*?-->", text)]
    blocks = [m.span(BODY) for m in blocks_of(text)]
    checked = 0
    for match in re.finditer(r"\d+", text):
        at = match.start()
        in_block = any(start <= at < end for start, end in blocks)
        if not in_block and any(start <= at < end for start, end in code):
            continue
        edited = text[:at] + str((int(text[at]) + 1) % 10) + text[at + 1 :]
        try:
            caught = bool(problems(edited))
        except SystemExit:
            caught = True
        if not caught:
            return f"editing {match[0]!r} near {text[at - 30 : at + 30]!r} passed", checked
        checked += 1
    return None, checked


def self_test(text: str) -> int:
    """An edited number must fail the check, also when its block is behind its files."""
    # The same README with every block marked as written from other files.
    old = BLOCK.sub(lambda m: m[0].replace(f" {m[SOURCE]} ", f" {'0' * 12} ", 1), text)
    for case, readme in (("", text), (", with every block behind its files", old)):
        if problems(readme):
            sys.exit("self-test: the README must pass the check before numbers are edited")
        passed, checked = uncaught_edit(readme)
        if passed:
            sys.exit(f"self-test{case}: {passed}")
        print(f"self-test: each of {checked} edited numbers failed the check{case}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    modes = parser.add_mutually_exclusive_group()
    for mode in ("check", "self-test", "release"):
        modes.add_argument(f"--{mode}", action="store_true")
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    args = parser.parse_args()
    text = args.readme.read_text(encoding="utf-8")
    if args.self_test:
        return self_test(text)
    if not (args.check or args.release):
        args.readme.write_text(render(text), encoding="utf-8")
        return 0
    wrong = problems(text)
    for problem in wrong:
        print(problem, file=sys.stderr)
    stale = behind(text)
    for name in stale:
        print(
            f"behind its files: block {name}; run scripts/readme_numbers.py and commit the README"
        )
    gaps = re.findall(r"<!-- gap: (.*?) -->", text)
    for gap in gaps:
        print(f"not measured: {gap}")
    if wrong or (args.release and (gaps or stale)):
        return 1
    print("README figures match their files" if not stale else "no edited figure found")
    return 0


if __name__ == "__main__":
    sys.exit(main())

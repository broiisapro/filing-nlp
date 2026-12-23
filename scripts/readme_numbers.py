"""Write the figures in README.md from committed files, and check that they still match.

    uv run python scripts/readme_numbers.py              rewrite the marked blocks
    uv run python scripts/readme_numbers.py --check      fail if the README differs
    uv run python scripts/readme_numbers.py --self-test  show that an edited number fails
    uv run python scripts/readme_numbers.py --release    also fail while something is unmeasured

Every figure sits between `<!-- from-reports:NAME -->` and `<!-- /from-reports -->` and comes
from `reports/`, `configs/`, or `benchmarks/real-run.md` (the sizes of train and validation).
Outside those blocks and code, the README may not hold a number at all. A figure that nobody
has measured is written as "not measured yet" and listed as a gap.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
BLOCK = re.compile(r"(<!-- from-reports:([a-z-]+) -->\n)(.*?)(<!-- /from-reports -->)", re.DOTALL)
# Names with digits in them that are not figures.
NOT_FIGURES = ("8-K/A", "8-K", "Python 3.12", "F1")
NOT_MEASURED = "not measured yet"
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
    """The tables of `reports/comparison.md` for one group of companies."""

    def __init__(self, heading: str) -> None:
        text = section(read("reports/comparison.md"), heading, "reports/comparison.md")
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
                f"reports/comparison.md: {name}, {score} now reads '{row[column]}'. "
                "Rewrite the sentence about it in scripts/readme_numbers.py."
            )
        value, low, high = found(r"(\S+) \((\S+) to (\S+)\)", row[score], "comparison").groups()
        if reading == "ft scores higher" and name == "llm minus ft":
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


def measured_speed() -> list[tuple[str, str, str]]:
    """(device, milliseconds, per second) from benchmarks of the model run on a quiet machine."""
    version = json.loads(read("reports/eval-ft.json"))["model_version"]
    rows = []
    for path in sorted((ROOT / "reports").glob(f"bench-{version}-*.json")):
        bench = json.loads(path.read_text(encoding="utf-8"))
        if bench["busy"] or not bench.get("load_average"):
            continue
        sizes = {entry["batch_size"]: entry for entry in bench["results"]}
        rows.append(
            (
                f"{bench['machine']['processor']} ({bench['device']})",
                f"{sizes[1]['p50_ms']:.0f} ms",
                f"{sizes[32]['documents_per_second']:.0f}",
            )
        )
    return rows


def speed() -> str:
    cost, split = llm_cost()
    measured = measured_speed()
    encoder = measured or [("", NOT_MEASURED, NOT_MEASURED)]
    rows = [[MODELS["tfidf"], NOT_MEASURED, NOT_MEASURED, "no API fee"]]
    rows += [
        [f"{MODELS['ft']}{f', {device}' if device else ''}", ms, rate, "no API fee"]
        for device, ms, rate in encoder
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
    gaps = []
    if not measured:
        gaps.append("speed of the fine-tuned model")
    gaps += ["speed of the TF-IDF baseline", "memory used while serving"]
    return (
        text
        + f"\nMemory used while serving: {NOT_MEASURED}.\n\n"
        + f"The LLM's cost ({split} for the whole test split) is what the same tokens would cost at "
        "API prices, not money paid. It leaves out the tokens its command-line client adds. No "
        "speed is claimed for it.\n" + "".join(f"<!-- gap: {gap} -->\n" for gap in gaps)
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
    "llm-run": llm_run,
    "errors": errors,
    "data": data,
    "model": model,
    "per-label": per_label,
}


def render(text: str) -> str:
    """The README with every block written again from the files."""

    def block(match: re.Match[str]) -> str:
        return match[1] + BLOCKS[match[2]]() + match[4]

    names = [match[2] for match in BLOCK.finditer(text)]
    if sorted(names) != sorted(BLOCKS):
        sys.exit(f"README: the blocks should be {sorted(BLOCKS)}, found {sorted(names)}")
    return BLOCK.sub(block, text)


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
    for old, new in zip(BLOCK.finditer(text), BLOCK.finditer(render(text)), strict=True):
        if old[3] != new[3]:
            pairs = zip(old[3].splitlines(), new[3].splitlines(), strict=False)
            line = next((f"'{a}' should be '{b}'" for a, b in pairs if a != b), "lines differ")
            result.append(f"block {old[2]} does not match its files: {line}")
    result += [
        f"a number outside the blocks: {line.strip()}"
        for line in outside(text).splitlines()
        if re.search(r"\d", line)
    ]
    return result


def self_test(text: str) -> int:
    """Change one digit of every number in turn, and require the check to fail each time."""
    if problems(text):
        sys.exit("self-test: the README must pass the check before numbers are edited")
    code = [m.span() for m in re.finditer(r"^```.*?^```$", text, re.MULTILINE | re.DOTALL)]
    code += [m.span() for m in re.finditer(r"`[^`\n]*`|\]\([^)\s]*\)|<!--.*?-->", text)]
    blocks = [m.span(3) for m in BLOCK.finditer(text)]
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
            sys.exit(f"self-test: editing {match[0]!r} near {text[at - 30 : at + 30]!r} passed")
        checked += 1
    print(f"self-test: each of {checked} edited numbers failed the check")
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
    gaps = re.findall(r"<!-- gap: (.*?) -->", text)
    for gap in gaps:
        print(f"not measured: {gap}")
    if wrong or (args.release and gaps):
        return 1
    print("README figures match their files")
    return 0


if __name__ == "__main__":
    sys.exit(main())

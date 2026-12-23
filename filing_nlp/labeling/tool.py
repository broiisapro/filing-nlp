"""`filing-nlp label-tool`: label press releases by hand, one at a time.

The sample is drawn on the first run and stays as it is. Every answer is saved at once, so the
tool can be closed at any point and goes on from there.
"""

import argparse
import fcntl
import pydoc
import re
import sys
import webbrowser
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from filing_nlp.cli import CORPUS
from filing_nlp.corpus.guidance import GUIDANCE_NAME, read_releases
from filing_nlp.labeling import release_list
from filing_nlp.labeling.guidance import LABELS, RULES

LETTERS = {label[0]: label for label in LABELS}
KEYS = (
    "  ".join(f"[{letter}] {label}" for letter, label in LETTERS.items())
    + "\n[b] back  [f] full text  [o] open at SEC  [?] what the labels mean  [q] quit"
)

_STRONG = re.compile(
    r"outlook|guidance|reaffirm|reiterat|\brais(?:e|es|ed|ing)\b|\blower(?:s|ed|ing)\b"
    r"|withdr[ae]w",
    re.IGNORECASE,
)
_WEAK = re.compile(r"expect|anticipat|forecast|project|full[- ]year", re.IGNORECASE)
_LEGAL = re.compile(r"forward-looking|safe harbor|private securities", re.IGNORECASE)
START_LINES = 6
PASSAGES = 14
LINES_AFTER = 3  # a heading such as "Outlook" says little without what follows
WIDTH = 500


def _printable(text: str) -> str:
    """Without characters that could move the cursor or change the terminal."""
    return "".join(char for char in text if char.isprintable() or char in "\n\t")


def _cut(line: str, middle: int = 0) -> str:
    if len(line) <= WIDTH:
        return line
    start = min(max(0, middle - WIDTH // 2), len(line) - WIDTH)
    end = start + WIDTH
    return ("… " if start else "") + line[start:end] + (" …" if end < len(line) else "")


def passages(text: str) -> tuple[list[str], int]:
    """The parts of a release that mention a forecast, in order, and how many more there are.

    They only help to find the place. Nothing here suggests a label.
    """
    lines = text.split("\n")
    hits: list[tuple[int, int, int]] = []  # how weak, which line, where in the line
    for number, line in enumerate(lines):
        strong = _STRONG.search(line)
        if found := strong or _WEAK.search(line):
            rank = 2 if _LEGAL.search(line) else 0 if strong else 1
            hits.append((rank, number, found.start()))
    chosen = sorted(hits)[:PASSAGES]
    shown = {number: _cut(lines[number], place) for _, number, place in chosen}
    for rank, number, _ in chosen:
        if rank == 0:
            for after in range(number + 1, min(number + 1 + LINES_AFTER, len(lines))):
                shown.setdefault(after, _cut(lines[after]))
    parts: list[str] = []
    for number in sorted(shown):
        if number - 1 in shown:
            parts[-1] += "\n" + shown[number]
        else:
            parts.append(shown[number])
    return parts, len(hits) - len(chosen)


def describe(release: dict[str, Any], number: int, of: int, answered: int) -> str:
    text = _printable(release["text"])
    parts, more = passages(text)
    start = "\n".join(_cut(line) for line in text.split("\n")[:START_LINES])
    found = "\n\n".join(parts) or "Nothing found by keyword. Look at the full text [f]."
    rest = f"\n\n{more} more places mention a forecast: see the full text [f]." if more else ""
    return (
        f"\n{'=' * 78}\n{number} of {of} · {answered} answered\n"
        f"{release['company']} · {release['acceptance_ts']:%Y-%m-%d}\n{release['url']}\n"
        f"\n--- start\n{start}\n\n--- on the forecast\n{found}{rest}\n"
    )


def meanings() -> str:
    labels = "\n".join(f"  {label}: {meaning}" for label, meaning in LABELS.items())
    return labels + "\n" + "\n".join(f"  - {rule}" for rule in RULES)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def label_all(
    releases: list[dict[str, Any]],
    answers: dict[str, release_list.Answer],
    save: Callable[[], None],
    most: int | None = None,
) -> None:
    """Ask about each release until all are answered, `most` answers are given or it is closed."""

    def first_open() -> int:
        """The first release without an answer, or the number of releases."""
        open_ = (i for i, r in enumerate(releases) if r["accession"] not in answers)
        return next(open_, len(releases))

    at, given = first_open(), 0
    show = True
    while most is None or given < most:
        done = at == len(releases)
        if done:
            print(f"\nAll {len(releases)} are answered. [b] back  [q] quit")
        else:
            release = releases[at]
            before = answers.get(release["accession"])
            if show:
                print(describe(release, at + 1, len(releases), len(answers)))
            print(KEYS)
            if before:
                print(f"Your answer: {before.label}. Press Enter to keep it.")
        show = False
        reply = input("> ").strip().lower()
        if reply == "q":
            return
        if reply == "b":
            if at == 0:
                print("This is the first one.")
            else:
                at, show = at - 1, True
        elif done:
            continue
        elif reply == "f":
            pydoc.pager(_printable(release["text"]))
        elif reply == "o":
            webbrowser.open(release["url"])
        elif reply == "?":
            print(meanings())
        elif label := LETTERS.get(reply) or (reply if reply in LABELS else None):
            answers[release["accession"]] = release_list.Answer(release["accession"], label, _now())
            save()
            print(f"Saved: {label}")
            at, show, given = first_open(), True, given + 1
        elif reply == "" and before:
            at, show = first_open(), True
        else:
            print(f"Not one of the choices: {reply!r}")


def _open_sample(
    args: argparse.Namespace, releases: pl.DataFrame, out: Path
) -> release_list.Sample:
    path = release_list.sample_path(out)
    if not path.is_file():
        if out.exists():
            raise release_list.SampleError(
                f"{out} has answers but {path}, the list of releases, is missing"
            )
        sample = release_list.draw(
            releases, args.sample, release_list.SEED if args.seed is None else args.seed
        )
        release_list.write_sample(sample, path)
        print(f"{len(sample.releases)} releases drawn: {path}")
        return sample
    sample = release_list.read_sample(path)
    if len(sample.releases) != args.sample:
        raise release_list.SampleError(
            f"{path} was drawn with {len(sample.releases)} releases and stays that way, "
            f"so use --sample {len(sample.releases)}"
        )
    if args.seed not in (None, sample.seed):
        raise release_list.SampleError(
            f"{path} was drawn with seed {sample.seed} and stays that way"
        )
    return sample


@contextmanager
def _only_one(path: Path) -> Iterator[None]:
    """Two open tools would each save over the other's answers."""
    with path.open(encoding="utf-8") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise release_list.SampleError("the tool is already open on these releases") from None
        yield


def _label(args: argparse.Namespace) -> None:
    # The releases are written beside the 8-K corpus, whose path is the option's default.
    source = Path(args.data) / GUIDANCE_NAME if args.corpus == CORPUS else Path(args.corpus)
    out = Path(args.out)
    if out.suffix != ".jsonl":
        raise release_list.SampleError(f"--out must end in .jsonl, not {out.name!r}")
    everything = read_releases(source)
    sample = _open_sample(args, everything, out)
    releases = release_list.texts_in_order(sample, everything)
    with _only_one(release_list.sample_path(out)):
        answers = release_list.read_answers(sample, out) if out.exists() else {}
        try:
            label_all(
                releases,
                answers,
                lambda: release_list.write_answers(answers, sample, out),
                args.limit,
            )
        except (EOFError, KeyboardInterrupt):
            print()
        print(f"{len(answers)} of {len(releases)} answered, saved in {out}")


def run(args: argparse.Namespace) -> int:
    if args.task != "guidance":
        print(f"label-tool: --task {args.task} needs no labelling by hand", file=sys.stderr)
        return 2
    try:
        _label(args)
    except (OSError, ValueError, pl.exceptions.PolarsError) as error:
        print(f"label-tool failed: {error}", file=sys.stderr)
        return 1
    return 0

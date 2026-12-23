"""Labels for the listed test releases, made by a language model, to score guidance models by.

Two passes label each release on their own. Where they differ, a third reading sees both
answers and reasons and settles it. The labels are for scoring only: nothing is trained or
tuned on them, and releases of the training split are refused.

    python -m filing_nlp.llm.release_labels first --max-calls N --recordings DIR/first
    python -m filing_nlp.llm.release_labels second --max-calls N --recordings DIR/second
    python -m filing_nlp.llm.release_labels settled --max-calls N --recordings DIR/settled
    python -m filing_nlp.llm.release_labels labels --recordings DIR --out labels.jsonl

The first three ask the command in `LLM_COMMAND` for the model in `LLM_MODEL`, save each answer
as it arrives and ask only about releases without one. After a usage limit they can be run by
`filing_nlp.llm.resume`. `labels` needs no client: it reads the saved answers.

`--trial N` takes N test releases that are not listed, to try the prompt on. Keep their answers
in a folder of their own.
"""

import argparse
import dataclasses
import hashlib
import json
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, ValidationError
from sklearn.metrics import cohen_kappa_score

from filing_nlp.cli import CORPUS, positive
from filing_nlp.corpus.guidance import read_releases
from filing_nlp.llm import silver
from filing_nlp.llm.provider import COMMAND_VAR, ProviderError
from filing_nlp.llm.recordings import RecordingError, Recordings
from filing_nlp.models.llm_zero_shot import Filing, Stop, live, one_model, replay

PROMPT_PATH = Path(__file__).resolve().parents[2] / "configs" / "prompts" / "release_labels.yaml"
PASSES = ("first", "second")
SETTLED = "settled"
LABELLED_BY = "language model"
NO_ANSWER = "no readable answer"

_FENCE = re.compile(r"\A```[a-z]*\s*(.*?)\s*```\Z", re.DOTALL)


def load_prompts(path: Path | None = None) -> tuple[silver.Prompt, silver.Prompt]:
    """The prompt of the two passes, and that of the third reading."""
    content = yaml.safe_load((path or PROMPT_PATH).read_text(encoding="utf-8"))
    settle_system, settle_user = content.pop("settle_system"), content.pop("settle_user")
    asked = silver.Prompt(**content)
    settle = dataclasses.replace(
        asked, system=f"{asked.system}\n{settle_system}", user=f"{settle_user}\n{asked.user}"
    )
    return asked, settle


class _Reply(BaseModel):
    model_config = ConfigDict(strict=True)

    reason: str
    label: str


def parse_reply(text: str) -> tuple[str, str] | None:
    """The label and the reason in a reply, or None if either cannot be read."""
    text = text.strip()
    if fenced := _FENCE.match(text):
        text = fenced[1]
    try:
        reply = _Reply.model_validate_json(text)
    except ValidationError:
        return None
    label, reason = reply.label.strip().lower(), " ".join(reply.reason.split())
    return (label, reason) if label in silver.LABELS and reason else None


class _Listed(BaseModel):
    accession: str
    text_sha256: str


class _List(BaseModel):
    releases: list[_Listed]


def _order(seed: str, accession: str) -> str:
    return hashlib.sha256(f"{seed}:{accession}".encode()).hexdigest()


def chosen_releases(path: Path, trial: int | None) -> pl.DataFrame:
    """The listed releases, or `trial` others of the test split. Never any of the training split."""
    releases = read_releases(path)
    listed = silver.listed_releases(releases, silver.LIST_PATH)
    if set(listed["split"]) != {"test"}:
        raise Stop(f"{silver.LIST_PATH} must list only releases of the test split")
    wanted = _List.model_validate_json(silver.LIST_PATH.read_bytes()).releases
    changed = sum(
        hashlib.sha256(text.encode()).hexdigest() != release.text_sha256
        for release, text in zip(wanted, listed["text"], strict=True)
    )
    if changed:
        raise Stop(f"the text of {changed} listed releases changed since the list was drawn")
    if trial is None:
        return listed
    others = releases.filter(
        (pl.col("split") == "test") & ~pl.col("accession").is_in(listed["accession"].to_list())
    )
    rows = {accession: row for row, accession in enumerate(others["accession"])}
    drawn = sorted(rows, key=lambda accession: _order("trial", accession))[:trial]
    return others[[rows[accession] for accession in drawn]]


def _filings(releases: pl.DataFrame, prompt: silver.Prompt) -> list[Filing]:
    return [
        Filing(row["accession"], row["split"], *prompt.messages(row["text"]))
        for row in releases.iter_rows(named=True)
    ]


def _answers(
    folder: Path, filings: list[Filing], prompt: silver.Prompt
) -> tuple[dict[str, tuple[str, str] | None], str]:
    """The saved answers of one step, by accession, and the model that gave them."""
    recordings = Recordings.load(folder, prompt.hash)
    missing = sum(filing.accession not in recordings for filing in filings)
    if missing:
        raise Stop(f"{missing} of {len(filings)} releases have no answer in {folder}")
    replies = {filing.accession: parse_reply(replay(recordings, filing).text) for filing in filings}
    models = {recordings.records[filing.accession].model for filing in filings}
    one_model(models)
    return replies, "".join(models)


@dataclass(frozen=True)
class Readings:
    """What the two passes said, and which releases they differ on."""

    first: dict[str, tuple[str, str] | None]
    second: dict[str, tuple[str, str] | None]
    differ: list[str]


def read_passes(releases: pl.DataFrame, root: Path, prompt: silver.Prompt) -> Readings:
    filings = _filings(releases, prompt)
    (first, one), (second, other) = (_answers(root / step, filings, prompt) for step in PASSES)
    if filings and one == other:
        raise Stop("both passes were answered by the same model; they must be two")

    def agreed(accession: str) -> bool:
        a, b = first[accession], second[accession]
        return a is not None and b is not None and a[0] == b[0]

    return Readings(first, second, [f.accession for f in filings if not agreed(f.accession)])


def _shown(answer: tuple[str, str] | None) -> str:
    if answer is None:
        return NO_ANSWER
    label, reason = answer
    return f"{label}. {reason.replace('{', '(').replace('}', ')')}"


def settle_filings(
    releases: pl.DataFrame, readings: Readings, prompt: silver.Prompt
) -> list[Filing]:
    """The releases the passes differ on, each with both answers, in an order of its own."""
    filings = []
    for row in releases.filter(pl.col("accession").is_in(readings.differ)).iter_rows(named=True):
        accession = row["accession"]
        pair = [readings.first[accession], readings.second[accession]]
        if int(_order("order", accession), 16) % 2:
            pair.reverse()  # so that neither pass is always the first one read
        user = prompt.user.replace("{answer_a}", _shown(pair[0]))
        user = user.replace("{answer_b}", _shown(pair[1]))
        messages, cut = dataclasses.replace(prompt, user=user).messages(row["text"])
        filings.append(Filing(accession, row["split"], messages, cut))
    return filings


def _ask(args: argparse.Namespace) -> None:
    folder = Path(args.recordings)
    if folder.name != args.step:
        raise Stop(f"the answers of this step go in a folder named {args.step}, not {folder.name}")
    if not os.environ.get(COMMAND_VAR, "").strip():
        raise Stop(f"these labels are asked from the command in {COMMAND_VAR}, which is not set")
    asked, settle = load_prompts()
    releases = chosen_releases(silver._releases_path(args.corpus), args.trial)
    if args.step == SETTLED:
        prompt = settle
        filings = settle_filings(releases, read_passes(releases, folder.parent, asked), settle)
    else:
        prompt, filings = asked, _filings(releases, asked)
    calls, refused = live(
        filings,
        folder,
        prompt,
        args.max_calls,
        readable=lambda reply: parse_reply(reply) is not None,
    )
    print(f"{calls} requests sent, {refused} refused by the server")
    said, _ = _answers(folder, filings, prompt) if filings else ({}, "")
    print(f"{len(filings)} releases answered, {list(said.values()).count(None)} unreadable")


def _labels(args: argparse.Namespace) -> None:
    root = Path(args.recordings)
    asked, settle = load_prompts()
    releases = chosen_releases(silver._releases_path(args.corpus), args.trial)
    readings = read_passes(releases, root, asked)
    third: dict[str, tuple[str, str] | None] = {}
    if readings.differ:
        filings = settle_filings(releases, readings, settle)
        saved = Recordings.load(root / SETTLED, settle.hash)
        if missing := sum(filing.accession not in saved for filing in filings):
            raise Stop(f"{missing} releases still to be settled")
        third, _ = _answers(root / SETTLED, filings, settle)
        if unreadable := [accession for accession, answer in third.items() if answer is None]:
            raise Stop(
                f"{len(unreadable)} releases have no readable third answer, such as {unreadable[0]}"
            )

    rows = []
    for accession in releases["accession"]:
        first, second = readings.first[accession], readings.second[accession]
        final = third.get(accession, first)
        assert final is not None  # agreed or settled, and a settled answer was checked above
        rows.append(
            {
                "accession": accession,
                "label": final[0],
                "labelled_by": LABELLED_BY,
                "settled": accession in third,
                "reason": final[1],
                "first_label": first[0] if first else None,
                "first_reason": first[1] if first else None,
                "second_label": second[0] if second else None,
                "second_reason": second[1] if second else None,
            }
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")

    agreed = len(rows) - len(readings.differ)
    one = [row["first_label"] or NO_ANSWER for row in rows]
    other = [row["second_label"] or NO_ANSWER for row in rows]
    # With one label throughout, agreement by chance is certain and kappa has no value.
    kappa = f"{cohen_kappa_score(one, other):.3f}" if len({*one, *other}) > 1 else "not defined"
    print(f"{len(rows)} releases written to {out}")
    print(f"the two passes agree on {agreed} of {len(rows)} ({agreed / len(rows):.1%})")
    print(f"Cohen's kappa {kappa}; {len(readings.differ)} settled by the third reading")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m filing_nlp.llm.release_labels")
    steps = parser.add_subparsers(dest="step", required=True)
    for step in (*PASSES, SETTLED, "labels"):
        one = steps.add_parser(step)
        one.add_argument("--corpus", default=CORPUS, help="the press releases")
        one.add_argument("--recordings", required=True, help="where the answers are saved")
        one.add_argument("--trial", type=positive, help="test releases that are not listed")
        if step == "labels":
            one.add_argument("--out", required=True)
        else:
            one.add_argument("--max-calls", type=positive, required=True)
    args = parser.parse_args(argv)
    try:
        if args.step == "labels":
            _labels(args)
        else:
            _ask(args)
    except (
        Stop,
        OSError,
        ValueError,
        ProviderError,
        RecordingError,
        pl.exceptions.PolarsError,
    ) as error:
        print(f"release_labels: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

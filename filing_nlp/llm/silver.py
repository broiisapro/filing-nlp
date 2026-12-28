"""`filing-nlp predict-llm --task guidance`: silver labels for the guidance task.

`--split train` labels up to 3,000 press releases to train on. They come from before 2024:
the later ones are what the listed test releases are drawn from, and a model must not be
trained on what it is scored on. `--limit N` asks for that many instead.

`--split test`, the command's default, labels the listed test releases, to compare these
labels with the ones the models are scored by. Their answers are kept apart.

Modes, recordings and `--max-calls` work as for the 8-K task. Labels to train on may come
from a server set up with `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`, or from the command
in `LLM_COMMAND` with `LLM_MODEL`. The terms of the model and the terms of the service it
is called through both have to allow training on its answers.

Either may offer the models of several makers, so for `--split train` only the models listed
in `configs/silver-models.yaml` are taken: the one asked for, the one a reply reports, and
the one saved answers came from. Labels for the listed test releases are not taken from a
command.
"""

import argparse
import hashlib
import json
import os
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from filing_nlp.cli import CORPUS
from filing_nlp.corpus.guidance import GUIDANCE_NAME, read_releases
from filing_nlp.interfaces import Completion, Message
from filing_nlp.labeling.release_list import LIST_NAME
from filing_nlp.llm.provider import COMMAND_VAR, MODEL_VAR, MockProvider, RunOver
from filing_nlp.llm.recordings import Recordings
from filing_nlp.models.llm_zero_shot import (
    RESPONSE_FORMAT,
    Filing,
    Stop,
    live,
    one_model,
    replay,
    unanswered,
    version_name,
)

LABELS = ("raised", "lowered", "maintained", "initiated", "none")
MODEL_NAME = "llm-silver"
SAMPLE = 3000
# Releases from this year on are what the listed test releases may be drawn from.
LISTED_FROM_YEAR = 2024
PROMPT_PATH = Path(__file__).resolve().parents[2] / "configs" / "prompts" / "guidance.yaml"
# Where each split's answers are kept, so that the two never mix.
FOLDERS = {
    "train": Path("recordings") / "guidance",
    "test": Path("recordings") / "guidance-test-releases",
}
# The list of those releases, written by `label-tool`.
LIST_PATH = Path("data") / "labels" / LIST_NAME
MOCK_REPLY = '{"label": "none"}'
TERMS_NOTE = (
    "Training on these answers has to be allowed by the terms of the model and of the "
    "service it is called through."
)
# The models whose answers may be trained on.
MODELS_PATH = Path(__file__).resolve().parents[2] / "configs" / "silver-models.yaml"

_PIECE = re.compile(r"\w{1,8}|[^\w\s]")
_FENCE = re.compile(r"\A```[a-z]*\s*(.*?)\s*```\Z", re.DOTALL)


def count_pieces(text: str) -> int:
    return len(_PIECE.findall(text))


def _first_pieces(text: str, size: int) -> str:
    for number, piece in enumerate(_PIECE.finditer(text)):
        if number == size:
            return text[: piece.start()].rstrip()
    return text


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str
    cut_note: str
    max_pieces: int
    head_pieces: int
    passages: list[str]  # patterns, the most telling first
    context_lines: int
    request: dict[str, Any]

    @property
    def hash(self) -> str:
        parts = [
            self.system,
            self.user,
            self.cut_note,
            self.max_pieces,
            self.head_pieces,
            self.passages,
            self.context_lines,
            _PIECE.pattern,
            RESPONSE_FORMAT,
            self.request,
        ]
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def excerpt(self, text: str) -> tuple[str, bool]:
        """The start of a long release and the passages about its outlook, in their order."""
        if count_pieces(text) <= self.max_pieces:
            return text, False
        lines = text.split("\n")
        sizes = [count_pieces(line) for line in lines]
        kept: dict[int, str] = {}
        room = self.max_pieces

        def keep(number: int, limit: int) -> int:
            """Add one line, or the part of it that fits. Returns the pieces it took."""
            if number in kept or limit <= 0:
                return 0
            kept[number] = _first_pieces(lines[number], limit)
            return min(sizes[number], limit)

        head = self.head_pieces
        for number in range(len(lines)):
            if head <= 0:
                break
            taken = keep(number, head)
            head -= taken
            room -= taken
        for pattern in self.passages:
            found = re.compile(pattern, re.IGNORECASE)
            for hit, line in enumerate(lines):
                if room <= 0 or not found.search(line):
                    continue
                # The line that was found comes first, so that it is kept when room runs out.
                after = range(hit, min(hit + self.context_lines + 1, len(lines)))
                for number in (*after, *range(max(hit - 2, 0), hit)):
                    room -= keep(number, room)

        parts: list[str] = []
        previous = -1
        for number in sorted(kept):
            if number != previous + 1:
                parts.append(self.cut_note)
            parts.append(kept[number])
            previous = number
        if previous != len(lines) - 1 or kept[previous] != lines[previous]:
            parts.append(self.cut_note)
        return "\n".join(parts), True

    def messages(self, text: str) -> tuple[list[Message], bool]:
        """The messages for one release, and whether it had to be cut."""
        text, cut = self.excerpt(text)
        messages: list[Message] = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user.replace("{text}", text)},
        ]
        return messages, cut


def load_prompt(path: Path | None = None) -> Prompt:
    return Prompt(**yaml.safe_load((path or PROMPT_PATH).read_text(encoding="utf-8")))


class _Answer(BaseModel):
    model_config = ConfigDict(strict=True)

    label: str


class _Models(BaseModel):
    models: list[str] | None = None


def allowed_models() -> frozenset[str]:
    """The names in `MODELS_PATH`, case folded. No file, or no names in it, allows none."""
    if not MODELS_PATH.exists():
        return frozenset()
    try:
        content = yaml.safe_load(MODELS_PATH.read_text(encoding="utf-8"))
        names = _Models.model_validate(content or {}).models or []
    except (yaml.YAMLError, ValidationError) as error:
        raise Stop(f"{MODELS_PATH} is not a list of models: {error}") from None
    return frozenset(name.casefold() for name in names)


def _refusal(model: str, allowed: frozenset[str]) -> str | None:
    """Why this model's answers cannot be training labels, or None if they can."""
    if model.casefold() in allowed:
        return None
    return f"{model!r} is not a model listed in {MODELS_PATH}, so its answers are not trained on"


def parse_label(text: str) -> str | None:
    """The label in a reply, or None if it cannot be read."""
    text = text.strip()
    if fenced := _FENCE.match(text):
        text = fenced[1]
    try:
        label = _Answer.model_validate_json(text).label.strip().lower()
    except ValidationError:
        return None
    return label if label in LABELS else None


def silver_sample(releases: pl.DataFrame, size: int, seed: int) -> pl.DataFrame:
    """`size` releases to train on, spread over the splits, the companies and the years.

    None of them could be drawn for the list of test releases: a release is left out if it is
    in the test split or from `LISTED_FROM_YEAR` or later, whichever says so.
    """
    usable = releases.filter(
        (pl.col("split") != "test") & (pl.col("acceptance_ts").dt.year() < LISTED_FROM_YEAR)
    ).sort("split", "cik", "acceptance_ts", "accession")
    if size >= usable.height:
        return usable
    # One from each of `size` equal blocks, so like releases get their share to within one.
    chance = random.Random(seed)
    step = usable.height / size
    rows: list[int] = []
    for block in range(size):
        row = int((block + chance.random()) * step)
        # Two blocks can share the release on their border. The second then takes the next one.
        rows.append(max(row, rows[-1] + 1) if rows else row)
    return usable[rows]


class _Listed(BaseModel):
    accession: str


class _List(BaseModel):
    releases: list[_Listed]


def listed_releases(releases: pl.DataFrame, path: Path) -> pl.DataFrame:
    """The listed test releases, in the order they are listed."""
    if not path.exists():
        raise Stop(
            f"there is no list of test releases at {path}: `filing-nlp label-tool` "
            "writes it. For labels to train on, pass --split train"
        )
    try:
        wanted = [
            listed.accession for listed in _List.model_validate_json(path.read_bytes()).releases
        ]
    except ValidationError as error:
        raise Stop(f"{path} is not a list of releases: {error}") from None
    rows = {accession: row for row, accession in enumerate(releases["accession"])}
    missing = sum(accession not in rows for accession in wanted)
    if missing:
        raise Stop(f"{missing} of the {len(wanted)} releases listed in {path} have no text here")
    return releases[[rows[accession] for accession in wanted]]


def _chosen(args: argparse.Namespace, path: Path) -> pl.DataFrame:
    if args.split == "validation":
        raise Stop("for labels to train on pass --split train, which includes the validation ones")
    releases = read_releases(path)
    if args.split == "test":
        if args.limit is not None:
            raise Stop("--limit is for --split train: every listed release needs an answer")
        return listed_releases(releases, LIST_PATH)
    sample = silver_sample(releases, args.limit or SAMPLE, args.seed or 0)
    if sample.is_empty():
        raise Stop(f"no releases from before {LISTED_FROM_YEAR} in {path}")
    return sample


def _releases_path(corpus: str) -> Path:
    # The command's default names the 8-K corpus; the releases are written beside it.
    return Path(CORPUS).with_name(GUIDANCE_NAME) if corpus == CORPUS else Path(corpus)


def run_silver(args: argparse.Namespace, say: Callable[[str], None]) -> None:
    prompt = load_prompt()
    chosen = _chosen(args, _releases_path(args.corpus))
    releases = [
        Filing(row["accession"], row["split"], *prompt.messages(row["text"]))
        for row in chosen.iter_rows(named=True)
    ]
    folder = Path(args.recordings or FOLDERS[args.split])
    trained_on = args.split == "train"  # the listed test releases are only compared with
    allowed = allowed_models() if trained_on else frozenset()

    def check(reply: Completion) -> None:
        if trained_on and (why := _refusal(reply.model, allowed)):
            raise RunOver(why)

    if args.mode == "mock":
        mock = MockProvider(MOCK_REPLY)
        replies = [mock.complete(release.messages, RESPONSE_FORMAT).text for release in releases]
        version = version_name("llm-mock", prompt.hash)
        say("Mock mode: these answers come from no model.")
        sent = sum(len(message["content"]) for release in releases for message in release.messages)
        say(
            f"A live run over these releases makes {len(releases):,} calls with {sent:,} characters"
        )
    else:
        if args.mode == "live":
            if not trained_on and os.environ.get(COMMAND_VAR, "").strip():
                raise Stop(
                    "labels for the listed test releases are not taken from the command in "
                    f"{COMMAND_VAR}. Unset it"
                )
            model = os.environ.get(MODEL_VAR, "").strip()  # if unset, `live` says so
            if trained_on and model and (why := _refusal(model, allowed)):
                raise Stop(f"{why}. Name a listed model in {MODEL_VAR}")
            if trained_on:
                say(TERMS_NOTE)
            calls, refused = live(
                releases,
                folder,
                prompt,
                args.max_calls,
                readable=lambda reply: parse_label(reply) is not None,
                check=check,
            )
            say(f"{calls} requests sent, {refused} refused by the server")
        recordings = Recordings.load(folder, prompt.hash)
        missing = sum(release.accession not in recordings for release in releases)
        if missing:
            raise Stop(f"{unanswered(releases, len(releases) - missing)} in {folder}")
        replies = [replay(recordings, release).text for release in releases]
        used = [recordings.records[release.accession] for release in releases]
        models = {record.model for record in used}
        for model in sorted(models):
            if trained_on and (why := _refusal(model, allowed)):
                raise Stop(f"{why}; they are in {folder}")
        one_model(models)
        made_up = sum(record.made_up for record in used)
        version = version_name("llm-made-up" if made_up else "llm", *sorted(models), prompt.hash)
        if made_up:
            say(f"Warning: {made_up} answers are made up. These are not results.")

    labels = [parse_label(reply) for reply in replies]
    df = pl.DataFrame(
        {
            "accession": [release.accession for release in releases],
            "model": [MODEL_NAME] * len(releases),
            "model_version": [version] * len(releases),
            "split": [release.split for release in releases],
            "label": labels,
        },
        schema_overrides={"label": pl.String},
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(args.out)
    say(f"{len(releases)} releases written to {args.out}")
    say(f"{labels.count(None)} unreadable answers, left without a label")
    say(f"{sum(release.cut for release in releases)} releases were cut to fit")

"""`filing-nlp predict-llm`: the zero-shot LLM baseline, one call per filing.

The default mode replays recorded answers and needs no key. `live` calls the model, saves
each answer as it arrives and skips filings already answered, so a stopped run continues
where it stopped. `mock` answers from a fixed reply, to try a command without paying.

An answer that cannot be read is an abstention: the filing stays in the results with no
labels. A filing with no answer at all is not an abstention, and no file is written.
"""

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from filing_nlp import schemas
from filing_nlp.interfaces import Completion, LLMProvider, Message
from filing_nlp.llm.provider import (
    CallLimitReached,
    LiveProvider,
    LiveSettings,
    MockProvider,
    ProviderError,
)
from filing_nlp.llm.recordings import (
    DEFAULT_FOLDER,
    Record,
    RecordingError,
    Recordings,
    RecordingWriter,
)

MODEL_NAME = "llm"
PROMPT_PATH = Path(__file__).resolve().parents[2] / "configs" / "prompts" / "events.yaml"
RESPONSE_FORMAT: dict[str, Any] = {"type": "json_object"}
MOCK_REPLY = '{"labels": ["other"]}'
# A request the server will not take for this one filing, such as a content rule.
REFUSED = frozenset({400, 413, 422})
# The key, the balance or the address is wrong: no later request will fare better.
FATAL = frozenset({401, 402, 403, 404})
FAILURES_IN_A_ROW = 5
# If most of the first answers cannot be read, the model or the reply limit is wrong, and
# paying for the rest would only record a baseline that abstains.
CHECK_AFTER = 20

# A word, up to 8 letters of one, or a punctuation mark.
_PIECE = re.compile(r"\w{1,8}|[^\w\s]")
_FENCE = re.compile(r"\A```[a-z]*\s*(.*?)\s*```\Z", re.DOTALL)
_ITEM = re.compile(r"(?:item[ _]?)?([1-9])[._]([0-9]{2})")
_EXHIBITS = "9.01"  # left out of the label set, so naming it is harmless


class Stop(Exception):
    """The run cannot go on; the message says why."""


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str
    cut_note: str
    max_pieces: int
    tail_pieces: int

    @property
    def hash(self) -> str:
        parts = [
            self.system,
            self.user,
            self.cut_note,
            self.max_pieces,
            self.tail_pieces,
            _PIECE.pattern,
            RESPONSE_FORMAT,
        ]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    def messages(self, text: str) -> tuple[list[Message], bool]:
        """The messages for one filing, and whether its text had to be cut."""
        pieces = [match.start() for match in _PIECE.finditer(text)]
        cut = len(pieces) > self.max_pieces
        if cut:
            head = text[: pieces[self.max_pieces - self.tail_pieces]].rstrip()
            tail = text[pieces[-self.tail_pieces] :]
            text = f"{head}\n{self.cut_note}\n{tail}"
        messages: list[Message] = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user.replace("{text}", text)},
        ]
        return messages, cut


def load_prompt(path: Path | None = None) -> Prompt:
    content = yaml.safe_load((path or PROMPT_PATH).read_text(encoding="utf-8"))
    lines = "\n".join(
        f"{label.key} ({f'Item {label.code}' if label.code else 'no single item'}): {label.title}"
        for label in schemas.load_labels()
    )
    return Prompt(
        system=content["system"].replace("{labels}", lines),
        user=content["user"],
        cut_note=content["cut_note"],
        max_pieces=content["max_pieces"],
        tail_pieces=content["tail_pieces"],
    )


class _Answer(BaseModel):
    model_config = ConfigDict(strict=True)

    labels: list[str]


def parse_answer(text: str) -> set[str] | None:
    """The labels in a reply, or None if it cannot be read.

    A code such as "2.02" is read as its label. Anything else that is not a label makes
    the whole reply unreadable.
    """
    text = text.strip()
    if fenced := _FENCE.match(text):
        text = fenced[1]
    try:
        named = _Answer.model_validate_json(text).labels
    except ValidationError:
        return None

    keys = set(schemas.label_keys())
    found = set()
    for name in (name.strip().lower() for name in named):
        if name not in keys and (item := _ITEM.fullmatch(name)):
            if f"{item[1]}.{item[2]}" == _EXHIBITS:
                continue
            name = f"item_{item[1]}_{item[2]}"
        if name not in keys:
            return None
        found.add(name)
    return found


@dataclass(frozen=True)
class _Filing:
    accession: str
    split: str
    messages: list[Message]
    cut: bool


def _one_model(models: set[str]) -> None:
    if len(models) > 1:
        raise Stop(
            f"the recordings hold answers from more than one model ({', '.join(sorted(models))}); "
            "keep one in the folder"
        )


def _replay(recordings: Recordings, filing: _Filing) -> Completion:
    return recordings.provider(filing.accession).complete(filing.messages, RESPONSE_FORMAT)


def _paid(recordings: Recordings) -> dict[str, Record]:
    """Answers a model really gave. Made-up ones never stand in for a call."""
    return {key: record for key, record in recordings.records.items() if not record.made_up}


def _unanswered(filings: list[_Filing], answered: int) -> str:
    return f"{len(filings) - answered} of {len(filings)} filings still have no answer"


def _call(
    filings: list[_Filing],
    provider: LLMProvider,
    writer: RecordingWriter,
    models: set[str],
    some_answered: bool,
) -> int:
    """Ask about each filing and save what comes back. Returns how many were refused."""
    refused: list[_Filing] = []
    failed = in_a_row = answered = unreadable = 0
    last_problem = ""
    for number, filing in enumerate(filings, 1):
        try:
            completion = provider.complete(filing.messages, RESPONSE_FORMAT)
        except CallLimitReached as error:
            raise Stop(f"{error}; run again to continue") from None
        except ProviderError as error:
            if error.status in FATAL:
                raise Stop(str(error)) from None
            last_problem = str(error)
            in_a_row += 1
            if error.status in REFUSED:
                refused.append(filing)
            else:
                failed += 1
            if in_a_row == FAILURES_IN_A_ROW:
                raise Stop(
                    f"{in_a_row} requests failed in a row; the last: {last_problem}"
                ) from None
            continue
        in_a_row = 0
        some_answered = True
        writer.add(filing.accession, filing.messages, RESPONSE_FORMAT, completion)
        models.add(completion.model)
        _one_model(models)
        answered += 1
        unreadable += parse_answer(completion.text) is None
        if answered == CHECK_AFTER and unreadable > CHECK_AFTER // 2:
            raise Stop(
                f"{unreadable} of the first {answered} answers could not be read; "
                "look at the recordings before paying for more"
            )
        if number % 100 == 0:
            print(f"{number} of {len(filings)} asked", file=sys.stderr)

    # A refusal counts as an abstention only once the server has shown it takes others.
    if refused and some_answered:
        empty = Completion("", 0, 0, next(iter(models)))
        for filing in refused:
            writer.add(filing.accession, filing.messages, RESPONSE_FORMAT, empty)
    elif refused:
        failed += len(refused)
    if failed:
        raise Stop(f"{failed} requests failed; the last: {last_problem}. Run again to retry them")
    return len(refused)


def _live(filings: list[_Filing], folder: Path, prompt: Prompt, max_calls: int) -> tuple[int, int]:
    """Fill in the missing recordings. Returns the calls made and the filings refused."""
    recordings = Recordings.load(folder, prompt.hash)
    paid = _paid(recordings)
    for filing in filings:
        if filing.accession in paid:
            _replay(recordings, filing)  # changed text stops the run before any call
    todo = [filing for filing in filings if filing.accession not in paid]
    models = {record.model for record in paid.values()}
    _one_model(models)
    if not todo:
        return 0, 0

    if len(todo) > max_calls:
        print(f"{len(todo)} filings need a call and the limit is {max_calls}", file=sys.stderr)
    provider = LiveProvider(LiveSettings.from_env(), max_calls=max_calls)
    try:
        writer = RecordingWriter(folder, prompt.hash)
        refused = _call(todo, provider, writer, models, some_answered=bool(paid))
    except Stop as error:
        answered = _paid(Recordings.load(folder, prompt.hash))
        done = sum(filing.accession in answered for filing in filings)
        raise Stop(f"{error}\n{_unanswered(filings, done)}") from None
    finally:
        provider.close()
    return provider.calls, refused


def _predictions(
    filings: list[_Filing], replies: list[str], version: str
) -> tuple[pl.DataFrame, int]:
    answers = [parse_answer(reply) for reply in replies]
    df = pl.DataFrame(
        {
            "accession": [filing.accession for filing in filings],
            "model": [MODEL_NAME] * len(filings),
            "model_version": [version] * len(filings),
            "split": [filing.split for filing in filings],
            "abstained": [labels is None for labels in answers],
            **{
                f"prob_{key}": [1.0 if labels and key in labels else 0.0 for labels in answers]
                for key in schemas.label_keys()
            },
        }
    )
    return df, sum(labels is None for labels in answers)


def _version(kind: str, *parts: str) -> str:
    return f"{kind}-{hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12]}"


def _read_filings(args: argparse.Namespace, prompt: Prompt) -> list[_Filing]:
    corpus = schemas.read_corpus(args.corpus).filter(pl.col("split") == args.split)
    if args.limit is not None:
        corpus = corpus.head(args.limit)
    if corpus.is_empty():
        raise Stop(f"no filings in split {args.split!r} of {args.corpus}")
    return [
        _Filing(row["accession"], row["split"], *prompt.messages(row["text"]))
        for row in corpus.iter_rows(named=True)
    ]


def _run(args: argparse.Namespace, say: Callable[[str], None]) -> None:
    prompt = load_prompt()
    filings = _read_filings(args, prompt)
    folder = Path(args.recordings or DEFAULT_FOLDER)

    if args.mode == "mock":
        mock = MockProvider(MOCK_REPLY)
        replies = [mock.complete(filing.messages, RESPONSE_FORMAT).text for filing in filings]
        version = _version("llm-mock", prompt.hash)
        say("Mock mode: these answers come from no model.")
    else:
        if args.mode == "live":
            calls, refused = _live(filings, folder, prompt, args.max_calls)
            say(f"{calls} requests sent, {refused} refused by the server")
        recordings = Recordings.load(folder, prompt.hash)
        missing = sum(filing.accession not in recordings for filing in filings)
        if missing:
            raise Stop(f"{_unanswered(filings, len(filings) - missing)} in {folder}")
        replies = [_replay(recordings, filing).text for filing in filings]
        used = [recordings.records[filing.accession] for filing in filings]
        models = {record.model for record in used}
        _one_model(models)
        made_up = sum(record.made_up for record in used)
        kind = "llm-made-up" if made_up else "llm"
        version = _version(kind, *sorted(models), prompt.hash)
        if made_up:
            say(f"Warning: {made_up} answers are made up. These are not results.")

    df, unreadable = _predictions(filings, replies, version)
    schemas.write_predictions(df, args.out)
    thresholds = dict.fromkeys(schemas.label_keys(), 0.5)
    schemas.write_thresholds(thresholds, schemas.thresholds_path(args.out))
    cut = sum(filing.cut for filing in filings)
    say(f"{len(filings)} filings written to {args.out}")
    say(f"{unreadable} unreadable answers, counted as abstentions")
    say(f"{cut} texts were cut to {prompt.max_pieces} words and marks")


def run(args: argparse.Namespace) -> int:
    if args.task != "events":
        print(f"predict-llm --task {args.task} is not available yet", file=sys.stderr)
        return 2
    if args.mode == "live" and args.max_calls is None:
        print("predict-llm --mode live needs --max-calls", file=sys.stderr)
        return 2
    try:
        _run(args, print)
    except (
        Stop,
        OSError,
        schemas.SchemaError,
        ProviderError,
        RecordingError,
        pl.exceptions.PolarsError,
    ) as error:
        print(f"predict-llm: {error}", file=sys.stderr)
        return 1
    return 0

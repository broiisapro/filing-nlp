"""`filing-nlp predict-llm`: the zero-shot LLM baseline, one call per filing.

The default mode replays recorded answers and needs no key. `live` calls the model, over
HTTP or through the command in `LLM_COMMAND`, saves each answer as it arrives and skips
filings already answered, so a stopped run continues where it stopped. `mock` answers from a fixed reply, to try a command without paying.

`--limit N` takes a sample of the split, not its first N filings: the same one each time for
the same `--seed`, with unseen companies and each label in about the split's proportions.

An answer that cannot be read is an abstention: the filing stays in the results with no
labels. A filing with no answer at all is not an abstention, and no file is written.
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from filing_nlp import schemas
from filing_nlp.interfaces import Completion, LLMProvider, Message
from filing_nlp.llm.provider import (
    AT_ONCE,
    COMMAND_VAR,
    CallLimitReached,
    CommandProvider,
    CommandSettings,
    LiveProvider,
    LiveSettings,
    MockProvider,
    ProviderError,
    RunOver,
)
from filing_nlp.llm.recordings import (
    DEFAULT_FOLDER,
    Record,
    RecordingError,
    Recordings,
    RecordingWriter,
)

if TYPE_CHECKING:
    from filing_nlp.llm import silver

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
# Sent to tell a refused filing from a server that refuses everything. Its answer is not kept.
TRIAL_TEXT = "The company reported its quarterly results."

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
    request: dict[str, Any]  # further request fields, which change what comes back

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
            self.request,
        ]
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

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
        request=content["request"],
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
class Filing:
    accession: str
    split: str
    messages: list[Message]
    cut: bool


def one_model(models: set[str]) -> None:
    if len(models) > 1:
        raise Stop(
            f"the recordings hold answers from more than one model ({', '.join(sorted(models))}); "
            "keep one in the folder"
        )


def replay(recordings: Recordings, filing: Filing) -> Completion:
    return recordings.provider(filing.accession).complete(filing.messages, RESPONSE_FORMAT)


def _paid(recordings: Recordings) -> dict[str, Record]:
    """Answers a model really gave. Made-up ones never stand in for a call."""
    return {key: record for key, record in recordings.records.items() if not record.made_up}


def unanswered(filings: list[Filing], answered: int) -> str:
    return f"{len(filings) - answered} of {len(filings)} filings still have no answer"


class _Run:
    """One live run: ask about each filing and save what comes back as soon as it can.

    A refused filing is saved as an abstention, but only once the server has then taken
    another request: otherwise a wrong model name would be saved as thousands of
    abstentions. Without this, refusals saved at the end of a run would be lost when it
    stopped early, and pile up at the front of the next one.
    """

    def __init__(
        self,
        prompt: "Prompt | silver.Prompt",
        provider: LLMProvider,
        writer: RecordingWriter,
        models: set[str],
        readable: Callable[[str], bool],
        at_once: int = 1,
        check: Callable[[Completion], None] = lambda reply: None,
    ) -> None:
        self.check = check  # raises `RunOver` for a reply that must not be saved
        self.prompt = prompt
        self.readable = readable
        self.provider = provider
        self.writer = writer
        self.models = models
        self.at_once = at_once
        self.waiting: list[Filing] = []  # refused, not yet saved
        self.refused = self.failed = self.answered = self.unreadable = 0
        self.failed_in_a_row = self.asked = 0
        self.stopping = False
        self.last_problem = ""

    def _result(self, call: Callable[[], Completion]) -> Completion:
        try:
            return call()
        except CallLimitReached as error:
            raise Stop(f"{error}; run again to continue") from None
        except RunOver as error:
            raise Stop(str(error)) from None
        except ProviderError as error:
            if error.status in FATAL:
                raise Stop(str(error)) from None
            raise

    def _call(self, messages: list[Message]) -> Completion:
        reply = self.provider.complete(messages, RESPONSE_FORMAT)
        self.check(reply)
        return reply

    def _ask(self, messages: list[Message]) -> Completion:
        return self._result(lambda: self._call(messages))

    def _accepted(self, completion: Completion) -> None:
        """The server takes requests, so what it refused was about those filings."""
        self.models.add(completion.model)
        for filing in self.waiting:
            empty = Completion("", 0, 0, completion.model)
            self.writer.add(filing.accession, filing.messages, RESPONSE_FORMAT, empty)
        self.refused += len(self.waiting)
        self.waiting = []

    def _try_server(self) -> None:
        try:
            completion = self._ask(self.prompt.messages(TRIAL_TEXT)[0])
        except ProviderError as error:
            raise Stop(
                f"the server refused {len(self.waiting)} filings and then a trial request: {error}"
            ) from None
        self._accepted(completion)
        one_model(self.models)

    def _save(self, filing: Filing, completion: Completion) -> None:
        self.writer.add(filing.accession, filing.messages, RESPONSE_FORMAT, completion)
        self._accepted(completion)
        one_model(self.models)
        self.answered += 1
        self.unreadable += not self.readable(completion.text)
        if self.answered == CHECK_AFTER and self.unreadable > CHECK_AFTER // 2:
            raise Stop(
                f"{self.unreadable} of the first {self.answered} answers could not be read; "
                "look at the recordings before paying for more"
            )

    def _take(self, filing: Filing, future: "Future[Completion]", total: int) -> None:
        self.asked += 1
        try:
            completion = self._result(future.result)
        except ProviderError as error:
            self.last_problem = str(error)
            if error.status in REFUSED:
                self.waiting.append(filing)
                if len(self.waiting) == FAILURES_IN_A_ROW and not self.stopping:
                    self._try_server()
                return
            self.failed += 1
            self.failed_in_a_row += 1
            if self.failed_in_a_row == FAILURES_IN_A_ROW:
                raise Stop(
                    f"{self.failed_in_a_row} requests failed in a row; the last: {error}"
                ) from None
            return
        self.failed_in_a_row = 0
        self._save(filing, completion)
        if self.asked % 100 == 0:
            print(f"{self.asked} of {total} asked", file=sys.stderr)

    def ask_all(self, filings: list[Filing]) -> None:
        """Ask about each filing, `at_once` at a time.

        Once the run has to stop, no further call is started, but those under way are
        waited for and their answers saved: they are already paid for.
        """
        remaining = iter(filings)
        stop: Stop | None = None
        with ThreadPoolExecutor(self.at_once) as pool:
            running: dict[Future[Completion], Filing] = {}
            while True:
                while not self.stopping and len(running) < self.at_once:
                    if (filing := next(remaining, None)) is None:
                        break
                    call = pool.submit(self._call, filing.messages)
                    running[call] = filing
                if not running:
                    break
                for future in wait(running, return_when=FIRST_COMPLETED).done:
                    try:
                        self._take(running.pop(future), future, len(filings))
                    except Stop as error:
                        stop = stop or error
                        self.stopping = True
        if stop:
            raise stop

        if self.waiting:
            self._try_server()
        if self.failed:
            raise Stop(
                f"{self.failed} requests failed; the last: {self.last_problem}. "
                "Run again to retry them"
            )


def live(
    filings: list[Filing],
    folder: Path,
    prompt: "Prompt | silver.Prompt",
    max_calls: int,
    readable: Callable[[str], bool],
    check: Callable[[Completion], None] = lambda reply: None,
) -> tuple[int, int]:
    """Fill in the missing recordings. Returns the calls made and the filings refused."""
    recordings = Recordings.load(folder, prompt.hash)
    paid = _paid(recordings)
    for filing in filings:
        if filing.accession in paid:
            replay(recordings, filing)  # changed text stops the run before any call
    todo = [filing for filing in filings if filing.accession not in paid]
    models = {record.model for record in paid.values()}
    one_model(models)
    if not todo:
        return 0, 0

    if len(todo) > max_calls:
        print(f"{len(todo)} filings need a call and the limit is {max_calls}", file=sys.stderr)
    provider: LiveProvider | CommandProvider
    if os.environ.get(COMMAND_VAR, "").strip():
        provider = CommandProvider(CommandSettings.from_env(), max_calls=max_calls)
        at_once = AT_ONCE
        print(f"Answers come from the command in {COMMAND_VAR}", file=sys.stderr)
    else:
        settings = LiveSettings.from_env()
        provider = LiveProvider(settings, max_calls=max_calls, extra_body=prompt.request)
        at_once = 1
    try:
        writer = RecordingWriter(folder, prompt.hash)
        run_ = _Run(prompt, provider, writer, models, readable, at_once, check)
        run_.ask_all(todo)
    except Stop as error:
        answered = _paid(Recordings.load(folder, prompt.hash))
        done = sum(filing.accession in answered for filing in filings)
        sent = f"{provider.calls} requests sent"
        raise Stop(f"{error}\n{unanswered(filings, done)}\n{sent}") from None
    finally:
        provider.close()
    if isinstance(provider, CommandProvider) and provider.calls:
        print(f"{provider.seconds / provider.calls:.1f} s for each call", file=sys.stderr)
    return provider.calls, run_.refused


def _predictions(
    filings: list[Filing], replies: list[str], version: str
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


def version_name(kind: str, *parts: str) -> str:
    return f"{kind}-{hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12]}"


def spread_sample(filings: pl.DataFrame, size: int, seed: int) -> pl.DataFrame:
    """`size` of the filings, evenly spaced through them once like is put beside like.

    Sorted by company group, then labels, then date, every block of similar filings gets
    its share of the places to within one. The result keeps the order it came in.
    """
    if size >= filings.height:
        return filings
    ordered = filings.with_row_index("_row").sort(
        "heldout_company", pl.col("labels").list.join(" "), "acceptance_ts", "accession"
    )
    offset = random.Random(seed).random()
    step = filings.height / size
    chosen = ordered[[int((i + offset) * step) for i in range(size)]]
    return filings[chosen["_row"].sort().to_list()]


def _shares(filings: pl.DataFrame) -> dict[str, float]:
    held_out = filings["heldout_company"].to_list()
    labelled = filings["labels"].to_list()
    counts = {"unseen_companies": sum(held_out)} | {
        key: sum(key in labels for labels in labelled) for key in schemas.label_keys()
    }
    return {name: count / filings.height for name, count in counts.items()}


def _compare(sample: pl.DataFrame, split: pl.DataFrame, name: str, seed: int) -> str:
    lines = [
        f"A sample of {sample.height} of {split.height} {name} filings (seed {seed}).",
        f"{'share of filings':<18}{'sample':>8}{'split':>8}",
    ]
    whole = _shares(split)
    lines += [f"{key:<18}{share:>8.1%}{whole[key]:>8.1%}" for key, share in _shares(sample).items()]
    return "\n".join(lines)


def _read_filings(
    args: argparse.Namespace, prompt: Prompt, say: Callable[[str], None]
) -> list[Filing]:
    corpus = schemas.read_corpus(args.corpus).filter(pl.col("split") == args.split)
    if corpus.is_empty():
        raise Stop(f"no filings in split {args.split!r} of {args.corpus}")
    if args.limit is not None and args.limit < corpus.height:
        seed = args.seed or 0
        sample = spread_sample(corpus, args.limit, seed)
        say(_compare(sample, corpus, args.split, seed))
        corpus = sample
    return [
        Filing(row["accession"], row["split"], *prompt.messages(row["text"]))
        for row in corpus.iter_rows(named=True)
    ]


def _run(args: argparse.Namespace, say: Callable[[str], None]) -> None:
    prompt = load_prompt()
    filings = _read_filings(args, prompt, say)
    folder = Path(args.recordings or DEFAULT_FOLDER)

    if args.mode == "mock":
        mock = MockProvider(MOCK_REPLY)
        replies = [mock.complete(filing.messages, RESPONSE_FORMAT).text for filing in filings]
        version = version_name("llm-mock", prompt.hash)
        say("Mock mode: these answers come from no model.")
        sent = sum(len(message["content"]) for filing in filings for message in filing.messages)
        say(f"A live run over these filings makes {len(filings):,} calls with {sent:,} characters")
    else:
        if args.mode == "live":
            calls, refused = live(
                filings,
                folder,
                prompt,
                args.max_calls,
                readable=lambda reply: parse_answer(reply) is not None,
            )
            say(f"{calls} requests sent, {refused} refused by the server")
        recordings = Recordings.load(folder, prompt.hash)
        missing = sum(filing.accession not in recordings for filing in filings)
        if missing:
            raise Stop(f"{unanswered(filings, len(filings) - missing)} in {folder}")
        replies = [replay(recordings, filing).text for filing in filings]
        used = [recordings.records[filing.accession] for filing in filings]
        models = {record.model for record in used}
        one_model(models)
        made_up = sum(record.made_up for record in used)
        kind = "llm-made-up" if made_up else "llm"
        version = version_name(kind, *sorted(models), prompt.hash)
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
    from filing_nlp.llm import silver  # it builds on this module

    if args.mode == "live" and args.max_calls is None:
        print("predict-llm --mode live needs --max-calls", file=sys.stderr)
        return 2
    try:
        if args.task == "guidance":
            silver.run_silver(args, print)
        else:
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

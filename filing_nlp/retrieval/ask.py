"""`filing-nlp ask`: the filings that answer a question, with their passages or quotes.

The closest passage of each of the best filings is looked up in the index. Without a key
that is the answer: the passages themselves. A model can write an answer from them, and
every quote in it is then looked up in the passage it is said to come from. If one is not
there word for word, the whole answer is rejected.

Modes: `recorded` (the default) replays a saved answer and otherwise shows the passages;
`live` asks a model, within `--max-calls`, and saves what it says; `mock` makes an answer up,
to try the command.

To ask many questions, for an evaluation:

    with open_asker(Path("artifacts/index"), Path("data/corpus.parquet")) as asker:
        result = asker.ask("Which companies announced a share buyback?", 5)
        result.hits, result.answer, result.quotes, result.refused
"""

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from filing_nlp.corpus.splits import NEW_YORK
from filing_nlp.index.embed import LocalEmbedder
from filing_nlp.index.search import Hit, Index, IndexProblem
from filing_nlp.interfaces import Message
from filing_nlp.llm.provider import (
    COMMAND_VAR,
    CommandProvider,
    CommandSettings,
    LiveProvider,
    LiveSettings,
    MockProvider,
    ProviderError,
)
from filing_nlp.llm.recordings import (
    RecordingError,
    Recordings,
    RecordingWriter,
    StaleRecording,
)
from filing_nlp.retrieval.quotes import found_in
from filing_nlp.schemas import SchemaError, file_sha256, read_corpus

PROMPT_PATH = Path(__file__).resolve().parents[2] / "configs" / "prompts" / "ask.yaml"
DEFAULT_FOLDER = Path("recordings") / "ask"
RESPONSE_FORMAT: dict[str, Any] = {"type": "json_object"}

_FENCE = re.compile(r"\A```[a-z]*\s*(.*?)\s*```\Z", re.DOTALL)
_ACCESSION = re.compile(r"\b\d{10}-\d{2}-\d{6}\b")


class AskProblem(Exception):
    """The question cannot be asked; the message says why."""


class Rejected(Exception):
    """A model's answer that cannot be shown; the message says why."""


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str
    request: dict[str, Any]

    @property
    def hash(self) -> str:
        parts = [self.system, self.user, self.request, RESPONSE_FORMAT]
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def messages(self, question: str, hits: list[Hit]) -> list[Message]:
        passages = "\n\n".join(f"[{hit.accession}] {_who(hit)}\n{hit.text}" for hit in hits)
        values = {"question": question, "passages": passages}
        # In one pass: a filing that happens to hold "{question}" stays as it is.
        user = re.sub(r"\{(question|passages)\}", lambda name: values[name[1]], self.user)
        return [{"role": "system", "content": self.system}, {"role": "user", "content": user}]


def load_prompt(path: Path | None = None) -> Prompt:
    return Prompt(**yaml.safe_load((path or PROMPT_PATH).read_text(encoding="utf-8")))


class _Quoted(BaseModel):
    model_config = ConfigDict(strict=True)

    accession: str
    quote: str


class _Reply(BaseModel):
    model_config = ConfigDict(strict=True)

    answer: str
    quotes: list[_Quoted]


@dataclass(frozen=True)
class Quote:
    accession: str
    text: str


@dataclass(frozen=True)
class Accepted:
    answer: str
    quotes: list[Quote]


def judge(reply: str, hits: list[Hit]) -> Accepted:
    """The answer in a reply, if every quote is where it is said to be."""
    reply = reply.strip()
    if fenced := _FENCE.match(reply):
        reply = fenced[1]
    try:
        parsed = _Reply.model_validate_json(reply)
    except ValidationError:
        raise Rejected("the reply could not be read") from None
    if not parsed.quotes:
        raise Rejected("it quoted nothing, so the passages may not answer the question")

    shown = {hit.accession: hit.text for hit in hits}
    for quote in parsed.quotes:
        if quote.accession not in shown:
            raise Rejected(f"it quotes {quote.accession}, which is not among the passages")
        if not found_in(quote.quote, shown[quote.accession]):
            raise Rejected(f"this quote is not word for word in {quote.accession}: {quote.quote!r}")
    quoted = {quote.accession for quote in parsed.quotes}
    if unbacked := sorted(set(_ACCESSION.findall(parsed.answer)) - quoted):
        raise Rejected(f"it speaks of {', '.join(unbacked)} without a quote")
    return Accepted(parsed.answer, [Quote(q.accession, q.quote) for q in parsed.quotes])


@dataclass(frozen=True)
class Result:
    question: str
    hits: list[Hit]
    answer: str | None = None
    quotes: list[Quote] = field(default_factory=list)
    refused: str | None = None  # why a model's answer was rejected
    note: str | None = None  # why there is no model's answer
    made_up: bool = False


def _mock_reply(hits: list[Hit]) -> str:
    quotes = [
        {"accession": hit.accession, "quote": " ".join(hit.text.split(" ")[:12])}
        for hit in hits[:1]
    ]
    return json.dumps({"answer": "An answer made up to try the command.", "quotes": quotes})


class Asker:
    """One index and one way of getting answers, for any number of questions."""

    def __init__(
        self,
        index: Index,
        texts: dict[str, str],
        mode: str,
        max_calls: int | None,
        folder: Path,
    ) -> None:
        self.index = index
        self.texts = texts  # the filings as the corpus holds them
        self.mode = mode
        self.prompt = load_prompt()
        self.folder = folder
        self._max_calls = max_calls
        self._provider: LiveProvider | CommandProvider | None = None
        self._writer = RecordingWriter(folder, self.prompt.hash)

    def ask(self, question: str, count: int) -> Result:
        hits = self.index.search(question, count, one_per_filing=True)
        if not hits:
            return Result(question, hits, note="The index holds no passages.")
        # A passage that is not the filing's own words cannot back a quote.
        for hit in hits:
            if self.texts.get(hit.accession, "")[hit.start : hit.end] != hit.text:
                raise AskProblem(
                    f"the index does not hold {hit.accession} as the corpus does; build it again"
                )
        messages = self.prompt.messages(question, hits)
        if self.mode == "mock":
            reply = MockProvider(_mock_reply(hits)).complete(messages, RESPONSE_FORMAT).text
            return self._judged(question, hits, reply, made_up=True)

        key = "q-" + hashlib.sha256(question.encode()).hexdigest()[:16]
        recordings = Recordings.load(self.folder, self.prompt.hash)
        if key in recordings:
            try:
                saved = recordings.provider(key).complete(messages, RESPONSE_FORMAT)
            except StaleRecording:
                if self.mode != "live":
                    note = "The recorded answer was made from other passages, so it is not shown."
                    return Result(question, hits, note=note)
            else:
                made_up = recordings.records[key].made_up
                return self._judged(question, hits, saved.text, made_up=made_up)
        if self.mode != "live":
            return Result(question, hits, note="No recorded answer for this question.")

        completion = self._live().complete(messages, RESPONSE_FORMAT)
        self._writer.add(key, messages, RESPONSE_FORMAT, completion)
        return self._judged(question, hits, completion.text)

    def _live(self) -> LiveProvider | CommandProvider:
        if self._provider is None:
            if self._max_calls is None:
                raise AskProblem("a live answer needs --max-calls")
            if os.environ.get(COMMAND_VAR, "").strip():
                settings = CommandSettings.from_env()
                self._provider = CommandProvider(settings, max_calls=self._max_calls)
            else:
                self._provider = LiveProvider(
                    LiveSettings.from_env(),
                    max_calls=self._max_calls,
                    extra_body=self.prompt.request,
                )
        return self._provider

    def _judged(
        self, question: str, hits: list[Hit], reply: str, *, made_up: bool = False
    ) -> Result:
        try:
            accepted = judge(reply, hits)
        except Rejected as error:
            return Result(question, hits, refused=str(error), made_up=made_up)
        return Result(question, hits, accepted.answer, accepted.quotes, made_up=made_up)

    def close(self) -> None:
        if self._provider is not None:
            self._provider.close()


@contextmanager
def open_asker(
    index: Path,
    corpus: Path,
    *,
    mode: str = "recorded",
    max_calls: int | None = None,
    device: str | None = None,
    recordings: Path | None = None,
) -> Iterator[Asker]:
    """An index made from this corpus, so that its passages are the filings' own words."""
    if not corpus.is_file():
        raise AskProblem(f"no corpus at {corpus}; run `filing-nlp build-corpus` first")
    with Index(index, LocalEmbedder(device)) as opened:
        if opened.corpus_sha256 != file_sha256(corpus):
            raise AskProblem(
                f"{index} was made from another corpus than {corpus}; run `filing-nlp index` again"
            )
        frame = read_corpus(corpus)
        texts = dict(zip(frame["accession"], frame["text"], strict=True))
        asker = Asker(opened, texts, mode, max_calls, recordings or DEFAULT_FOLDER)
        try:
            yield asker
        finally:
            asker.close()


def _who(hit: Hit) -> str:
    day = hit.accepted.astimezone(NEW_YORK)
    return f"{hit.company}, {day:%Y-%m-%d}"


def _passage_list(hits: list[Hit]) -> list[str]:
    lines = []
    for number, hit in enumerate(hits, 1):
        lines.append(f"\n{number}. {hit.accession}  {_who(hit)}  (score {hit.score:.2f})")
        lines += [f"   {line}" for line in hit.text.splitlines()]
    return lines


def show(result: Result) -> str:
    lines = []
    if result.made_up:
        lines.append("This answer is made up. It comes from no model.\n")
    if result.answer is None:
        if result.refused:
            lines.append(f"A model's answer was rejected: {result.refused}")
        elif result.note:
            lines.append(result.note)
        if result.hits:
            lines.append("The closest passages:")
            lines += _passage_list(result.hits)
        return "\n".join(lines)

    companies = {hit.accession: _who(hit) for hit in result.hits}
    lines += [result.answer, "\nQuotes, each found word for word in the filing's passage:"]
    lines += [f'- {q.accession}  {companies[q.accession]}: "{q.text}"' for q in result.quotes]
    lines.append(f"\nFilings looked at: {', '.join(companies)}")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    question = args.question.strip()
    if not question:
        print("ask needs a question", file=sys.stderr)
        return 2
    try:
        with open_asker(
            Path(args.index),
            Path(args.corpus),
            mode=args.mode,
            max_calls=args.max_calls,
            device=args.device,
        ) as asker:
            result = asker.ask(question, args.top_k)
    except (
        AskProblem,
        IndexProblem,
        OSError,
        ProviderError,
        RecordingError,
        SchemaError,
    ) as error:
        print(f"ask: {error}", file=sys.stderr)
        return 1
    print(show(result))
    return 1 if result.refused else 0

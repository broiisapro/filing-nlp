"""Saved answers, so the evaluation reruns without a key.

Each run writes one `.jsonl.gz` file, one gzip member per answer, appended as the answer
arrives: a run that is stopped keeps everything it paid for. An answer is replayed only
under the prompt it was given to, and only for the very request it answered.
"""

import gzip
import hashlib
import json
import os
import secrets
import zlib
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from filing_nlp.interfaces import Completion, Message

SUFFIX = ".jsonl.gz"
DEFAULT_FOLDER = Path("recordings") / "events"  # the committed answers for the 8-K task
_GZIP_MAGIC = b"\x1f\x8b"


class RecordingError(RuntimeError):
    """A recording cannot be used."""


class StaleRecording(RecordingError):
    """The prompt or the request has changed since the answer was recorded."""


class MissingRecording(RecordingError):
    """Nothing was recorded for this filing."""


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    prompt_hash: str
    accession: str
    input_hash: str  # request_hash of the messages and response format that were sent
    answer: str
    input_tokens: int
    output_tokens: int
    model: str
    date: str  # UTC, such as 2026-12-22T09:30:15Z
    made_up: bool = False  # written by hand or by a mock, never by a model

    def fits_prompt(self, prompt_hash: str) -> bool:
        """A made-up answer with no hash was never given to a prompt, so any will do."""
        return self.prompt_hash == prompt_hash or (self.made_up and not self.prompt_hash)

    def fits_request(self, input_hash: str) -> bool:
        return self.input_hash == input_hash or (self.made_up and not self.input_hash)

    def completion(self) -> Completion:
        return Completion(self.answer, self.input_tokens, self.output_tokens, self.model)


def request_hash(messages: list[Message], response_format: dict[str, Any] | None) -> str:
    request = json.dumps([messages, response_format], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(request.encode()).hexdigest()


class RecordingWriter:
    """The file of one run. It appears with the first answer."""

    def __init__(
        self,
        folder: Path | str,
        prompt_hash: str,
        *,
        made_up: bool = False,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._prompt_hash = prompt_hash
        self._made_up = made_up
        self._now = now
        self.path = Path(folder) / f"{now():%Y%m%dT%H%M%S%f}-{secrets.token_hex(3)}{SUFFIX}"

    def add(
        self,
        accession: str,
        messages: list[Message],
        response_format: dict[str, Any] | None,
        completion: Completion,
    ) -> None:
        reply = asdict(completion)
        record = Record(
            prompt_hash=self._prompt_hash,
            accession=accession,
            input_hash=request_hash(messages, response_format),
            answer=reply.pop("text"),
            date=f"{self._now():%Y-%m-%dT%H:%M:%SZ}",
            made_up=self._made_up,
            **reply,  # the token counts and the model, under the same names
        )
        member = gzip.compress(f"{record.model_dump_json()}\n".encode(), mtime=0)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as file:
            file.write(member)
            file.flush()
            os.fsync(file.fileno())


def read_recording(path: Path) -> tuple[list[Record], bool]:
    """The answers in one file, and whether its last one was cut off mid-write."""
    data = path.read_bytes()
    records: list[Record] = []
    try:
        while data:
            if _GZIP_MAGIC.startswith(data):
                return records, True
            member = zlib.decompressobj(wbits=31)  # 31: expect a gzip header
            text = member.decompress(data)
            if not member.eof:
                return records, True
            records += [Record.model_validate_json(line) for line in text.splitlines()]
            data = member.unused_data
    except (zlib.error, ValidationError) as error:
        raise RecordingError(f"{path.name}: not a recording: {error}") from None
    return records, False


def read_folder(folder: Path | str) -> tuple[list[Record], list[Path]]:
    """Every answer in a folder, and the files whose last answer was lost."""
    records: list[Record] = []
    cut_short = []
    for path in sorted(Path(folder).glob(f"*{SUFFIX}")):
        found, cut = read_recording(path)
        records += found
        if cut:
            cut_short.append(path)
    return records, cut_short


def newest_per_filing(records: list[Record]) -> dict[str, Record]:
    newest: dict[str, Record] = {}
    for record in records:
        kept = newest.get(record.accession)
        if kept is None or record.date >= kept.date:
            newest[record.accession] = record
    return newest


class RecordedProvider:
    """Replays the answer recorded for one filing."""

    def __init__(self, accession: str, record: Record | None) -> None:
        self._accession = accession
        self._record = record

    def complete(
        self, messages: list[Message], response_format: dict[str, Any] | None = None
    ) -> Completion:
        if self._record is None:
            raise MissingRecording(f"no recorded answer for {self._accession}")
        if not self._record.fits_request(request_hash(messages, response_format)):
            raise StaleRecording(
                f"the text sent for {self._accession} has changed since it was recorded"
            )
        return self._record.completion()


@dataclass(frozen=True)
class Recordings:
    """Every answer in a folder that was given to one prompt, newest per filing."""

    records: dict[str, Record]
    cut_short: list[Path]  # files whose last answer was lost

    @classmethod
    def load(cls, folder: Path | str, prompt_hash: str) -> "Recordings":
        records, cut_short = read_folder(folder)
        if not all(record.fits_prompt(prompt_hash) for record in records):
            raise StaleRecording(
                f"{folder} holds answers to a different prompt; "
                "move them out of the folder or go back to that prompt"
            )
        return cls(newest_per_filing(records), cut_short)

    def __len__(self) -> int:
        return len(self.records)

    def __contains__(self, accession: object) -> bool:
        return accession in self.records

    @property
    def models(self) -> set[str]:
        return {record.model for record in self.records.values()}

    @property
    def made_up(self) -> int:
        return sum(record.made_up for record in self.records.values())

    def provider(self, accession: str) -> RecordedProvider:
        return RecordedProvider(accession, self.records.get(accession))

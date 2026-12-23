"""Saved answers: written one at a time, replayed only for the request they answered."""

import gzip
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from filing_nlp.interfaces import Completion, LLMProvider, Message
from filing_nlp.llm.recordings import (
    DEFAULT_FOLDER,
    MissingRecording,
    RecordingError,
    Recordings,
    RecordingWriter,
    StaleRecording,
    read_folder,
)
from filing_nlp.models.llm_zero_shot import load_prompt

FIRST = "0000001001-24-000001"
SECOND = "0000001002-24-000002"
FORMAT = {"type": "json_object"}
WHEN = datetime(2026, 12, 22, 9, 30, 15, tzinfo=UTC)


def messages(text: str) -> list[Message]:
    return [{"role": "user", "content": text}]


def completion(text: str, model: str = "fake-model") -> Completion:
    return Completion(text=text, input_tokens=120, output_tokens=7, model=model)


def writer(folder: Path, prompt_hash: str = "p1", **options: object) -> RecordingWriter:
    options.setdefault("now", lambda: WHEN)
    return RecordingWriter(folder, prompt_hash, **options)  # type: ignore[arg-type]


def test_a_written_answer_is_replayed_with_its_tokens_and_model(tmp_path: Path) -> None:
    writer(tmp_path).add(FIRST, messages("one"), FORMAT, completion("yes"))

    recordings = Recordings.load(tmp_path, "p1")
    provider = recordings.provider(FIRST)

    assert isinstance(provider, LLMProvider)
    assert provider.complete(messages("one"), FORMAT) == completion("yes")
    assert FIRST in recordings
    assert SECOND not in recordings
    assert len(recordings) == 1
    assert recordings.models == {"fake-model"}


def test_each_run_has_one_compressed_file_holding_the_agreed_fields(tmp_path: Path) -> None:
    run = writer(tmp_path)
    run.add(FIRST, messages("one"), None, completion("yes"))
    run.add(SECOND, messages("two"), None, completion("no"))

    [path] = tmp_path.iterdir()
    assert path == run.path
    assert path.name.startswith("20261222T093015")
    assert path.name.endswith(".jsonl.gz")
    rows = [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
    assert [row["accession"] for row in rows] == [FIRST, SECOND]
    assert rows[0] == {
        "prompt_hash": "p1",
        "accession": FIRST,
        "input_hash": rows[0]["input_hash"],
        "answer": "yes",
        "input_tokens": 120,
        "output_tokens": 7,
        "model": "fake-model",
        "date": "2026-12-22T09:30:15Z",
        "made_up": False,
    }


def test_two_runs_never_share_a_file(tmp_path: Path) -> None:
    writer(tmp_path).add(FIRST, messages("one"), None, completion("yes"))
    writer(tmp_path).add(SECOND, messages("two"), None, completion("no"))

    assert len(list(tmp_path.iterdir())) == 2
    assert len(Recordings.load(tmp_path, "p1")) == 2


def test_a_run_with_no_answers_leaves_no_file(tmp_path: Path) -> None:
    writer(tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_the_newer_answer_for_a_filing_wins(tmp_path: Path) -> None:
    writer(tmp_path, now=lambda: WHEN.replace(hour=11)).add(
        FIRST, messages("one"), None, completion("new")
    )
    writer(tmp_path).add(FIRST, messages("one"), None, completion("old"))

    replay = Recordings.load(tmp_path, "p1").provider(FIRST)

    assert replay.complete(messages("one")).text == "new"


def test_a_changed_prompt_refuses_old_recordings(tmp_path: Path) -> None:
    writer(tmp_path, "p1").add(FIRST, messages("one"), None, completion("yes"))

    with pytest.raises(StaleRecording, match="prompt"):
        Recordings.load(tmp_path, "p2")


@pytest.mark.parametrize(("text", "response_format"), [("one, edited", FORMAT), ("one", None)])
def test_a_changed_request_refuses_the_recording(
    tmp_path: Path, text: str, response_format: dict[str, str] | None
) -> None:
    writer(tmp_path).add(FIRST, messages("one"), FORMAT, completion("yes"))

    with pytest.raises(StaleRecording, match=FIRST):
        Recordings.load(tmp_path, "p1").provider(FIRST).complete(messages(text), response_format)


def test_a_filing_with_no_recording_is_named(tmp_path: Path) -> None:
    writer(tmp_path).add(FIRST, messages("one"), None, completion("yes"))

    with pytest.raises(MissingRecording, match=SECOND):
        Recordings.load(tmp_path, "p1").provider(SECOND).complete(messages("two"))


def test_a_folder_that_does_not_exist_holds_no_recordings(tmp_path: Path) -> None:
    assert len(Recordings.load(tmp_path / "nothing", "p1")) == 0


def test_answers_saved_before_a_crash_mid_write_are_kept(tmp_path: Path) -> None:
    run = writer(tmp_path)
    run.add(FIRST, messages("one"), None, completion("yes"))
    whole = run.path.read_bytes()
    run.add(SECOND, messages("two"), None, completion("no"))
    run.path.write_bytes(run.path.read_bytes()[: len(whole) + 15])

    recordings = Recordings.load(tmp_path, "p1")

    assert FIRST in recordings
    assert SECOND not in recordings
    assert recordings.cut_short == [run.path]


@pytest.mark.parametrize("content", [b"plain text", gzip.compress(b'{"accession": 1}\n')])
def test_a_damaged_file_is_refused(tmp_path: Path, content: bytes) -> None:
    (tmp_path / "bad.jsonl.gz").write_bytes(content)

    with pytest.raises(RecordingError, match=r"bad\.jsonl\.gz"):
        Recordings.load(tmp_path, "p1")


def test_made_up_answers_are_marked_and_counted(tmp_path: Path) -> None:
    writer(tmp_path, made_up=True).add(FIRST, messages("one"), None, completion("yes"))

    assert Recordings.load(tmp_path, "p1").made_up == 1


def hand_written(made_up: bool) -> str:
    row = {
        "prompt_hash": "",
        "accession": FIRST,
        "input_hash": "",
        "answer": "yes",
        "input_tokens": 0,
        "output_tokens": 0,
        "model": "made-up",
        "date": "2026-12-22T09:30:15Z",
        "made_up": made_up,
    }
    return json.dumps(row) + "\n"


def test_a_made_up_answer_without_hashes_replays_under_any_prompt_and_text(tmp_path: Path) -> None:
    (tmp_path / "hand.jsonl.gz").write_bytes(gzip.compress(hand_written(True).encode()))

    replay = Recordings.load(tmp_path, "any prompt").provider(FIRST)

    assert replay.complete(messages("any text")).text == "yes"


def test_a_real_answer_without_hashes_is_refused(tmp_path: Path) -> None:
    (tmp_path / "hand.jsonl.gz").write_bytes(gzip.compress(hand_written(False).encode()))

    with pytest.raises(StaleRecording):
        Recordings.load(tmp_path, "any prompt")


def test_the_committed_answers_still_fit_the_prompt() -> None:
    """A change of the prompt or the labels would leave nothing to replay without a key."""
    records, cut_short = read_folder(Path(__file__).parents[1] / DEFAULT_FOLDER)

    assert len({record.accession for record in records}) == len(records) == 5782
    assert cut_short == []
    assert {record.prompt_hash for record in records} == {load_prompt().hash}
    assert len({record.model for record in records}) == 1
    assert not any(record.made_up for record in records)

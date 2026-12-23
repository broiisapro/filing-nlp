"""`predict-llm`: the prompt, reading answers, and the three modes. No call leaves this machine."""

import json
import shlex
import sys
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from test_llm_provider import FakeServer, Reply, answer

from filing_nlp import cli, schemas
from filing_nlp.llm.recordings import Recordings, read_folder
from filing_nlp.models import llm_zero_shot as zero_shot

FIXTURES = Path(__file__).parent / "fixtures"
MADE_UP = FIXTURES / "llm" / "events"
KEYS = schemas.label_keys()
PLACEHOLDER = "placeholder-for-the-key"


@pytest.fixture(autouse=True)
def no_settings_from_this_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real key in the developer's shell must never reach a test."""
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_EXTRA_HEADERS", "LLM_COMMAND"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeServer]:
    fake = FakeServer()
    thread = threading.Thread(target=fake.server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    monkeypatch.setenv("LLM_BASE_URL", fake.url)
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setenv("LLM_API_KEY", PLACEHOLDER)
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def says(*labels: str) -> Reply:
    return Reply(body=answer(content=json.dumps({"labels": list(labels)})))


def corpus_of(path: Path, accessions: list[str], text: str = "A filing.") -> Path:
    rows = [
        {
            "accession": accession,
            "cik": 1001,
            "company": "Example Company",
            "acceptance_ts": datetime(2024, 3, 1, tzinfo=UTC),
            "text": f"{text} Number {i}.",
            "labels": ["other"],
            "split": "test",
            "heldout_company": False,
        }
        for i, accession in enumerate(accessions)
    ]
    schemas.write_corpus(pl.DataFrame(rows), path)
    return path


ACCESSIONS = [f"0000001001-24-{n:06d}" for n in range(1, 4)]


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    return corpus_of(tmp_path / "corpus.parquet", ACCESSIONS)


def predict(tmp_path: Path, corpus: Path, mode: str, *extra: str) -> int:
    return cli.main(
        [
            "predict-llm",
            "--corpus",
            str(corpus),
            "--out",
            str(tmp_path / "llm.parquet"),
            "--mode",
            mode,
            "--recordings",
            str(tmp_path / "recordings"),
            *extra,
        ]
    )


def predictions(tmp_path: Path) -> pl.DataFrame:
    return schemas.read_predictions(tmp_path / "llm.parquet")


def chosen(row: dict[str, object]) -> list[str]:
    return [key for key in KEYS if row[f"prob_{key}"] == 1.0]


# --- the prompt ---


def test_the_prompt_lists_every_label_and_carries_the_text() -> None:
    prompt = zero_shot.load_prompt()

    [system, user], cut = prompt.messages("The company borrowed money.")

    for label in schemas.load_labels():
        assert label.key in system["content"]
        assert label.title in system["content"]
    assert "JSON" in system["content"]
    assert "The company borrowed money." in user["content"]
    assert cut is False


def test_a_long_text_keeps_its_start_and_end_and_says_it_was_cut() -> None:
    prompt = zero_shot.load_prompt()
    words = [f"w{n}" for n in range(prompt.max_pieces + 500)]

    [_, user], cut = prompt.messages(" ".join(words))

    assert cut is True
    assert prompt.cut_note in user["content"]
    kept = user["content"].split()
    assert "w0" in kept and words[-1] in kept
    assert f"w{prompt.max_pieces - prompt.tail_pieces + 10}" not in kept
    assert sum(word in set(words) for word in kept) == prompt.max_pieces


def test_one_endless_word_is_cut_too() -> None:
    prompt = zero_shot.load_prompt()

    [_, user], cut = prompt.messages("x" * 1_000_000)

    assert cut is True
    assert len(user["content"]) < 10 * prompt.max_pieces


def test_the_prompt_hash_follows_the_prompt(tmp_path: Path) -> None:
    original = zero_shot.PROMPT_PATH.read_text(encoding="utf-8")
    edited = tmp_path / "events.yaml"
    edited.write_text(original.replace("max_pieces: ", "max_pieces: 1"), encoding="utf-8")

    assert zero_shot.load_prompt().hash == zero_shot.load_prompt().hash
    assert zero_shot.load_prompt(edited).hash != zero_shot.load_prompt().hash


# --- reading answers ---


@pytest.mark.parametrize(
    ("text", "labels"),
    [
        ('{"labels": ["item_2_02", "item_7_01"]}', {"item_2_02", "item_7_01"}),
        ('```json\n{"labels": ["other"]}\n```', {"other"}),
        ('{"labels": ["2.02", "Item 7.01", "ITEM_8_01"]}', {"item_2_02", "item_7_01", "item_8_01"}),
        ('{"labels": ["item_2_02", "9.01"]}', {"item_2_02"}),
        ('{"labels": [], "why": "nothing fits"}', set()),
    ],
)
def test_readable_answers(text: str, labels: set[str]) -> None:
    assert zero_shot.parse_answer(text) == labels


@pytest.mark.parametrize(
    "text",
    [
        "",
        "I think this is about earnings.",
        '{"labels": ["item_2_02"',
        '{"labels": "item_2_02"}',
        '{"labels": [2.02]}',
        '{"label": ["item_2_02"]}',
        '["item_2_02"]',
        '{"labels": ["earnings"]}',
        '{"labels": ["item_2_02", "item_4_01"]}',
    ],
)
def test_answers_that_cannot_be_read(text: str) -> None:
    assert zero_shot.parse_answer(text) is None


# --- live ---


def test_malformed_llm_json_is_counted_as_abstain_not_crash(
    tmp_path: Path, corpus: Path, server: FakeServer, capsys: pytest.CaptureFixture[str]
) -> None:
    server.replies = [says("item_2_02"), Reply(body=answer(content="{oops")), says("other")]

    assert predict(tmp_path, corpus, "live", "--max-calls", "3") == 0

    rows = predictions(tmp_path).to_dicts()
    assert [row["accession"] for row in rows] == ACCESSIONS
    assert [row["abstained"] for row in rows] == [False, True, False]
    assert [chosen(row) for row in rows] == [["item_2_02"], [], ["other"]]
    assert {row["model"] for row in rows} == {"llm"}
    thresholds = schemas.read_thresholds(tmp_path / "llm.thresholds.json")
    assert set(thresholds.values()) == {0.5}
    assert "1 unreadable" in capsys.readouterr().out


def test_live_answers_are_recorded_and_replay_without_a_key(
    tmp_path: Path, corpus: Path, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.replies = [says("item_2_02"), says("item_1_01"), says("other")]
    assert predict(tmp_path, corpus, "live", "--max-calls", "3") == 0
    live = predictions(tmp_path)
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(name)

    assert predict(tmp_path, corpus, "recorded") == 0

    assert predictions(tmp_path).equals(live)
    assert len(server.seen) == 3
    assert not live["model_version"][0].startswith("llm-made-up")
    assert server.seen[0].body["response_format"] == {"type": "json_object"}


def test_a_stopped_run_continues_without_paying_twice(
    tmp_path: Path, corpus: Path, server: FakeServer, capsys: pytest.CaptureFixture[str]
) -> None:
    assert predict(tmp_path, corpus, "live", "--max-calls", "2") == 1
    assert "1 of 3 filings still have no answer" in capsys.readouterr().err
    assert not (tmp_path / "llm.parquet").exists()
    assert len(server.seen) == 2

    assert predict(tmp_path, corpus, "live", "--max-calls", "2") == 0

    assert len(server.seen) == 3
    assert predictions(tmp_path).height == 3


def test_a_filing_the_server_refuses_becomes_a_counted_abstention(
    tmp_path: Path, corpus: Path, server: FakeServer, capsys: pytest.CaptureFixture[str]
) -> None:
    server.replies = [Reply(400, "content not allowed"), says("other"), says("other")]

    assert predict(tmp_path, corpus, "live", "--max-calls", "10") == 0

    rows = predictions(tmp_path).to_dicts()
    assert [row["abstained"] for row in rows] == [True, False, False]
    assert "1 refused by the server" in capsys.readouterr().out


def test_a_server_that_refuses_everything_records_nothing(
    tmp_path: Path, server: FakeServer, capsys: pytest.CaptureFixture[str]
) -> None:
    many = corpus_of(tmp_path / "many.parquet", [f"0000001001-24-{n:06d}" for n in range(20)])
    server.replies = [Reply(400, "no such model")] * 20

    assert predict(tmp_path, many, "live", "--max-calls", "100") == 1

    assert len(server.seen) == zero_shot.FAILURES_IN_A_ROW + 1  # and the trial request
    assert read_folder(tmp_path / "recordings")[0] == []
    assert "no such model" in capsys.readouterr().err


@pytest.mark.parametrize("status", [401, 402, 403, 404])
def test_a_problem_with_the_account_stops_the_run_at_once(
    tmp_path: Path, corpus: Path, server: FakeServer, status: int
) -> None:
    server.replies = [Reply(status, "no")]

    assert predict(tmp_path, corpus, "live", "--max-calls", "10") == 1

    assert len(server.seen) == 1


def test_one_failed_filing_is_left_for_the_next_run(
    tmp_path: Path, corpus: Path, server: FakeServer
) -> None:
    server.replies = [says("other"), Reply(body="not an answer"), says("other")]

    assert predict(tmp_path, corpus, "live", "--max-calls", "10") == 1
    assert len(Recordings.load(tmp_path / "recordings", zero_shot.load_prompt().hash)) == 2

    assert predict(tmp_path, corpus, "live", "--max-calls", "10") == 0
    assert len(server.seen) == 4


def test_a_change_of_model_part_way_stops_the_run(
    tmp_path: Path, corpus: Path, server: FakeServer, capsys: pytest.CaptureFixture[str]
) -> None:
    other = answer().replace("fake-model-001", "another-model")
    server.replies = [says("other"), Reply(body=other)]

    assert predict(tmp_path, corpus, "live", "--max-calls", "10") == 1

    assert len(server.seen) == 2
    assert "more than one model" in capsys.readouterr().err


def test_changed_text_stops_before_any_call(
    tmp_path: Path, corpus: Path, server: FakeServer, capsys: pytest.CaptureFixture[str]
) -> None:
    assert predict(tmp_path, corpus, "live", "--max-calls", "3") == 0
    corpus_of(corpus, ACCESSIONS, text="A rewritten filing.")

    for mode in ("live", "recorded"):
        assert predict(tmp_path, corpus, mode, "--max-calls", "3") == 1
    assert len(server.seen) == 3
    assert "has changed" in capsys.readouterr().err


def test_live_without_a_limit_is_refused(tmp_path: Path, corpus: Path, server: FakeServer) -> None:
    with pytest.raises(SystemExit):
        predict(tmp_path, corpus, "live")

    args = cli.build_parser().parse_args(
        ["predict-llm", "--corpus", str(corpus), "--out", "x", "--mode", "live"]
    )
    assert zero_shot.run(args) == 2
    assert server.seen == []


def test_live_without_settings_names_them(
    tmp_path: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert predict(tmp_path, corpus, "live", "--max-calls", "3") == 1
    assert "LLM_API_KEY" in capsys.readouterr().err


# --- recorded ---


def test_recorded_mode_names_what_is_missing(
    tmp_path: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert predict(tmp_path, corpus, "recorded") == 1

    assert "3 of 3 filings still have no answer" in capsys.readouterr().err
    assert not (tmp_path / "llm.parquet").exists()


def test_a_changed_prompt_refuses_old_recordings(
    tmp_path: Path,
    corpus: Path,
    server: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert predict(tmp_path, corpus, "live", "--max-calls", "3") == 0
    edited = tmp_path / "events.yaml"
    original = zero_shot.PROMPT_PATH.read_text(encoding="utf-8")
    edited.write_text(original.replace("You classify", "You sort"), encoding="utf-8")
    monkeypatch.setattr(zero_shot, "PROMPT_PATH", edited)

    for mode in ("recorded", "live"):
        assert predict(tmp_path, corpus, mode, "--max-calls", "3") == 1
    assert len(server.seen) == 3
    assert "different prompt" in capsys.readouterr().err


def test_made_up_answers_cover_the_fifty_committed_filings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    listed = (FIXTURES / "sec" / "accessions.txt").read_text(encoding="utf-8").splitlines()
    accessions = [line.split()[1] for line in listed]
    corpus = corpus_of(tmp_path / "fifty.parquet", accessions)

    code = predict(tmp_path, corpus, "recorded", "--recordings", str(MADE_UP))

    assert code == 0
    found = predictions(tmp_path)
    assert found.height == 50
    assert found["model_version"][0].startswith("llm-made-up-")
    assert found["abstained"].sum() == 2
    records, _ = read_folder(MADE_UP)
    assert all(record.made_up and record.input_tokens == 0 for record in records)
    assert "made up" in capsys.readouterr().out


def test_made_up_answers_are_not_taken_for_paid_ones(tmp_path: Path, server: FakeServer) -> None:
    listed = (FIXTURES / "sec" / "accessions.txt").read_text(encoding="utf-8").split()
    corpus = corpus_of(tmp_path / "one.parquet", [listed[1]])
    folder = tmp_path / "recordings"
    folder.mkdir()
    for path in MADE_UP.iterdir():
        (folder / path.name).write_bytes(path.read_bytes())

    assert predict(tmp_path, corpus, "live", "--max-calls", "1") == 0

    assert len(server.seen) == 1
    assert not predictions(tmp_path)["model_version"][0].startswith("llm-made-up")


# --- mock and the rest ---


def test_mock_runs_to_the_end_without_network_or_recordings(tmp_path: Path, corpus: Path) -> None:
    assert predict(tmp_path, corpus, "mock", "--max-calls", "3") == 0

    found = predictions(tmp_path)
    assert found.height == 3
    assert found["model_version"][0].startswith("llm-mock-")
    assert not (tmp_path / "recordings").exists()


def test_split_and_limit_choose_the_filings(tmp_path: Path, corpus_path: Path) -> None:
    assert predict(tmp_path, corpus_path, "mock", "--split", "validation", "--limit", "4") == 0

    found = predictions(tmp_path)
    assert found.height == 4
    assert set(found["split"]) == {"validation"}


def test_the_guidance_task_is_not_here_yet(tmp_path: Path, corpus: Path) -> None:
    assert predict(tmp_path, corpus, "mock", "--task", "guidance") == 2


def test_a_run_of_unreadable_answers_stops_before_paying_for_more(
    tmp_path: Path, server: FakeServer, capsys: pytest.CaptureFixture[str]
) -> None:
    many = corpus_of(tmp_path / "many.parquet", [f"0000001001-24-{n:06d}" for n in range(60)])
    server.replies = [Reply(body=answer(content="Earnings, I think."))] * 60

    assert predict(tmp_path, many, "live", "--max-calls", "100") == 1

    assert len(server.seen) == zero_shot.CHECK_AFTER
    assert len(read_folder(tmp_path / "recordings")[0]) == zero_shot.CHECK_AFTER
    assert "could not be read" in capsys.readouterr().err


def test_a_few_unreadable_answers_do_not_stop_a_run(tmp_path: Path, server: FakeServer) -> None:
    many = corpus_of(tmp_path / "many.parquet", [f"0000001001-24-{n:06d}" for n in range(30)])
    bad = Reply(body=answer(content="?"))
    server.replies = [bad] * (zero_shot.CHECK_AFTER // 2) + [says("other")] * 20

    assert predict(tmp_path, many, "live", "--max-calls", "100") == 0

    assert len(server.seen) == 30


def many_filings(tmp_path: Path, count: int) -> Path:
    return corpus_of(tmp_path / "many.parquet", [f"0000001001-24-{n:06d}" for n in range(count)])


def refusals(count: int) -> list[Reply]:
    return [Reply(400, "content not allowed")] * count


def test_a_refusal_is_saved_even_if_the_run_stops_later(
    tmp_path: Path, corpus: Path, server: FakeServer
) -> None:
    server.replies = [*refusals(1), says("other")]

    assert predict(tmp_path, corpus, "live", "--max-calls", "2") == 1

    saved, _ = read_folder(tmp_path / "recordings")
    assert {record.accession: record.answer != "" for record in saved} == {
        ACCESSIONS[0]: False,
        ACCESSIONS[1]: True,
    }


def test_many_refused_filings_in_a_row_do_not_stop_the_run_for_good(
    tmp_path: Path, server: FakeServer
) -> None:
    """A trial request shows the server still takes others, so the refusals are the filings'."""
    refused = zero_shot.FAILURES_IN_A_ROW + 2
    trial = says("other")
    server.replies = [*refusals(zero_shot.FAILURES_IN_A_ROW), trial, *refusals(2)]

    assert predict(tmp_path, many_filings(tmp_path, 10), "live", "--max-calls", "20") == 0

    assert len(server.seen) == 11  # ten filings and the trial
    assert predictions(tmp_path)["abstained"].sum() == refused
    assert len(read_folder(tmp_path / "recordings")[0]) == 10
    sent = server.seen[zero_shot.FAILURES_IN_A_ROW].body["messages"][1]["content"]
    assert zero_shot.TRIAL_TEXT in sent


def test_a_refusal_at_the_very_end_is_checked_and_saved(
    tmp_path: Path, corpus: Path, server: FakeServer
) -> None:
    server.replies = [says("other"), says("other"), *refusals(1), says("other")]

    assert predict(tmp_path, corpus, "live", "--max-calls", "10") == 0

    assert len(server.seen) == 4
    assert predictions(tmp_path)["abstained"].to_list() == [False, False, True]


def mixed_corpus(path: Path) -> pl.DataFrame:
    """200 test filings: a quarter from unseen companies, the label mix changing over time."""
    rows = []
    for n in range(200):
        unseen = n % 4 == 0
        labels = ["item_2_02"] if n < 100 else ["item_5_02"] if n < 160 else ["item_8_01", "other"]
        rows.append(
            {
                "accession": f"{2001 if unseen else 1001:010d}-24-{n:06d}",
                "cik": 2001 if unseen else 1001,
                "company": "Example Company",
                "acceptance_ts": datetime(2024, 1 + n // 20, 1 + n % 20, tzinfo=UTC),
                "text": f"Filing {n}.",
                "labels": labels,
                "split": "test",
                "heldout_company": unseen,
            }
        )
    df = pl.DataFrame(rows)
    schemas.write_corpus(df, path)
    return df


def sampled(tmp_path: Path, corpus: Path, *extra: str) -> list[str]:
    assert predict(tmp_path, corpus, "mock", "--limit", "40", *extra) == 0
    return predictions(tmp_path)["accession"].to_list()


def test_a_limit_takes_a_sample_spread_like_the_split(tmp_path: Path) -> None:
    df = mixed_corpus(tmp_path / "mixed.parquet")

    chosen = df.filter(pl.col("accession").is_in(sampled(tmp_path, tmp_path / "mixed.parquet")))

    assert chosen.height == 40
    assert chosen["heldout_company"].sum() == 10
    counts = dict(chosen["labels"].explode().value_counts().iter_rows())
    assert counts == {"item_2_02": 20, "item_5_02": 12, "item_8_01": 8, "other": 8}
    assert chosen["acceptance_ts"].dt.month().max() == 10


def test_the_sample_is_the_same_every_time_and_follows_the_seed(tmp_path: Path) -> None:
    mixed_corpus(tmp_path / "mixed.parquet")
    corpus = tmp_path / "mixed.parquet"

    first = sampled(tmp_path, corpus)

    assert sampled(tmp_path, corpus) == first
    assert sampled(tmp_path, corpus, "--seed", "7") != first
    assert first == sorted(first, key=lambda accession: int(accession[-6:]))  # corpus order


def test_the_shares_of_the_sample_are_printed_beside_the_splits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mixed_corpus(tmp_path / "mixed.parquet")

    sampled(tmp_path, tmp_path / "mixed.parquet")

    printed = capsys.readouterr().out
    assert "40 of 200 test filings" in printed
    rows = {line.split()[0]: line.split()[1:] for line in printed.splitlines() if "%" in line}
    assert rows["unseen_companies"] == ["25.0%", "25.0%"]
    assert rows["item_2_02"] == ["50.0%", "50.0%"]
    assert rows["item_1_01"] == ["0.0%", "0.0%"]


def test_a_limit_the_split_does_not_reach_takes_everything_and_says_nothing(
    tmp_path: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert predict(tmp_path, corpus, "mock", "--limit", "99") == 0

    assert predictions(tmp_path).height == 3
    assert "sample" not in capsys.readouterr().out


def test_thinking_is_switched_off_in_every_request(
    tmp_path: Path, corpus: Path, server: FakeServer
) -> None:
    """With it on, the reasoning is billed and can use up the reply limit."""
    assert predict(tmp_path, corpus, "live", "--max-calls", "3") == 0

    assert [request.body["thinking"] for request in server.seen] == [{"type": "disabled"}] * 3


def test_a_change_of_request_settings_changes_the_prompt_hash(tmp_path: Path) -> None:
    original = zero_shot.PROMPT_PATH.read_text(encoding="utf-8")
    edited = tmp_path / "events.yaml"
    edited.write_text(original.replace("type: disabled", "type: enabled"), encoding="utf-8")

    assert edited.read_text(encoding="utf-8") != original
    assert zero_shot.load_prompt(edited).hash != zero_shot.load_prompt().hash


def test_mock_says_how_much_a_live_run_would_send(
    tmp_path: Path, corpus: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert predict(tmp_path, corpus, "mock") == 0

    prompt = zero_shot.load_prompt()
    texts = schemas.read_corpus(corpus)["text"].to_list()
    characters = sum(len(m["content"]) for text in texts for m in prompt.messages(text)[0])
    printed = capsys.readouterr().out
    assert f"A live run over these filings makes 3 calls with {characters:,} characters" in printed


CLIENT = FIXTURES / "llm" / "client.py"


class Client:
    """The stand-in command-line client, with the plan it follows and the calls it got."""

    def __init__(self, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.plan_path = folder / "plan.json"
        self.plan()
        command = [sys.executable, str(CLIENT), str(self.plan_path), "{system}"]
        monkeypatch.setenv("LLM_COMMAND", shlex.join(command))
        monkeypatch.setenv("LLM_MODEL", "fake-model")

    def plan(self, **plan: object) -> None:
        self.plan_path.write_text(json.dumps(plan), encoding="utf-8")

    @property
    def calls(self) -> list[dict[str, Any]]:
        log = self.plan_path.with_suffix(".log")
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Client:
    return Client(tmp_path, monkeypatch)


def recorded(tmp_path: Path) -> list[str]:
    return sorted(record.accession for record in read_folder(tmp_path / "recordings")[0])


def test_a_command_can_answer_in_place_of_a_server(
    tmp_path: Path, corpus: Path, client: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    client.plan(answer='{"labels": ["item_8_01"]}')

    assert predict(tmp_path, corpus, "live", "--max-calls", "3") == 0

    prompt = zero_shot.load_prompt()
    assert {call["system"] for call in client.calls} == {prompt.system}
    assert sorted(call["said"] for call in client.calls) == sorted(
        prompt.messages(text)[0][1]["content"] for text in schemas.read_corpus(corpus)["text"]
    )
    record = read_folder(tmp_path / "recordings")[0][0]
    assert (record.model, record.input_tokens, record.output_tokens) == ("fake-model", 642, 9)
    live = predictions(tmp_path)

    monkeypatch.delenv("LLM_COMMAND")
    assert predict(tmp_path, corpus, "recorded") == 0
    assert predictions(tmp_path).equals(live)


def test_no_more_than_four_commands_run_at_once(tmp_path: Path, client: Client) -> None:
    client.plan(delay=0.3)

    assert predict(tmp_path, many_filings(tmp_path, 12), "live", "--max-calls", "12") == 0

    calls = client.calls
    at_once = [
        sum(other["started"] <= call["started"] < other["ended"] for other in calls)
        for call in calls
    ]
    assert len(calls) == 12
    assert 1 < max(at_once) <= 4


def test_a_usage_limit_stops_the_run_and_the_next_one_carries_on(
    tmp_path: Path, client: Client, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = many_filings(tmp_path, 12)
    client.plan(fail_on="Number 0.", problem="You've hit your usage limit", delay=0.05)

    assert predict(tmp_path, corpus, "live", "--max-calls", "12") == 1

    saved = recorded(tmp_path)
    assert "usage limit" in capsys.readouterr().err
    assert len(client.calls) < 12, "no new call once the limit was reported"
    assert len(saved) == len(client.calls) - 1, "answers already under way were kept"

    client.plan()
    assert predict(tmp_path, corpus, "live", "--max-calls", "12") == 0
    assert len(recorded(tmp_path)) == 12
    assert len(client.calls) == 12 + 1


def test_an_answer_from_another_model_stops_the_run(
    tmp_path: Path, corpus: Path, client: Client, capsys: pytest.CaptureFixture[str]
) -> None:
    client.plan(models=["fake-model", "other-model"])

    assert predict(tmp_path, corpus, "live", "--max-calls", "3") == 1

    assert "other-model" in capsys.readouterr().err
    assert recorded(tmp_path) == []


def test_a_command_run_keeps_to_the_limit(tmp_path: Path, client: Client) -> None:
    assert predict(tmp_path, many_filings(tmp_path, 8), "live", "--max-calls", "5") == 1

    assert len(client.calls) == 5
    assert len(recorded(tmp_path)) == 5

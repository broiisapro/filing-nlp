"""A live run that stops, by force or at a usage limit, and is run again."""

import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from test_llm import Client, many_filings, predict, recorded

from filing_nlp.llm import resume
from filing_nlp.llm.recordings import read_folder


@pytest.fixture(autouse=True)
def no_settings_from_this_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_EXTRA_HEADERS", "LLM_COMMAND"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Client:
    return Client(tmp_path, monkeypatch)


def command(tmp_path: Path, corpus: Path, *extra: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "filing_nlp.cli",
        "predict-llm",
        "--corpus",
        str(corpus),
        "--out",
        str(tmp_path / "llm.parquet"),
        "--mode",
        "live",
        "--recordings",
        str(tmp_path / "recordings"),
        *extra,
    ]


def test_a_run_killed_midway_loses_no_saved_answer_and_asks_none_again(
    tmp_path: Path, client: Client
) -> None:
    corpus = many_filings(tmp_path, 24)
    client.plan(delay=0.3)
    run = subprocess.Popen(command(tmp_path, corpus, "--max-calls", "24"))
    deadline = time.monotonic() + 60
    while len(read_folder(tmp_path / "recordings")[0]) < 4:
        assert run.poll() is None and time.monotonic() < deadline, "the run saved nothing"
        time.sleep(0.02)
    run.send_signal(signal.SIGKILL)
    run.wait()
    time.sleep(1.0)  # the commands that were under way finish on their own
    saved = recorded(tmp_path)
    before = len(client.calls)
    assert 4 <= len(saved) < 24

    client.plan()
    assert predict(tmp_path, corpus, "live", "--max-calls", "24") == 0

    records = read_folder(tmp_path / "recordings")[0]
    assert len(records) == len({record.accession for record in records}) == 24
    assert set(saved) <= {record.accession for record in records}
    assert len(client.calls) - before == 24 - len(saved), "only the unanswered were asked"


def test_the_wrapper_waits_out_a_usage_limit_and_finishes(
    tmp_path: Path, client: Client, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = many_filings(tmp_path, 8)
    client.plan(fail_on="Number 5.", problem="You've hit your usage limit")
    waits: list[float] = []

    def lift_the_limit(seconds: float) -> None:
        waits.append(seconds)
        client.plan()

    code = resume.resume(command(tmp_path, corpus), max_calls=20, sleep=lift_the_limit)

    assert code == 0
    assert waits == [resume.UNNAMED_WAIT]
    assert len(recorded(tmp_path)) == 8
    assert len(client.calls) == 8 + 1


def test_the_wrappers_limit_counts_the_calls_of_every_run(tmp_path: Path, client: Client) -> None:
    corpus = many_filings(tmp_path, 12)
    client.plan(fail_on="Number 5.", problem="You've hit your usage limit")

    code = resume.resume(command(tmp_path, corpus), max_calls=10, sleep=lambda seconds: None)

    assert code == 1
    assert len(client.calls) == 10


def test_the_wrapper_gives_up_when_nothing_new_is_answered(tmp_path: Path, client: Client) -> None:
    corpus = many_filings(tmp_path, 8)
    client.plan(fail_on="Filing", problem="You've hit your usage limit")
    waits: list[float] = []

    assert resume.resume(command(tmp_path, corpus), max_calls=100, sleep=waits.append) == 1

    assert len(waits) == resume.MOST_WITHOUT_AN_ANSWER - 1
    assert recorded(tmp_path) == []


def test_the_wrapper_does_not_restart_after_another_kind_of_stop(
    tmp_path: Path, client: Client
) -> None:
    corpus = many_filings(tmp_path, 8)
    client.plan(fail_on="Filing", problem="Not logged in · Please run /login")
    waits: list[float] = []

    assert resume.resume(command(tmp_path, corpus), max_calls=100, sleep=waits.append) == 1

    assert waits == []


NOON = datetime(2026, 12, 22, 12, 0, tzinfo=ZoneInfo("America/New_York"))


@pytest.mark.parametrize(
    ("message", "seconds"),
    [
        (f"usage limit reached|{int(NOON.timestamp()) + 7200}", 7200),
        (f"usage limit reached|{int(NOON.timestamp()) - 7200}", 0),
        ("You've hit your limit · resets 5pm (America/New_York)", 5 * 3600),
        ("5-hour limit reached ∙ resets 2:30pm (America/New_York)", 2.5 * 3600),
        ("You've hit your limit · resets 11am (America/New_York)", 23 * 3600),
        ("limit reached · resets 4pm (Europe/London)", 23 * 3600),
        ("Weekly limit reached · resets Dec 24 at 1pm (America/New_York)", 49 * 3600),
        ("Weekly limit reached · resets Jan 2, 12pm (America/New_York)", 11 * 24 * 3600),
        ("You've hit your usage limit", None),
        ("limit reached, resets Feb 30 at 1pm", None),
    ],
)
def test_the_wait_lasts_until_the_time_the_message_names(
    message: str, seconds: float | None
) -> None:
    waited = resume.wait_until_reset(message, NOON)

    expected = resume.UNNAMED_WAIT if seconds is None else max(seconds, 0) + resume.SLACK
    assert waited == pytest.approx(expected)


def test_the_wrapper_needs_a_command_and_a_limit_of_its_own(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert resume.main(["--max-calls", "5", "--"]) == 2
    assert resume.main(["--max-calls", "5", "--", "predict", "--max-calls", "9"]) == 2
    with pytest.raises(SystemExit):
        resume.main(["--", "predict"])

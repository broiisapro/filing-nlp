"""Labels for the listed test releases, made by a language model. No real model is called."""

import json
import shlex
import sys
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from test_llm_provider import CLIENT

from filing_nlp.corpus import guidance
from filing_nlp.labeling import release_list
from filing_nlp.llm import release_labels, silver
from filing_nlp.llm.provider import LIMIT_REACHED
from filing_nlp.llm.recordings import read_folder

ROOT = Path(__file__).resolve().parents[1]
COMMITTED = ROOT / "recordings" / "release-labels"
YEARS = [2019] * 3 + [2023] * 2 + [2024] * 6 + [2025] * 4
LISTED = [5, 6, 7, 11]  # places in YEARS of the releases on the list


@pytest.fixture(autouse=True)
def no_settings_from_this_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_EXTRA_HEADERS", "LLM_COMMAND"):
        monkeypatch.delenv(name, raising=False)


def accession(number: int) -> str:
    return f"0000001001-{YEARS[number] % 100:02d}-{number:06d}"


def text(number: int) -> str:
    return f"Example Company reports results for the year. Release number {number}. " * 5


@pytest.fixture
def source(tmp_path: Path) -> Path:
    rows = [
        {
            "accession": accession(n),
            "cik": 1001 + n % 3,
            "company": "Example Company",
            "acceptance_ts": datetime(year, 3, 1 + n, tzinfo=UTC),
            "url": f"https://www.sec.gov/Archives/release-{n}.htm",
            "text": text(n),
            "split": "test" if year >= 2024 else "validation" if year == 2023 else "train",
            "heldout_company": False,
        }
        for n, year in enumerate(YEARS)
    ]
    path = tmp_path / "guidance.parquet"
    guidance.write_releases(pl.DataFrame(rows, schema=guidance.COLUMNS), path)
    return path


def write_list(path: Path, numbers: list[int], texts: dict[int, str] | None = None) -> None:
    releases = [
        {
            "accession": accession(n),
            "text_sha256": sha256((texts or {}).get(n, text(n)).encode()).hexdigest(),
        }
        for n in numbers
    ]
    path.write_text(json.dumps({"releases": releases}), encoding="utf-8")


@pytest.fixture(autouse=True)
def listed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "listed.json"
    write_list(path, LISTED)
    monkeypatch.setattr(silver, "LIST_PATH", path)
    return path


def says(label: str, reason: str = "The outlook section says so.") -> str:
    return json.dumps({"reason": reason, "label": label})


def client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    **plan: Any,
) -> Path:
    """Set up the command of one model. Returns the log of its calls."""
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"models": [name], "answer": says("none")} | plan))
    words = [sys.executable, str(CLIENT), str(path), "{system}"]
    monkeypatch.setenv("LLM_COMMAND", shlex.join(words))
    monkeypatch.setenv("LLM_MODEL", name)
    return path.with_suffix(".log")


def calls(log: Path) -> list[dict[str, Any]]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines()]


def ask(tmp_path: Path, source: Path, step: str, *extra: str, most: int = 20) -> int:
    return release_labels.main(
        [
            step,
            "--corpus",
            str(source),
            "--recordings",
            str(tmp_path / "recordings" / step),
            "--max-calls",
            str(most),
            *extra,
        ]
    )


def build(tmp_path: Path, source: Path, *extra: str) -> tuple[int, list[dict[str, Any]]]:
    out = tmp_path / "labels.jsonl"
    code = release_labels.main(
        [
            "labels",
            "--corpus",
            str(source),
            "--recordings",
            str(tmp_path / "recordings"),
            "--out",
            str(out),
            *extra,
        ]
    )
    rows = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    return code, rows


def two_passes(tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The passes agree on releases 5 and 6, and differ on 7 and 11."""
    client(
        tmp_path,
        monkeypatch,
        "model-one",
        answers=[
            ["number 5.", says("raised", "Raised by one.")],
            ["number 7.", says("maintained", "Confirmed, says one.")],
            ["number 11.", "no idea"],
        ],
    )
    assert ask(tmp_path, source, "first") == 0
    client(
        tmp_path,
        monkeypatch,
        "model-two",
        answers=[
            ["number 5.", says("raised", "Raised by two.")],
            ["number 7.", says("initiated", "New, says two.")],
            ["number 11.", says("lowered", "Lowered, says two.")],
        ],
    )
    assert ask(tmp_path, source, "second") == 0


def test_two_passes_and_a_third_where_they_differ(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    two_passes(tmp_path, source, monkeypatch)
    log = client(
        tmp_path,
        monkeypatch,
        "model-one-again",
        answers=[
            ["number 7.", says("maintained", "It confirms.")],
            ["number 11.", says("lowered", "It lowers.")],
        ],
    )
    assert ask(tmp_path, source, "settled") == 0
    assert len(calls(log)) == 2
    capsys.readouterr()

    monkeypatch.delenv("LLM_COMMAND")
    monkeypatch.delenv("LLM_MODEL")
    code, rows = build(tmp_path, source)

    assert code == 0
    assert [row["accession"] for row in rows] == [accession(n) for n in LISTED]
    assert [row["label"] for row in rows] == ["raised", "none", "maintained", "lowered"]
    assert [row["settled"] for row in rows] == [False, False, True, True]
    assert [row["first_label"] for row in rows] == ["raised", "none", "maintained", None]
    assert [row["second_label"] for row in rows] == ["raised", "none", "initiated", "lowered"]
    assert rows[2]["reason"] == "It confirms."
    assert rows[0]["reason"] == "Raised by one."
    assert {row["labelled_by"] for row in rows} == {"language model"}
    assert "model-" not in json.dumps(rows)
    said = capsys.readouterr().out
    assert "agree on 2 of 4 (50.0%)" in said
    assert "2 settled by the third" in said
    assert "kappa 0." in said

    assert build(tmp_path, source) == (0, rows)


def test_the_third_reading_sees_both_answers_without_knowing_whose(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    two_passes(tmp_path, source, monkeypatch)
    log = client(tmp_path, monkeypatch, "model-three")
    assert ask(tmp_path, source, "settled") == 0

    (seven,) = [call for call in calls(log) if "number 7." in call["said"]]
    for part in ("Confirmed, says one.", "New, says two.", "maintained", "initiated"):
        assert part in seven["said"]
    assert "model-" not in seven["said"] + seven["system"]
    (eleven,) = [call for call in calls(log) if "number 11." in call["said"]]
    assert "no readable answer" in eleven["said"]
    assert "Lowered, says two." in eleven["said"]


def test_the_prompt_holds_the_labels_and_the_rules() -> None:
    system = release_labels.load_prompts()[0].system
    for label in silver.LABELS:
        assert f"\n{label}:" in system
    for words in ("withdrawn", "midpoint", "earnings per share", "revenue", "reason"):
        assert words in system


def test_a_release_of_the_training_split_is_refused(
    tmp_path: Path,
    source: Path,
    listed: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_list(listed, [*LISTED, 0])
    log = client(tmp_path, monkeypatch, "model-one")

    assert ask(tmp_path, source, "first") == 1

    assert "only releases of the test split" in capsys.readouterr().err
    assert calls(log) == []


def test_a_listed_release_whose_text_changed_is_refused(
    tmp_path: Path,
    source: Path,
    listed: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_list(listed, LISTED, {6: "another text"})
    log = client(tmp_path, monkeypatch, "model-one")

    assert ask(tmp_path, source, "first") == 1

    assert "changed" in capsys.readouterr().err
    assert calls(log) == []


def test_only_the_command_is_asked(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("LLM_MODEL", "model-one")
    monkeypatch.setenv("LLM_API_KEY", "placeholder-for-the-key")

    assert ask(tmp_path, source, "first") == 1

    assert "LLM_COMMAND" in capsys.readouterr().err


def test_a_limit_of_calls_is_required(tmp_path: Path, source: Path) -> None:
    with pytest.raises(SystemExit):
        release_labels.main(["first", "--recordings", str(tmp_path / "first")])


def test_each_step_keeps_to_its_own_folder(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = client(tmp_path, monkeypatch, "model-one")
    code = release_labels.main(
        ["second", "--recordings", str(tmp_path / "first"), "--max-calls", "5"]
    )

    assert code == 1
    assert "named second" in capsys.readouterr().err
    assert calls(log) == []


def test_a_stopped_pass_carries_on_without_asking_twice(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log = client(tmp_path, monkeypatch, "model-one")
    assert ask(tmp_path, source, "first", most=2) == 1
    assert "\n2 requests sent" in capsys.readouterr().err

    assert ask(tmp_path, source, "first") == 0

    assert len(calls(log)) == len(LISTED)
    records, _ = read_folder(tmp_path / "recordings" / "first")
    assert sorted(record.accession for record in records) == sorted(map(accession, LISTED))


def test_a_usage_limit_stops_the_pass_and_saves_no_answer_for_it(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    client(
        tmp_path,
        monkeypatch,
        "model-one",
        fail_on="number 7.",
        problem="You've hit your session limit, resets 5pm",
    )

    assert ask(tmp_path, source, "first") == 1

    said = capsys.readouterr().err
    assert LIMIT_REACHED in said
    assert "requests sent" in said
    records, _ = read_folder(tmp_path / "recordings" / "first")
    assert accession(7) not in [record.accession for record in records]


def test_a_trial_takes_test_releases_that_are_not_listed(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = client(tmp_path, monkeypatch, "model-one")

    assert ask(tmp_path, source, "first", "--trial", "4") == 0

    records, _ = read_folder(tmp_path / "recordings" / "first")
    asked = {record.accession for record in records}
    outside = {accession(n) for n, year in enumerate(YEARS) if year >= 2024 and n not in LISTED}
    assert len(asked) == len(calls(log)) == 4
    assert asked <= outside


def test_labels_need_every_answer(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    two_passes(tmp_path, source, monkeypatch)

    code, rows = build(tmp_path, source)

    assert (code, rows) == (1, [])
    assert "2 releases still to be settled" in capsys.readouterr().err


def test_an_unreadable_third_answer_leaves_no_file(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    two_passes(tmp_path, source, monkeypatch)
    client(tmp_path, monkeypatch, "model-three", answer="no idea")
    assert ask(tmp_path, source, "settled") == 0

    code, rows = build(tmp_path, source)

    assert (code, rows) == (1, [])
    assert "no readable third answer" in capsys.readouterr().err


def test_the_two_passes_must_be_two_models(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    client(tmp_path, monkeypatch, "model-one")
    assert ask(tmp_path, source, "first") == 0
    assert ask(tmp_path, source, "second") == 0

    code, _ = build(tmp_path, source)

    assert code == 1
    assert "same model" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (says("raised", "Up."), ("raised", "Up.")),
        ('```json\n{"reason": "Up.\\n  Twice.", "label": "Raised"}\n```', ("raised", "Up. Twice.")),
        ('{"label": "raised"}', None),
        ('{"reason": " ", "label": "raised"}', None),
        ('{"reason": "Up.", "label": "increased"}', None),
        ("raised", None),
        ("", None),
    ],
)
def test_reading_an_answer(reply: str, expected: tuple[str, str] | None) -> None:
    assert release_labels.parse_reply(reply) == expected


def committed(step: str, prompt_hash: str) -> tuple[dict[str, tuple[str, str] | None], set[str]]:
    """The answers of one step in the repository, and the models that gave them."""
    records, cut_short = read_folder(COMMITTED / step)
    assert not cut_short
    assert {record.prompt_hash for record in records} == {prompt_hash}
    assert not any(record.made_up for record in records)
    assert len({record.accession for record in records}) == len(records)
    assert not any("@" in record.answer or "/Users/" in record.answer for record in records)
    said = {record.accession: release_labels.parse_reply(record.answer) for record in records}
    return said, {record.model for record in records}


def test_the_committed_answers_cover_the_listed_releases() -> None:
    """Turning them into labels needs the releases' text, which is not in the repository."""
    listed = set(
        release_list.read_sample(ROOT / "data" / "labels" / release_list.LIST_NAME).accessions
    )
    asked, settle = release_labels.load_prompts()

    first, one = committed("first", asked.hash)
    second, other = committed("second", asked.hash)
    third, _ = committed("settled", settle.hash)

    assert set(first) == set(second) == listed
    assert len(one) == len(other) == 1 and one != other
    agreed = {
        accession
        for accession in listed
        if (a := first[accession]) and (b := second[accession]) and a[0] == b[0]
    }
    assert set(third) == listed - agreed
    assert None not in third.values()

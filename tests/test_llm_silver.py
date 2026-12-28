"""`predict-llm --task guidance`: the silver labels. Nothing here calls a real model."""

import json
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest
import yaml
from test_llm import Client
from test_llm_provider import FakeServer, Reply, answer

from filing_nlp import cli
from filing_nlp.corpus import guidance
from filing_nlp.interfaces import Completion
from filing_nlp.labeling import release_list
from filing_nlp.llm import silver
from filing_nlp.llm.recordings import RecordingWriter, read_folder
from filing_nlp.models.llm_zero_shot import RESPONSE_FORMAT

PLACEHOLDER = "placeholder-for-the-key"
COMMITTED_LIST = silver.MODELS_PATH
# What is asked for in these tests, and what the fake server says wrote the answer.
ALLOWED = ["fake-model", "fake-model-001"]


@pytest.fixture(autouse=True)
def no_settings_from_this_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_EXTRA_HEADERS", "LLM_COMMAND"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def models_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "models.yaml"
    path.write_text(json.dumps({"models": ALLOWED}))  # JSON is YAML too
    monkeypatch.setattr(silver, "MODELS_PATH", path)
    return path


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


def says(label: str) -> Reply:
    return Reply(body=answer(content=json.dumps({"label": label})))


def releases(path: Path, years: list[int], companies: int = 3) -> Path:
    """One release for each entry of `years`, split as the corpus splits by year."""
    rows = [
        {
            "accession": f"0000001001-{year % 100:02d}-{n:06d}",
            "cik": 1001 + n % companies,
            "company": "Example Company",
            "acceptance_ts": datetime(year, 3, 1 + n % 27, tzinfo=UTC),
            "url": f"https://www.sec.gov/Archives/release-{n}.htm",
            "text": f"Example Company reports results for the year. Release number {n}. " * 5,
            "split": "test" if year >= 2024 else "validation" if year == 2023 else "train",
            "heldout_company": False,
        }
        for n, year in enumerate(years)
    ]
    guidance.write_releases(pl.DataFrame(rows, schema=guidance.COLUMNS), path)
    return path


YEARS = [2019] * 12 + [2023] * 4 + [2024] * 6 + [2025] * 2


@pytest.fixture
def source(tmp_path: Path) -> Path:
    return releases(tmp_path / "guidance.parquet", YEARS)


def label(tmp_path: Path, source: Path, mode: str, *extra: str) -> int:
    return cli.main(
        [
            "predict-llm",
            "--task",
            "guidance",
            "--corpus",
            str(source),
            "--out",
            str(tmp_path / "silver.parquet"),
            "--recordings",
            str(tmp_path / "recordings"),
            "--mode",
            mode,
            *([] if "--split" in extra else ["--split", "train"]),
            *extra,
        ]
    )


def written(tmp_path: Path) -> pl.DataFrame:
    return pl.read_parquet(tmp_path / "silver.parquet")


@pytest.mark.parametrize("size", [1, 5, 16, 1000])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_release_that_could_be_drawn_for_the_list_is_sampled(
    source: Path, size: int, seed: int
) -> None:
    sample = silver.silver_sample(guidance.read_releases(source), size, seed)

    assert sample.height == min(size, 16)
    assert set(sample["split"]) <= {"train", "validation"}
    assert sample["acceptance_ts"].dt.year().max() < 2024


def test_a_late_release_marked_as_training_is_left_out_too(source: Path) -> None:
    mislabelled = guidance.read_releases(source).with_columns(split=pl.lit("train"))

    sample = silver.silver_sample(mislabelled, 100, 0)

    assert sample.height == 16
    assert sample["acceptance_ts"].dt.year().max() == 2023


def test_the_sample_is_spread_over_the_splits_and_repeats(tmp_path: Path) -> None:
    frame = guidance.read_releases(releases(tmp_path / "many.parquet", [2020] * 60 + [2023] * 20))

    sample = silver.silver_sample(frame, 20, 3)

    assert dict(sample["split"].value_counts().iter_rows()) == {"train": 15, "validation": 5}
    assert sample.equals(silver.silver_sample(frame, 20, 3))
    assert not sample.equals(silver.silver_sample(frame, 20, 4))


@pytest.mark.parametrize("size", [40, 50, 79, 80])
def test_no_release_is_drawn_twice(tmp_path: Path, size: int) -> None:
    frame = guidance.read_releases(releases(tmp_path / "many.parquet", [2020] * 60 + [2023] * 20))

    for seed in range(20):
        drawn = silver.silver_sample(frame, size, seed)["accession"]
        assert drawn.n_unique() == len(drawn) == size


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"label": "raised"}', "raised"),
        ('```json\n{"label": " Lowered "}\n```', "lowered"),
        ('{"label": "none", "why": "no outlook"}', "none"),
        ('{"label": "up"}', None),
        ('{"labels": ["raised"]}', None),
        ("raised", None),
        ("", None),
    ],
)
def test_reading_a_label(reply: str, expected: str | None) -> None:
    assert silver.parse_label(reply) == expected


def test_the_prompt_names_every_label_and_carries_the_release() -> None:
    prompt = silver.load_prompt()

    messages, cut = prompt.messages("We now expect more revenue.")

    assert not cut
    assert all(f"\n{name}: " in messages[0]["content"] for name in silver.LABELS)
    assert "We now expect more revenue." in messages[1]["content"]


def test_a_long_release_keeps_its_start_and_its_outlook() -> None:
    filler = "Net sales by segment were as shown in the table.\n" * 2000
    outlook = "Full-year outlook: we are raising our guidance to 5 dollars.\n"
    text = f"Headline of the release.\n{filler}{outlook}{filler}"
    prompt = silver.load_prompt()

    messages, cut = prompt.messages(text)
    sent = messages[1]["content"]

    assert cut
    assert "Headline of the release." in sent
    assert "raising our guidance" in sent
    assert silver.count_pieces(sent) <= prompt.max_pieces + 50


def test_mock_runs_the_whole_line(
    tmp_path: Path, source: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert label(tmp_path, source, "mock", "--limit", "8") == 0

    out = written(tmp_path)
    assert out.columns == ["accession", "model", "model_version", "split", "label"]
    assert set(out["model"]) == {"llm-silver"}
    assert out.height == 8
    assert set(out["label"]) == {"none"}
    assert out["model_version"][0].startswith("llm-mock-")
    assert "8 calls" in capsys.readouterr().out


def test_without_a_limit_up_to_three_thousand_are_taken(tmp_path: Path, source: Path) -> None:
    assert label(tmp_path, source, "mock") == 0

    assert written(tmp_path).height == 16
    assert silver.SAMPLE == 3000


def test_live_labels_are_recorded_and_replay_without_a_key(
    tmp_path: Path, source: Path, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.replies = [says("raised"), says("maintained"), says("sideways")]

    assert label(tmp_path, source, "live", "--limit", "3", "--max-calls", "3") == 0

    live = written(tmp_path)
    assert live["label"].to_list() == ["raised", "maintained", None]
    assert len(read_folder(tmp_path / "recordings")[0]) == 3
    assert server.seen[0].body["thinking"] == {"type": "disabled"}
    monkeypatch.delenv("LLM_API_KEY")
    assert label(tmp_path, source, "recorded", "--limit", "3") == 0
    assert written(tmp_path).equals(live)


def says_as(model: str) -> Reply:
    """A reply that reports `model` as the one that wrote it."""
    return Reply(body=json.dumps(json.loads(says("raised").body or "") | {"model": model}))


# Not on the list: another name, a listed one with something before or after it, and part of one.
UNLISTED = ["another-model", "some-route/fake-model", "fake-model-2", "fake"]
REFUSAL = "not a model listed"


def saved_answers(tmp_path: Path, source: Path, model: str) -> None:
    """Three training answers in the recordings, as `model` gave them."""
    prompt = silver.load_prompt()
    writer = RecordingWriter(tmp_path / "recordings", prompt.hash)
    chosen = silver.silver_sample(guidance.read_releases(source), 3, 0)
    for row in chosen.iter_rows(named=True):
        messages, _ = prompt.messages(row["text"])
        reply = Completion('{"label": "raised"}', 120, 7, model)
        writer.add(row["accession"], messages, RESPONSE_FORMAT, reply)


@pytest.mark.parametrize("model", UNLISTED)
def test_training_labels_are_not_asked_of_an_unlisted_model(
    tmp_path: Path,
    source: Path,
    server: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    model: str,
) -> None:
    monkeypatch.setenv("LLM_MODEL", model)

    assert label(tmp_path, source, "live", "--limit", "3", "--max-calls", "3") == 1

    assert server.seen == []
    assert REFUSAL in capsys.readouterr().err
    assert not (tmp_path / "silver.parquet").exists()


@pytest.mark.parametrize("model", UNLISTED)
def test_a_training_reply_from_an_unlisted_model_is_not_kept(
    tmp_path: Path,
    source: Path,
    server: FakeServer,
    capsys: pytest.CaptureFixture[str],
    model: str,
) -> None:
    server.replies = [says_as(model)]

    assert label(tmp_path, source, "live", "--limit", "3", "--max-calls", "3") == 1

    assert len(server.seen) == 1
    assert read_folder(tmp_path / "recordings")[0] == []
    assert REFUSAL in capsys.readouterr().err
    assert not (tmp_path / "silver.parquet").exists()


def test_an_unlisted_reply_to_the_trial_request_saves_nothing(
    tmp_path: Path, server: FakeServer
) -> None:
    # Five refusals in a row are followed by a trial request, which answers as another model.
    source = releases(tmp_path / "many.parquet", [2019] * 6)
    server.replies = [Reply(status=400, body="no")] * 5 + [says_as("another-model")]

    assert label(tmp_path, source, "live", "--max-calls", "20") == 1

    assert len(server.seen) == 6
    assert read_folder(tmp_path / "recordings")[0] == []


@pytest.mark.parametrize("model", UNLISTED)
def test_saved_answers_from_an_unlisted_model_do_not_become_training_labels(
    tmp_path: Path, source: Path, capsys: pytest.CaptureFixture[str], model: str
) -> None:
    saved_answers(tmp_path, source, model)

    assert label(tmp_path, source, "recorded", "--limit", "3") == 1

    assert REFUSAL in capsys.readouterr().err
    assert not (tmp_path / "silver.parquet").exists()


def test_capitals_do_not_matter_in_a_listed_name(
    tmp_path: Path, source: Path, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_MODEL", "Fake-Model")
    server.replies = [says_as("FAKE-MODEL-001")]

    assert label(tmp_path, source, "live", "--limit", "1", "--max-calls", "1") == 0

    assert written(tmp_path)["label"].to_list() == ["raised"]


@pytest.mark.parametrize("content", [None, "", "models: []", "models:", "reason: none yet"])
def test_without_a_list_every_model_is_refused(
    tmp_path: Path,
    source: Path,
    server: FakeServer,
    models_list: Path,
    capsys: pytest.CaptureFixture[str],
    content: str | None,
) -> None:
    models_list.unlink()
    if content is not None:
        models_list.write_text(content)

    assert label(tmp_path, source, "live", "--limit", "3", "--max-calls", "3") == 1
    assert server.seen == []
    assert REFUSAL in capsys.readouterr().err
    saved_answers(tmp_path, source, ALLOWED[0])
    assert label(tmp_path, source, "recorded", "--limit", "3") == 1
    assert REFUSAL in capsys.readouterr().err


@pytest.mark.parametrize("content", ["models: fake-model", "models: [", "- fake-model"])
def test_a_list_that_cannot_be_read_stops_the_run(
    tmp_path: Path,
    source: Path,
    server: FakeServer,
    models_list: Path,
    capsys: pytest.CaptureFixture[str],
    content: str,
) -> None:
    models_list.write_text(content)

    assert label(tmp_path, source, "live", "--limit", "3", "--max-calls", "3") == 1

    assert server.seen == []
    assert "is not a list of models" in capsys.readouterr().err


def test_the_committed_list_is_read_and_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(silver, "MODELS_PATH", COMMITTED_LIST)
    content = yaml.safe_load(COMMITTED_LIST.read_text(encoding="utf-8"))

    allowed = silver.allowed_models()

    assert allowed
    assert not allowed & set(ALLOWED)
    assert content["reason"]
    assert content["terms"].startswith("https://")


def test_the_listed_test_releases_need_no_listed_model(
    tmp_path: Path,
    source: Path,
    server: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Nothing is trained on these: they are only compared with.
    release_listing(tmp_path / "listed.json", source, [20], monkeypatch)
    monkeypatch.setenv("LLM_MODEL", "another-model")
    server.replies = [says_as("another-model")]

    assert label(tmp_path, source, "live", "--split", "test", "--max-calls", "1") == 0


TERMS_NOTE = "the model and of the service it is called through"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Client:
    """A stand-in command in `LLM_COMMAND`, with the listed `fake-model` in `LLM_MODEL`."""
    client = Client(tmp_path, monkeypatch)
    client.plan(answer='{"label": "raised"}')
    return client


def test_training_labels_come_through_a_command_and_replay(
    tmp_path: Path,
    source: Path,
    client: Client,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert label(tmp_path, source, "live", "--limit", "3", "--max-calls", "3") == 0

    live = written(tmp_path)
    assert live["label"].to_list() == ["raised"] * 3
    assert len(client.calls) == 3
    assert [record.model for record in read_folder(tmp_path / "recordings")[0]] == [
        "fake-model"
    ] * 3
    assert TERMS_NOTE in capsys.readouterr().out
    monkeypatch.delenv("LLM_COMMAND")
    assert label(tmp_path, source, "recorded", "--limit", "3") == 0
    assert written(tmp_path).equals(live)


@pytest.mark.parametrize("model", UNLISTED)
def test_a_command_is_not_run_for_an_unlisted_model(
    tmp_path: Path,
    source: Path,
    client: Client,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    model: str,
) -> None:
    monkeypatch.setenv("LLM_MODEL", model)
    client.plan(answer='{"label": "raised"}', models=[model])  # only the list can refuse it

    assert label(tmp_path, source, "live", "--limit", "3", "--max-calls", "3") == 1

    assert client.calls == []
    assert REFUSAL in capsys.readouterr().err
    assert not (tmp_path / "silver.parquet").exists()


def test_a_command_is_not_run_without_a_model_named(
    tmp_path: Path,
    source: Path,
    client: Client,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("LLM_MODEL")

    assert label(tmp_path, source, "live", "--limit", "3", "--max-calls", "3") == 1

    assert client.calls == []
    assert "LLM_MODEL must name the model" in capsys.readouterr().err
    assert not (tmp_path / "silver.parquet").exists()


@pytest.mark.parametrize("models", [["another-model"], ["fake-model", "another-model"]])
def test_a_command_reply_from_another_model_is_not_kept(
    tmp_path: Path,
    source: Path,
    client: Client,
    capsys: pytest.CaptureFixture[str],
    models: list[str],
) -> None:
    client.plan(answer='{"label": "raised"}', models=models)

    assert label(tmp_path, source, "live", "--limit", "3", "--max-calls", "3") == 1

    assert client.calls
    assert read_folder(tmp_path / "recordings")[0] == []
    assert "the reply came from" in capsys.readouterr().err
    assert not (tmp_path / "silver.parquet").exists()


def test_saved_answers_are_checked_when_a_command_is_set(
    tmp_path: Path, source: Path, client: Client, capsys: pytest.CaptureFixture[str]
) -> None:
    saved_answers(tmp_path, source, "another-model")

    assert label(tmp_path, source, "live", "--limit", "3", "--max-calls", "3") == 1

    assert client.calls == []
    assert REFUSAL in capsys.readouterr().err
    assert not (tmp_path / "silver.parquet").exists()


def test_a_command_run_stops_at_the_limit_and_the_next_carries_on(
    tmp_path: Path, source: Path, client: Client, capsys: pytest.CaptureFixture[str]
) -> None:
    assert label(tmp_path, source, "live", "--limit", "5", "--max-calls", "2") == 1

    assert len(client.calls) == 2
    assert len(read_folder(tmp_path / "recordings")[0]) == 2
    assert "2 requests sent" in capsys.readouterr().err
    assert label(tmp_path, source, "live", "--limit", "5", "--max-calls", "3") == 0
    assert len(client.calls) == 5
    assert written(tmp_path)["label"].to_list() == ["raised"] * 5


def test_the_listed_test_releases_are_not_asked_of_a_command(
    tmp_path: Path,
    source: Path,
    client: Client,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    release_listing(tmp_path / "listed.json", source, [20], monkeypatch)

    assert label(tmp_path, source, "live", "--split", "test", "--max-calls", "1") == 1

    assert client.calls == []
    assert "not taken from the command" in capsys.readouterr().err
    assert not (tmp_path / "silver.parquet").exists()


def test_live_needs_a_limit_and_recorded_needs_answers(
    tmp_path: Path, source: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        label(tmp_path, source, "live")
    assert label(tmp_path, source, "recorded", "--limit", "3") == 1
    assert "3 of 3" in capsys.readouterr().err


def release_listing(
    path: Path, source: Path, rows: list[int], monkeypatch: pytest.MonkeyPatch
) -> list[str]:
    """A list of test releases, as `label-tool` writes it."""
    accessions = [guidance.read_releases(source)["accession"][row] for row in rows]
    listed = [{"accession": accession, "text_sha256": "0" * 64} for accession in accessions]
    path.write_text(json.dumps({"task": "guidance", "seed": 13, "releases": listed}))
    monkeypatch.setattr(silver, "LIST_PATH", path)
    return accessions


def test_the_list_read_is_the_committed_one() -> None:
    root = Path(__file__).resolve().parents[1]
    assert Path("data") / "labels" / release_list.LIST_NAME == silver.LIST_PATH
    assert len(release_list.read_sample(root / silver.LIST_PATH).releases) == release_list.SIZE


def test_the_test_split_is_the_listed_releases(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    listed = release_listing(tmp_path / "listed.json", source, [20, 16, 23], monkeypatch)

    assert label(tmp_path, source, "mock", "--split", "test") == 0

    out = written(tmp_path)
    assert out["accession"].to_list() == listed
    assert set(out["split"]) == {"test"}


def test_their_answers_are_kept_apart_from_the_training_labels(
    tmp_path: Path, source: Path, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    release_listing(tmp_path / "listed.json", source, [20, 16], monkeypatch)
    monkeypatch.chdir(tmp_path)
    server.replies = [says("raised"), says("none"), says("lowered")]
    command = ["predict-llm", "--task", "guidance", "--corpus", str(source), "--mode", "live"]

    assert cli.main([*command, "--out", "listed.parquet", "--max-calls", "2"]) == 0
    assert (
        cli.main(
            [
                *command,
                "--out",
                "train.parquet",
                "--max-calls",
                "1",
                "--split",
                "train",
                "--limit",
                "1",
            ]
        )
        == 0
    )

    assert len(read_folder(tmp_path / "recordings" / "guidance-test-releases")[0]) == 2
    assert len(read_folder(tmp_path / "recordings" / "guidance")[0]) == 1


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        (["--split", "test"], "label-tool"),
        (["--split", "validation"], "--split train"),
        (["--split", "test", "--limit", "2"], "--limit"),
    ],
)
def test_what_cannot_be_labelled(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
    expected: str,
) -> None:
    monkeypatch.setattr(silver, "LIST_PATH", tmp_path / "not-there.json")

    assert label(tmp_path, source, "mock", *extra) == 1
    assert expected in capsys.readouterr().err


def test_a_listed_release_that_is_not_in_the_file_is_an_error(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "listed.json"
    path.write_text('{"releases": [{"accession": "0000000000-24-000000"}]}')
    monkeypatch.setattr(silver, "LIST_PATH", path)

    assert label(tmp_path, source, "mock", "--split", "test") == 1
    assert "1 of the 1" in capsys.readouterr().err

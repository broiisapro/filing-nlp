"""The guidance model, on the tiny encoder. Every release and every label here is made up."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch
import yaml

from filing_nlp.corpus.guidance import write_releases
from filing_nlp.eval.guidance import load_labels
from filing_nlp.labeling import release_list
from filing_nlp.labeling.guidance import LABELS
from filing_nlp.models import artifact, finetune, predict, read_training_info

ROOT = Path(__file__).parents[1]
TINY_MODEL = ROOT / "tests" / "fixtures" / "tiny_model"
REAL_LIST = ROOT / "data" / "labels" / "guidance_test_releases.json"

CUES = {
    "raised": "The board raised the outlook for the year.",
    "lowered": "The company lowered its outlook after a loss.",
    "maintained": "Management reaffirmed the outlook.",
    "initiated": "This is the first outlook for the new year.",
    "none": "The company gives no outlook.",
}
FILLER = "Net revenue and income for the quarter were reported by the company. " * 4


def release(number: int, split: str, label: str, accession: str | None = None) -> dict[str, Any]:
    year = 2024 if split == "test" else 2021
    return {
        "accession": accession or f"0000000001-{year % 100}-{number:06d}",
        "cik": 1,
        "company": "Example Corp",
        "acceptance_ts": datetime(year, 5, 1, tzinfo=UTC),
        "url": "https://example.com/release.htm",
        "text": f"{CUES[label]} {FILLER} Release {number}.",
        "split": split,
        "heldout_company": False,
    }


def labels_for(rows: list[dict[str, Any]], **changes: Any) -> pl.DataFrame:
    names = list(CUES)
    values = {
        "accession": [row["accession"] for row in rows],
        "model": ["llm-silver"] * len(rows),
        "model_version": ["llm-made-up-0123456789ab"] * len(rows),
        "split": [row["split"] for row in rows],
        "label": [names[i % len(names)] for i in range(len(rows))],
    }
    return pl.DataFrame({**values, **changes}, schema_overrides={"label": pl.String})


@pytest.fixture
def rows() -> list[dict[str, Any]]:
    names = list(CUES)
    return [
        release(i, split, names[i % len(names)])
        for i, split in enumerate(["train"] * 40 + ["validation"] * 10 + ["test"] * 10)
    ]


class Files:
    """The files a run reads, and the run itself."""

    def __init__(self, folder: Path, rows: list[dict[str, Any]]) -> None:
        self.folder, self.rows = folder, rows
        self.releases, self.labels = folder / "guidance.parquet", folder / "silver.parquet"
        self.test_releases, self.out = folder / "test_releases.json", folder / "model-made-up"
        write_releases(pl.DataFrame(rows), self.releases)
        labels_for([row for row in rows if row["split"] != "test"]).write_parquet(self.labels)
        self.write_test_releases([row for row in rows if row["split"] == "test"])

    def write_test_releases(self, chosen: list[dict[str, Any]]) -> None:
        listed = tuple(
            release_list.Release(row["accession"], release_list.text_sha256(row["text"]))
            for row in chosen
        )
        release_list.write_sample(release_list.Sample("guidance", 13, listed), self.test_releases)

    def train(self, **changes: Any) -> int:
        config = {
            "task": "guidance",
            "base_model": str(TINY_MODEL),
            "corpus": str(self.releases),
            "labels": str(self.labels),
            "test_releases": str(self.test_releases),
            "out": str(self.out),
            "device": "cpu",
            "learning_rate": 5e-3,
            "epochs": 10,
            "patience": 100,
            "max_steps": 20,
            "max_tokens": 128,
            "tail_tokens": 32,
        }
        path = self.folder / "config.yaml"
        path.write_text(yaml.safe_dump({**config, **changes}), encoding="utf-8")
        return finetune.run(argparse.Namespace(config=str(path)))

    def predict(self, out: Path, split: str = "all", long_docs: str = "head-tail") -> int:
        return predict.run(
            argparse.Namespace(
                model=str(self.out),
                corpus=str(self.releases),
                split=split,
                out=str(out),
                device="cpu",
                limit=None,
                long_docs=long_docs,
            )
        )


@pytest.fixture
def files(tmp_path: Path, rows: list[dict[str, Any]]) -> Files:
    return Files(tmp_path, rows)


@pytest.fixture
def texts_seen(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every text that training turns into tokens."""
    seen: list[str] = []
    encode = predict.encode

    def spy(tokenizer: Any, texts: list[str], *sizes: int) -> list[list[int]]:
        seen.extend(texts)
        return encode(tokenizer, texts, *sizes)

    monkeypatch.setattr(predict, "encode", spy)
    return seen


def test_a_small_run_goes_from_training_to_predictions(files: Files, tmp_path: Path) -> None:
    assert files.train() == 0

    losses = json.loads((files.out / "training.json").read_text())["losses"]
    assert len(losses) == 20
    assert sum(losses[-4:]) < sum(losses[:4])
    out = tmp_path / "preds" / "ft-guidance-made-up.parquet"
    assert files.predict(out) == 0
    found = pl.read_parquet(out)
    assert found["accession"].to_list() == [row["accession"] for row in files.rows]
    assert set(found["label"]) <= set(LABELS)
    # The reader that scores them accepts the file.
    tests = [row["accession"] for row in files.rows if row["split"] == "test"]
    read = load_labels("ft-guidance-made-up", out.parent, tests)
    assert read is not None and len(read.answers) == 10


def test_no_listed_test_release_is_trained_on(files: Files, texts_seen: list[str]) -> None:
    """Even if the labels to train on hold some of them by mistake."""
    hidden = [files.rows[0], files.rows[7], files.rows[41]]
    files.write_test_releases(hidden)

    assert files.train(max_steps=2) == 0

    assert len(texts_seen) == 47
    assert not {row["text"] for row in hidden} & set(texts_seen)
    training = json.loads((files.out / "training.json").read_text())
    assert (training["training_filings"], training["validation_filings"]) == (38, 9)
    assert training["left_out"]["test_releases"] == 3


def test_none_of_the_releases_really_drawn_is_trained_on(tmp_path: Path) -> None:
    real = release_list.read_sample(REAL_LIST).accessions
    names = list(CUES)
    rows = [release(i, "train", names[i % 5], accession) for i, accession in enumerate(real)]
    rows += [release(1000 + i, "train", names[i % 5]) for i in range(20)]
    data = finetune.guidance_examples(pl.DataFrame(rows), labels_for(rows), REAL_LIST)

    assert len(real) == 300
    assert data.rows.height == 20
    assert not set(real) & set(data.rows["accession"])


def test_a_copy_of_a_listed_text_is_left_out_too(files: Files) -> None:
    copy = {**files.rows[0], "accession": "0000000009-21-000009"}
    files.write_test_releases([files.rows[0]])
    rows = [copy, files.rows[0], *files.rows[1:5]]

    data = finetune.guidance_examples(pl.DataFrame(rows), labels_for(rows), files.test_releases)

    assert data.rows["accession"].to_list() == [row["accession"] for row in files.rows[1:5]]
    assert data.left_out == {"test_releases": 2, "no_label": 0}


def test_refuses_to_train_without_the_list_of_test_releases(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    files.test_releases.unlink()

    assert files.train() == 1

    assert "test_releases.json" in capsys.readouterr().err
    assert not files.out.exists()


def test_a_release_without_a_readable_label_is_left_out(files: Files) -> None:
    rows = files.rows[:5]
    labels = labels_for(rows, label=["raised", None, "none", "lowered", None])

    data = finetune.guidance_examples(pl.DataFrame(rows), labels, files.test_releases)

    assert data.rows["label"].to_list() == ["raised", "none", "lowered"]
    assert data.left_out == {"test_releases": 0, "no_label": 2}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"label": ["raised", "up", "none", "none", "none"]}, "unknown labels"),
        ({"split": ["test"] * 5}, "split"),
        ({"split": ["validation"] * 5}, "split"),
        ({"accession": ["0000000001-21-000000"] * 5}, "more than once"),
        ({"accession": [f"0000000008-21-00000{i}" for i in range(5)]}, "no text"),
        ({"model_version": ["llm-made-up-0123456789ab"] * 4 + ["llm-0123456789ab"]}, "version"),
    ],
)
def test_refuses_labels_that_do_not_fit(files: Files, changes: Any, message: str) -> None:
    rows = files.rows[:5]
    with pytest.raises(ValueError, match=message):
        finetune.guidance_examples(
            pl.DataFrame(rows), labels_for(rows, **changes), files.test_releases
        )


def test_refuses_a_test_release_even_if_the_labels_call_it_training(files: Files) -> None:
    rows = files.rows[-5:]
    files.write_test_releases(files.rows[:1])
    labels = labels_for(rows, split=["train"] * 5)
    with pytest.raises(ValueError, match="split"):
        finetune.guidance_examples(pl.DataFrame(rows), labels, files.test_releases)


@pytest.mark.parametrize(
    ("model", "version", "made_up"),
    [
        ("llm-silver", "llm-0123456789ab", False),
        ("llm-silver", "llm-made-up-0123456789ab", True),
        ("llm-silver", "llm-mock-0123456789ab", True),
        ("somebody", "llm-0123456789ab", True),
    ],
)
def test_labels_count_as_made_up_unless_a_model_really_gave_them(
    files: Files, model: str, version: str, made_up: bool
) -> None:
    rows = files.rows[:5]
    labels = labels_for(rows, model=[model] * 5, model_version=[version] * 5)
    data = finetune.guidance_examples(pl.DataFrame(rows), labels, files.test_releases)
    assert data.made_up is made_up


def test_made_up_labels_are_marked_everywhere(files: Files, tmp_path: Path, capsys: Any) -> None:
    assert files.train(out=str(tmp_path / "model"), max_steps=2) == 1
    assert "made-up" in capsys.readouterr().err
    assert not (tmp_path / "model").exists()

    assert files.train(max_steps=2) == 0
    training = json.loads((files.out / "training.json").read_text())
    assert training["made_up_labels"] is True
    assert training["labels_version"] == "llm-made-up-0123456789ab"

    assert files.predict(tmp_path / "ft-guidance.parquet") == 1
    assert "ft-guidance-made-up.parquet" in capsys.readouterr().err
    assert not (tmp_path / "ft-guidance.parquet").exists()
    out = tmp_path / "ft-guidance-made-up.parquet"
    assert files.predict(out, split="test") == 0
    assert set(pl.read_parquet(out)["model"]) == {"ft-guidance-made-up"}


def test_a_model_from_real_labels_has_the_plain_name(files: Files, tmp_path: Path) -> None:
    trained = [row for row in files.rows if row["split"] != "test"]
    version = ["llm-0123456789ab"] * len(trained)
    labels_for(trained, model_version=version).write_parquet(files.labels)
    files.out = tmp_path / "model"

    assert files.train(max_steps=2) == 0
    out = tmp_path / "ft-guidance.parquet"
    assert files.predict(out, split="test") == 0
    assert set(pl.read_parquet(out)["model"]) == {"ft-guidance"}


def test_the_folder_says_how_the_model_was_made(files: Files) -> None:
    assert files.train(max_steps=2) == 0

    info = read_training_info(files.out).model_dump()
    assert info["task"] == "guidance"
    assert (
        len(info["corpus_hash"])
        == len(info["labels_hash"])
        == len(info["test_releases_hash"])
        == 64
    )
    assert info["excerpt"]["max_pieces"] == finetune.TrainConfig.model_fields["max_pieces"].default
    assert json.loads((files.out / "labels.json").read_text()) == list(LABELS)


def test_the_same_seed_gives_the_same_weights(files: Files, tmp_path: Path) -> None:
    assert files.train(max_steps=3) == 0
    again = tmp_path / "again-made-up"
    assert files.train(max_steps=3, out=str(again)) == 0
    weights = [(folder / "model.safetensors").read_bytes() for folder in (files.out, again)]
    assert weights[0] == weights[1]


def test_an_outlook_deep_inside_a_long_release_is_read(files: Files, texts_seen: Any) -> None:
    deep = "\n".join([FILLER] * 60 + ["Outlook: we raised our forecast."] + [FILLER] * 60)
    files.rows[0]["text"] = deep
    write_releases(pl.DataFrame(files.rows), files.releases)

    assert files.train(max_steps=2, max_pieces=300, head_pieces=60) == 0

    [read] = [text for text in texts_seen if "we raised our forecast" in text]
    assert len(read) < len(deep) / 5


def test_predictions_read_the_same_excerpt_as_training(
    files: Files, tmp_path: Path, texts_seen: list[str]
) -> None:
    long = "\n".join([FILLER] * 60 + ["Outlook: we raised our forecast."] + [FILLER] * 60)
    files.rows[0]["text"] = long
    write_releases(pl.DataFrame(files.rows), files.releases)
    assert files.train(max_steps=2, max_pieces=300, head_pieces=60) == 0
    [trained_on] = [text for text in texts_seen if "we raised our forecast" in text]
    texts_seen.clear()

    assert files.predict(tmp_path / "ft-guidance-made-up.parquet") == 0

    assert trained_on in texts_seen


def test_the_two_kinds_of_model_are_not_mixed_up(
    files: Files, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert files.train(max_steps=2) == 0
    with pytest.raises(ValueError, match="guidance"):
        predict.load_predictor(files.out, "cpu")
    with pytest.raises(ValueError, match="guidance"):
        artifact.load(files.out)
    assert files.predict(tmp_path / "ft-guidance-made-up.parquet", long_docs="chunk") == 1
    assert "chunk" in capsys.readouterr().err


@pytest.mark.parametrize("task", ["events", "guidance"])
def test_probabilities_add_up_to_one_only_when_there_is_one_label(task: str) -> None:
    changes = {"labels": "x", "test_releases": "x"} if task == "guidance" else {}
    config = finetune.TrainConfig.model_validate(
        {"task": task, "base_model": str(TINY_MODEL), "corpus": "x", "out": "x", **changes}
    )
    torch.manual_seed(1)
    tokenizer, model, _ = finetune.load_encoder(config)
    rows = predict.encode(tokenizer, [CUES["raised"]], 64, 16)

    [found] = predict.probabilities(model, tokenizer, rows, torch.device("cpu"), 1)

    with torch.inference_mode():
        logits = model(input_ids=torch.tensor(rows)).logits[0].double().numpy()
    each = (
        np.exp(logits) / np.exp(logits).sum() if task == "guidance" else 1 / (1 + np.exp(-logits))
    )
    assert found == pytest.approx(each, abs=1e-5)


@pytest.mark.parametrize(
    "changes",
    [
        {"task": "events"},  # labels are given, but that task has them in its corpus
        {"labels": None},
        {"max_pieces": 100, "head_pieces": 200},
    ],
)
def test_refuses_a_config_that_does_not_fit_the_task(files: Files, changes: Any) -> None:
    assert files.train(**changes) == 2


def test_the_committed_config_is_valid() -> None:
    config = finetune.load_config(ROOT / "configs" / "train-guidance.yaml")
    assert config.task == "guidance"
    assert config.test_releases is not None and (ROOT / config.test_releases) == REAL_LIST
    assert config.max_tokens > config.max_pieces

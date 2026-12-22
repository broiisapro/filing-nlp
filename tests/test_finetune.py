"""Training on the tiny encoder. Nothing here downloads anything or runs more than 20 steps."""

import argparse
import json
import math
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import torch
from safetensors import safe_open

from filing_nlp import schemas
from filing_nlp.models import artifact, finetune, predict, validate_model_folder

ROOT = Path(__file__).parents[1]
TINY_MODEL = ROOT / "tests" / "fixtures" / "tiny_model"

TrainTiny = Callable[..., tuple[Path, dict[str, Any]]]


@pytest.fixture
def train_tiny(corpus_df: pl.DataFrame, tmp_path: Path) -> TrainTiny:
    def run(
        name: str = "model", corpus: pl.DataFrame = corpus_df, **changes: Any
    ) -> tuple[Path, dict[str, Any]]:
        out = tmp_path / name
        values = {
            "base_model": str(TINY_MODEL),
            "corpus": "unused",
            "out": str(out),
            "device": "cpu",
            "batch_size": 8,
            "learning_rate": 5e-3,
            "epochs": 5,
            "patience": 100,
            "max_steps": 20,
        }
        config = finetune.TrainConfig.model_validate({**values, **changes})
        return out, finetune.train(config, corpus, "0" * 64, out)

    return run


def test_twenty_steps_lower_the_loss(train_tiny: TrainTiny) -> None:
    out, training = train_tiny()

    losses = training["losses"]
    assert len(losses) == training["steps"] == 20
    assert sum(losses[-4:]) < 0.6 * sum(losses[:4])
    assert not artifact.working_folder(out).exists()


def test_folder_says_how_the_model_was_made(train_tiny: TrainTiny) -> None:
    out, _ = train_tiny(max_steps=2, seed=7)

    validate_model_folder(out)
    training = json.loads((out / "training.json").read_text())
    assert training["base_model"] == str(TINY_MODEL)
    assert training["base_revision"] == "local"
    assert training["seed"] == 7
    assert training["corpus_hash"] == "0" * 64
    assert training["device"] == "cpu"
    assert training["peak_memory_bytes"] is None
    assert training["config"]["learning_rate"] == 5e-3
    # The folder may be shared, so it does not say where things were on this machine.
    assert not {"corpus", "out"} & set(training["config"])
    assert not list(out.glob("*.bin"))


def test_same_seed_gives_the_same_weights(train_tiny: TrainTiny) -> None:
    first, _ = train_tiny("first", max_steps=6)
    second, _ = train_tiny("second", max_steps=6)
    other, _ = train_tiny("other", max_steps=6, seed=14)

    def weights(folder: Path) -> bytes:
        return (folder / "model.safetensors").read_bytes()

    assert weights(first) == weights(second)
    assert weights(first) != weights(other)


def test_test_filings_change_nothing(train_tiny: TrainTiny, corpus_df: pl.DataFrame) -> None:
    is_test = pl.col("split") == "test"
    changed = corpus_df.with_columns(
        pl.when(is_test).then(pl.lit("Something else.")).otherwise(pl.col("text")).alias("text"),
        pl.when(is_test).then(pl.lit(["other"])).otherwise(pl.col("labels")).alias("labels"),
    )

    first, _ = train_tiny("first", max_steps=4)
    second, _ = train_tiny("second", corpus=changed, max_steps=4)

    for name in ("model.safetensors", "thresholds.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_keeps_the_best_weights_and_stops_when_validation_stops_improving(
    train_tiny: TrainTiny, monkeypatch: pytest.MonkeyPatch, corpus_df: pl.DataFrame
) -> None:
    scores = iter([0.2, 0.5, 0.4, 0.3, 0.9])
    seen = []

    def score(probs: Any, targets: Any) -> tuple[dict[str, float], float]:
        value = next(scores)
        seen.append(probs)
        return dict.fromkeys(schemas.label_keys(), value), value

    monkeypatch.setattr(finetune, "score_validation", score)
    out, training = train_tiny(batch_size=13, evaluations_per_epoch=2, patience=2)

    assert [entry["validation_macro_f1"] for entry in training["history"]] == [0.2, 0.5, 0.4, 0.3]
    assert training["best_step"] == 2
    assert training["steps"] == 4
    predictor = predict.load_predictor(out, "cpu")
    assert predictor.thresholds["other"] == 0.5
    validation = corpus_df.filter(pl.col("split") == "validation")
    saved = predictor.predict(validation["text"].to_list())
    assert list(saved[0].values()) == pytest.approx(seen[1][0].tolist(), abs=1e-5)


def test_mixed_precision_trains_and_saves_full_precision(train_tiny: TrainTiny) -> None:
    out, mixed = train_tiny("mixed", precision="bfloat16")
    _, full = train_tiny("full", precision="float32")

    assert mixed["losses"] != full["losses"]
    assert sum(mixed["losses"][-4:]) < 0.6 * sum(mixed["losses"][:4])
    with safe_open(out / "model.safetensors", "pt") as weights:
        assert {weights.get_tensor(name).dtype for name in weights.keys()} == {torch.float32}  # noqa: SIM118


def test_accumulated_batches_match_one_big_batch(train_tiny: TrainTiny) -> None:
    _, big = train_tiny("big", batch_size=26, max_steps=1)
    _, small = train_tiny("small", batch_size=7, accumulation_steps=4, max_steps=1)

    assert small["losses"] == pytest.approx(big["losses"], rel=1e-4)


def test_stops_when_the_loss_is_not_a_number(train_tiny: TrainTiny, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="the loss is"):
        train_tiny(learning_rate=1e30, max_grad_norm=1e30, warmup_fraction=0)
    assert not (tmp_path / "model").exists()


def test_never_replaces_a_finished_model(train_tiny: TrainTiny) -> None:
    out, _ = train_tiny(max_steps=1)
    before = (out / "model.safetensors").read_bytes()

    with pytest.raises(FileExistsError):
        train_tiny(max_steps=1, seed=2)
    assert (out / "model.safetensors").read_bytes() == before


def test_stops_if_the_work_is_not_on_the_device_asked_for() -> None:
    model = torch.nn.Linear(2, 2)
    with pytest.raises(RuntimeError, match="asked for mps"):
        finetune._check_devices(model, {"x": torch.zeros(1, 2)}, torch.device("mps"))


def test_hub_model_needs_a_full_commit() -> None:
    config = finetune.TrainConfig(
        base_model="some/encoder", base_revision="main", corpus="x", out="y"
    )
    with pytest.raises(ValueError, match="full commit"):
        finetune.load_encoder(config)


def test_batches_use_every_row_once_with_similar_lengths_together() -> None:
    rng = random.Random(0)
    lengths = [rng.randrange(10, 512) for _ in range(500)]

    first = finetune.batches(lengths, 8, random.Random(1))
    second = finetune.batches(lengths, 8, random.Random(2))

    assert sorted(i for batch in first for i in batch) == list(range(500))
    assert first != second
    spread = [max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in first]
    assert sum(spread) / len(spread) < 50


def test_learning_rate_rises_then_falls() -> None:
    factors = [finetune.learning_rate_factor(step, total=100, warmup=10) for step in range(100)]

    assert factors[0] == pytest.approx(0.1)
    assert max(factors) == 1.0
    assert factors.index(1.0) == 9
    assert 0 < factors[-1] < 0.02


def test_validation_checks_are_evenly_spaced_and_end_on_the_last_step() -> None:
    assert finetune.evaluation_steps(steps_per_epoch=125, per_epoch=2, total=250) == [
        63,
        125,
        188,
        250,
    ]
    assert finetune.evaluation_steps(steps_per_epoch=100, per_epoch=2, total=200) == [
        50,
        100,
        150,
        200,
    ]
    # Cut short, and more checks asked for than there are steps.
    assert finetune.evaluation_steps(steps_per_epoch=100, per_epoch=2, total=70) == [50, 70]
    assert finetune.evaluation_steps(steps_per_epoch=1, per_epoch=4, total=2) == [1, 2]


def test_odd_number_of_steps_is_not_checked_twice_at_the_end(train_tiny: TrainTiny) -> None:
    _, training = train_tiny(batch_size=9, epochs=2, max_steps=None)

    assert training["steps"] == 6
    assert [entry["step"] for entry in training["history"]] == [2, 3, 5, 6]


def test_committed_config_is_complete_and_pinned() -> None:
    config = finetune.load_config(ROOT / "configs" / "train.yaml")

    assert config.max_tokens == 512
    assert config.tail_tokens == 128
    assert len(config.base_revision or "") == 40


def test_command_options_replace_config_values(corpus_path: Path, tmp_path: Path) -> None:
    config = tmp_path / "train.yaml"
    config.write_text(
        f"base_model: {TINY_MODEL}\ncorpus: nowhere.parquet\nout: nowhere\nmax_steps: 1\n"
    )
    out = tmp_path / "model"
    args = argparse.Namespace(
        config=str(config), corpus=str(corpus_path), out=str(out), device="cpu", seed=3, limit=10
    )

    assert finetune.run(args) == 0

    training = json.loads((out / "training.json").read_text())
    assert training["seed"] == 3
    assert training["training_filings"] == 10
    assert training["corpus_hash"] == schemas.file_sha256(corpus_path)
    assert math.isfinite(training["losses"][0])


def test_command_refuses_a_misspelt_setting(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "train.yaml"
    config.write_text("base_model: x\ncorpus: x\nout: x\nlerning_rate: 1\n")

    assert finetune.run(argparse.Namespace(config=str(config))) == 2
    assert "lerning_rate" in capsys.readouterr().err

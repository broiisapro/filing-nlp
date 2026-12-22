"""Opening a saved model and writing predictions with it, on the tiny encoder."""

import argparse
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import torch
from transformers import AutoTokenizer

from filing_nlp import schemas
from filing_nlp.interfaces import Predictor
from filing_nlp.models import finetune, model_version, predict

TINY_MODEL = Path(__file__).parent / "fixtures" / "tiny_model"


@pytest.fixture
def model_folder(corpus_path: Path, tmp_path: Path) -> Path:
    out = tmp_path / "model"
    config = finetune.TrainConfig(
        base_model=str(TINY_MODEL), corpus=str(corpus_path), out=str(out), device="cpu", max_steps=2
    )
    finetune.train(config, schemas.read_corpus(corpus_path), "0" * 64, out)
    return out


@pytest.fixture
def predict_args(model_folder: Path, corpus_path: Path, tmp_path: Path) -> Callable[..., Any]:
    def make(**changes: Any) -> argparse.Namespace:
        values = {
            "model": str(model_folder),
            "corpus": str(corpus_path),
            "split": "test",
            "out": str(tmp_path / "preds" / "ft.parquet"),
            "device": "cpu",
            "limit": None,
            "long_docs": "head-tail",
        }
        return argparse.Namespace(**{**values, **changes})

    return make


@pytest.mark.parametrize("total", [511, 512, 513, 2000])
def test_long_text_keeps_its_head_and_tail(total: int) -> None:
    tokenizer = AutoTokenizer.from_pretrained(TINY_MODEL)
    # Symbols the tokenizer never joins, so one character is one token.
    text = "".join(random.Random(total).choices("~^|#@{}", k=total - 2))
    body = tokenizer(text, add_special_tokens=False)["input_ids"]
    assert len(body) == total - 2

    [ids] = predict.encode(tokenizer, [text], max_tokens=512, tail_tokens=128)

    assert ids[0] == tokenizer.cls_token_id
    assert ids[-1] == tokenizer.sep_token_id
    if total <= 512:
        assert ids[1:-1] == body
        assert ids == tokenizer(text)["input_ids"]
    else:
        assert len(ids) == 512
        assert ids[1:383] == body[:382]
        assert ids[383:511] == body[-128:]


def test_tail_must_leave_room_for_a_head() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TINY_MODEL)
    for tail in (0, 510):
        with pytest.raises(ValueError, match="tail_tokens"):
            predict.encode(tokenizer, ["text"], max_tokens=512, tail_tokens=tail)


def test_predictor_answers_in_order_whatever_the_lengths(model_folder: Path) -> None:
    predictor = predict.load_predictor(model_folder, "cpu")
    texts = ["Short.", "The company borrowed money. " * 300, "A director resigned today."] * 15

    together = predictor.predict(texts)
    alone = [predictor.predict([text])[0] for text in texts[:3]]

    assert isinstance(predictor, Predictor)
    assert predictor.version == model_version(model_folder)
    assert predictor.predict([]) == []
    assert len(together) == len(texts)
    for i, row in enumerate(together):
        assert list(row) == schemas.label_keys()
        assert row == pytest.approx(alone[i % 3], abs=1e-5)
    assert together[0] != pytest.approx(together[1], abs=1e-5)


def test_command_writes_a_valid_predictions_file(
    predict_args: Callable[..., Any], corpus_df: pl.DataFrame, model_folder: Path
) -> None:
    args = predict_args()

    assert predict.run(args) == 0

    written = schemas.read_predictions(args.out)
    wanted = corpus_df.filter(pl.col("split") == "test")["accession"]
    assert written["accession"].to_list() == wanted.to_list()
    assert set(written["split"]) == {"test"}
    assert set(written["model"]) == {"ft"}
    assert set(written["model_version"]) == {model_version(model_folder)}
    assert not written["abstained"].any()
    assert schemas.read_thresholds(schemas.thresholds_path(args.out)) == schemas.read_thresholds(
        model_folder / "thresholds.json"
    )


def test_command_can_write_every_split_or_a_few_rows(
    predict_args: Callable[..., Any], corpus_df: pl.DataFrame
) -> None:
    args = predict_args(split="all")
    assert predict.run(args) == 0
    assert schemas.read_predictions(args.out).height == corpus_df.height

    args = predict_args(limit=3)
    assert predict.run(args) == 0
    assert schemas.read_predictions(args.out).height == 3


def test_command_fails_plainly_without_a_model(
    predict_args: Callable[..., Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = predict_args(model=str(tmp_path / "missing"))

    assert predict.run(args) == 1
    assert "no model folder" in capsys.readouterr().err
    assert not Path(args.out).exists()


def test_mps_is_never_quietly_replaced_by_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    assert predict.resolve_device(None).type == "cpu"
    with pytest.raises(RuntimeError, match="mps was asked for"):
        predict.resolve_device("mps")
    with pytest.raises(ValueError, match="mps or cpu"):
        predict.resolve_device("cuda")


def test_command_refuses_a_way_of_reading_long_filings_it_lacks(
    predict_args: Callable[..., Any],
) -> None:
    args = predict_args(long_docs="chunk")

    assert predict.run(args) == 2
    assert not Path(args.out).exists()

"""Long filings read in overlapping windows, on the tiny encoder and on a model that finds one word."""

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from transformers import AutoTokenizer

from filing_nlp import schemas
from filing_nlp.eval.thresholds import tune_from_corpus
from filing_nlp.models import chunking, finetune, predict

TINY_MODEL = Path(__file__).parent / "fixtures" / "tiny_model"
CUE = "~^~^~"


@pytest.fixture(scope="module")
def tokenizer() -> Any:
    return AutoTokenizer.from_pretrained(TINY_MODEL)


@pytest.fixture
def model_folder(corpus_path: Path, tmp_path: Path) -> Path:
    out = tmp_path / "model"
    config = finetune.TrainConfig(
        base_model=str(TINY_MODEL), corpus=str(corpus_path), out=str(out), device="cpu", max_steps=2
    )
    finetune.train(config, schemas.read_corpus(corpus_path), "0" * 64, out)
    return out


class CueModel:
    """Says yes to the first label when it is shown the cue, and maybe to everything else."""

    name = "ft"
    version = "ft-cue"
    max_tokens = 512
    tail_tokens = 128

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.labels = schemas.label_keys()
        self.thresholds = dict.fromkeys(self.labels, 0.5)

    def probabilities(self, rows: list[list[int]]) -> np.ndarray:
        result = np.full((len(rows), len(self.labels)), 0.3)
        for i, row in enumerate(rows):
            assert len(row) <= self.max_tokens
            result[i, 0] = 0.9 if CUE in self.tokenizer.decode(row) else 0.1
        return result


def test_windows_cover_every_token_and_overlap(tokenizer: Any) -> None:
    text = "".join(random.Random(0).choices("~^|#@{}", k=1300))
    body = tokenizer(text, add_special_tokens=False)["input_ids"]
    assert len(body) == 1300

    rows = chunking.windows(tokenizer, text, max_tokens=512, overlap=128)

    # Windows start 382 tokens apart; the last one ends with the text.
    starts = [0, 382, 764, 790]
    assert [row[1:-1] for row in rows] == [body[start : start + 510] for start in starts]
    assert all(row[0] == tokenizer.cls_token_id for row in rows)
    assert all(row[-1] == tokenizer.sep_token_id for row in rows)


@pytest.mark.parametrize(
    ("total", "count"), [(3, 1), (511, 1), (512, 1), (513, 2), (894, 2), (895, 3)]
)
def test_a_text_that_fits_is_one_window(tokenizer: Any, total: int, count: int) -> None:
    text = "".join(random.Random(total).choices("~^|#@{}", k=total - 2))

    rows = chunking.windows(tokenizer, text, max_tokens=512, overlap=128)

    assert len(rows) == count
    if count == 1:
        assert rows == predict.encode(tokenizer, [text], 512, 128)


def test_overlap_must_leave_room_to_move_on(tokenizer: Any) -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunking.windows(tokenizer, "text", max_tokens=512, overlap=510)


def test_short_filing_gets_the_same_answer_both_ways(model_folder: Path) -> None:
    whole = predict.load_predictor(model_folder, "cpu")
    chunked = predict.load_predictor(model_folder, "cpu", long_docs="chunk")
    texts = ["A director resigned today.", "Net revenue rose 5%."]

    for a, b in zip(whole.predict(texts), chunked.predict(texts), strict=True):
        assert a == pytest.approx(b, abs=1e-6)


def test_cue_in_the_middle_is_found_only_by_chunking(tokenizer: Any) -> None:
    filler = "The company said its results were in line with expectations. " * 60
    long_text = filler + CUE + " " + filler
    model = CueModel(tokenizer)

    [head_tail] = model.probabilities(predict.encode(tokenizer, [long_text], 512, 128))
    chunked = chunking.ChunkedPredictor(model)
    without, with_cue, short = chunked.predict([filler, long_text, "Nothing here."])

    first = schemas.label_keys()[0]
    assert head_tail[0] == 0.1
    assert with_cue[first] == 0.9
    assert without[first] == short[first] == 0.1
    assert with_cue["other"] == 0.3
    assert chunked.predict([]) == []


def test_chunked_predictions_have_their_own_name_version_and_thresholds(
    model_folder: Path, corpus_path: Path, corpus_df: pl.DataFrame, tmp_path: Path
) -> None:
    def run(name: str, split: str) -> tuple[pl.DataFrame, dict[str, float]]:
        out = tmp_path / split / f"{name}.parquet"
        args = argparse.Namespace(
            model=str(model_folder),
            corpus=str(corpus_path),
            split=split,
            out=str(out),
            device="cpu",
            limit=None,
            long_docs="chunk",
        )
        assert predict.run(args) == 0
        return schemas.read_predictions(out), schemas.read_thresholds(schemas.thresholds_path(out))

    everything, thresholds = run("ft-chunk", "all")
    test_only, same_thresholds = run("ft-chunk", "test")

    plain = predict.load_predictor(model_folder, "cpu").version
    assert set(everything["model"]) == {"ft-chunk"}
    assert set(everything["model_version"]) == {f"{plain}-chunk"}
    # Tuned on validation again, also when only test filings are written.
    assert thresholds == tune_from_corpus(corpus_df, everything)
    assert same_thresholds == pytest.approx(thresholds, abs=1e-6)
    assert set(test_only["split"]) == {"test"}

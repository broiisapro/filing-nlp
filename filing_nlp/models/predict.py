"""Classify filings with a saved model, and write the shared predictions file."""

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from filing_nlp import schemas
from filing_nlp.interfaces import Predictor
from filing_nlp.models import artifact

MODEL_NAME = "ft"
BATCH_SIZE = 32
# Batches are padded to a multiple of this, so the GPU sees few different shapes.
PAD_MULTIPLE = 64


def resolve_device(name: str | None) -> torch.device:
    """The device asked for, or MPS where there is one. Never quietly a slower one."""
    if name is None:
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    if name not in ("mps", "cpu"):
        raise ValueError(f"device must be mps or cpu, got {name!r}")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("mps was asked for, but this machine or torch build does not have it")
    return torch.device(name)


def encode(tokenizer: Any, texts: list[str], max_tokens: int, tail_tokens: int) -> list[list[int]]:
    """Token ids with special tokens. A long text keeps its start and its last `tail_tokens`."""
    room = max_tokens - tokenizer.num_special_tokens_to_add()
    if not 0 < tail_tokens < room:
        raise ValueError(f"tail_tokens must be between 1 and {room - 1}, got {tail_tokens}")
    # verbose=False: the warning about long texts does not apply, they are cut just below.
    encoded = tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]
    rows = []
    for ids in encoded:
        if len(ids) > room:
            ids = ids[: room - tail_tokens] + ids[-tail_tokens:]
        rows.append([tokenizer.cls_token_id, *ids, tokenizer.sep_token_id])
    return rows


def collate(tokenizer: Any, rows: list[list[int]], device: torch.device) -> dict[str, torch.Tensor]:
    width = max(len(row) for row in rows)
    width = -(-width // PAD_MULTIPLE) * PAD_MULTIPLE
    ids = torch.full((len(rows), width), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = torch.tensor(row)
        mask[i, : len(row)] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}


@torch.inference_mode()
def probabilities(
    model: Any, tokenizer: Any, rows: list[list[int]], device: torch.device, batch_size: int
) -> np.ndarray:
    """One row of label probabilities per filing, in the order given."""
    was_training = model.training
    model.eval()
    # Similar lengths together, so little is spent on padding.
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    result = np.zeros((len(rows), model.config.num_labels), dtype=np.float64)
    for start in range(0, len(order), batch_size):
        chosen = order[start : start + batch_size]
        batch = collate(tokenizer, [rows[i] for i in chosen], device)
        result[chosen] = torch.sigmoid(model(**batch).logits.float()).cpu().numpy()
    model.train(was_training)
    if not np.isfinite(result).all():
        raise RuntimeError("the model returned probabilities that are not numbers")
    return result


class FineTunedPredictor:
    """A model folder opened for use."""

    def __init__(self, folder: Path | str, device: str | None = None) -> None:
        self.device = resolve_device(device)
        saved = artifact.load(folder)
        self.version = saved.version
        self.labels = saved.labels
        self.thresholds = saved.thresholds
        self._max_tokens = saved.max_tokens
        self._tail_tokens = saved.tail_tokens
        self._tokenizer = saved.tokenizer
        self._model = saved.model.to(self.device).eval()

    def predict(self, texts: list[str]) -> list[dict[str, float]]:
        if not texts:
            return []
        rows = encode(self._tokenizer, texts, self._max_tokens, self._tail_tokens)
        probs = probabilities(self._model, self._tokenizer, rows, self.device, BATCH_SIZE)
        return [dict(zip(self.labels, row, strict=True)) for row in probs.tolist()]


def load_predictor(path: Path | str, device: str | None = None) -> Predictor:
    return FineTunedPredictor(path, device)


def predict_corpus(predictor: Predictor, corpus: pl.DataFrame, model: str) -> pl.DataFrame:
    """The shared predictions table for these filings."""
    probs = predictor.predict(corpus["text"].to_list())
    return corpus.select("accession", "split").select(
        pl.col("accession"),
        pl.lit(model).alias("model"),
        pl.lit(predictor.version).alias("model_version"),
        pl.col("split"),
        pl.lit(False).alias("abstained"),
        *(
            pl.Series(f"prob_{key}", [row[key] for row in probs], dtype=pl.Float64)
            for key in schemas.label_keys()
        ),
    )


def run(args: argparse.Namespace) -> int:
    if args.long_docs != "head-tail":
        print(f"--long-docs {args.long_docs} is not available yet", file=sys.stderr)
        return 2
    try:
        corpus = schemas.read_corpus(args.corpus)
        if args.split != "all":
            corpus = corpus.filter(pl.col("split") == args.split)
        if args.limit is not None:
            corpus = corpus.head(args.limit)
        if corpus.is_empty():
            print(f"no filings in split {args.split!r} of {args.corpus}", file=sys.stderr)
            return 1
        predictor = load_predictor(args.model, args.device)
        predictions = predict_corpus(predictor, corpus, MODEL_NAME)
        schemas.write_predictions(predictions, args.out)
        schemas.write_thresholds(predictor.thresholds, schemas.thresholds_path(args.out))
    except (OSError, RuntimeError, ValueError) as error:
        print(f"predict failed: {error}", file=sys.stderr)
        return 1
    print(f"{predictor.version}: {predictions.height} filings written to {args.out}")
    return 0

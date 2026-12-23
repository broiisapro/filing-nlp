"""Classify filings with a saved model, and write the shared predictions file.

The folder says which task its model is for. A guidance model reads press releases, given as
`--corpus`, and writes the one label it finds most likely for each.
"""

import argparse
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import polars as pl
import torch

from filing_nlp import schemas
from filing_nlp.corpus.guidance import read_releases
from filing_nlp.eval.thresholds import tune_from_corpus
from filing_nlp.interfaces import Predictor
from filing_nlp.llm.silver import Prompt
from filing_nlp.models import artifact
from filing_nlp.models.chunking import ChunkedPredictor, TokenModel

BATCH_SIZE = 32
# On the GPU, batches are padded to a multiple of this, so that it sees few different shapes.
PAD_MULTIPLE = 64
# In the names of everything that comes from labels nobody really gave.
MADE_UP = "made-up"


class NamedPredictor(Predictor, Protocol):
    name: str  # what the predictions file calls it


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
    if device.type == "mps":
        width = -(-width // PAD_MULTIPLE) * PAD_MULTIPLE
    ids = torch.full((len(rows), width), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = torch.tensor(row)
        mask[i, : len(row)] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}


def in_batches(
    rows: list[list[int]],
    batch_size: int,
    classify: Callable[[list[list[int]]], np.ndarray],
) -> np.ndarray:
    """One row of label probabilities per filing, in the order given."""
    # Similar lengths together, so little is spent on padding.
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    found = [
        classify([rows[i] for i in order[start : start + batch_size]])
        for start in range(0, len(order), batch_size)
    ]
    result = np.zeros((len(rows), found[0].shape[1]), dtype=np.float64)
    result[order] = np.concatenate(found)
    if not np.isfinite(result).all():
        raise RuntimeError("the model returned probabilities that are not numbers")
    return result


@torch.inference_mode()
def probabilities(
    model: Any, tokenizer: Any, rows: list[list[int]], device: torch.device, batch_size: int
) -> np.ndarray:
    was_training = model.training
    model.eval()
    one_label = model.config.problem_type == "single_label_classification"

    def classify(batch: list[list[int]]) -> np.ndarray:
        logits = model(**collate(tokenizer, batch, device)).logits.float()
        probs = torch.softmax(logits, dim=1) if one_label else torch.sigmoid(logits)
        found: np.ndarray = probs.cpu().numpy()
        return found

    result = in_batches(rows, batch_size, classify)
    model.train(was_training)
    return result


class _FolderPredictor:
    """What the two kinds of model folder share. A long text keeps its head and tail."""

    name: str

    def __init__(self, saved: artifact.SavedModel) -> None:
        self.version = saved.version
        self.labels = saved.labels
        self.thresholds = saved.thresholds
        self.tokenizer = saved.tokenizer
        self.max_tokens = saved.max_tokens
        self._tail_tokens = saved.tail_tokens
        self._model = saved.model

    def probabilities(self, rows: list[list[int]]) -> np.ndarray:
        raise NotImplementedError

    def predict(self, texts: list[str]) -> list[dict[str, float]]:
        if not texts:
            return []
        rows = encode(self.tokenizer, texts, self.max_tokens, self._tail_tokens)
        probs = self.probabilities(rows)
        return [dict(zip(self.labels, row, strict=True)) for row in probs.tolist()]


class FineTunedPredictor(_FolderPredictor):
    """A model folder, run by PyTorch."""

    name = "ft"

    def __init__(self, folder: Path | str, device: str | None = None) -> None:
        self.device = resolve_device(device)
        super().__init__(artifact.load(folder))
        self._model.to(self.device).eval()

    def probabilities(self, rows: list[list[int]]) -> np.ndarray:
        return probabilities(self._model, self.tokenizer, rows, self.device, BATCH_SIZE)


class OnnxPredictor(_FolderPredictor):
    """A model folder exported to ONNX, run by ONNX Runtime on the CPU."""

    name = "ft-onnx"

    def __init__(self, folder: Path | str, device: str | None = None) -> None:
        if device not in (None, "cpu"):
            raise ValueError(f"an ONNX model runs on the CPU here, not on {device}")
        self.device = torch.device("cpu")
        super().__init__(artifact.load_onnx(folder))

    def probabilities(self, rows: list[list[int]]) -> np.ndarray:
        def classify(batch: list[list[int]]) -> np.ndarray:
            inputs = collate(self.tokenizer, batch, self.device)
            arrays = {name: tensor.numpy() for name, tensor in inputs.items()}
            logits: np.ndarray = self._model.run(["logits"], arrays)[0]
            return 1 / (1 + np.exp(-logits.astype(np.float64)))

        return in_batches(rows, BATCH_SIZE, classify)


def excerpts(texts: list[str], settings: Mapping[str, Any]) -> list[str]:
    """The start of each long release and its passages about the outlook.

    Most releases are many times longer than the model can read, and the outlook can be
    anywhere. Silver labels come from an excerpt made in the same way.
    """
    cutter = Prompt(system="", user="", request={}, **settings)
    return [cutter.excerpt(text)[0] for text in texts]


class GuidancePredictor:
    """A guidance model folder, run by PyTorch: one label for each press release."""

    def __init__(self, folder: Path | str, device: str | None = None) -> None:
        self.device = resolve_device(device)
        self._saved = artifact.load_guidance(folder)
        self._saved.model.to(self.device).eval()
        self.version = self._saved.version
        self.made_up = self._saved.made_up_labels
        self.name = f"ft-guidance-{MADE_UP}" if self.made_up else "ft-guidance"

    def predict(self, texts: list[str]) -> list[str]:
        if not texts:
            return []
        saved = self._saved
        read = excerpts(texts, saved.excerpt)
        rows = encode(saved.tokenizer, read, saved.max_tokens, saved.tail_tokens)
        probs = probabilities(saved.model, saved.tokenizer, rows, self.device, BATCH_SIZE)
        return [saved.labels[best] for best in probs.argmax(axis=1)]


def load_predictor(
    path: Path | str, device: str | None = None, long_docs: str = "head-tail"
) -> NamedPredictor:
    """Open either kind of model folder.

    With `long_docs="chunk"` the thresholds are still those for head and tail; `predict`
    tunes new ones.
    """
    predictor: FineTunedPredictor | OnnxPredictor
    if artifact.is_onnx(path):
        predictor = OnnxPredictor(path, device)
    else:
        predictor = FineTunedPredictor(path, device)
    if long_docs == "chunk":
        model: TokenModel = predictor
        return ChunkedPredictor(model)
    return predictor


def predict_corpus(predictor: NamedPredictor, corpus: pl.DataFrame) -> pl.DataFrame:
    """The shared predictions table for these filings."""
    probs = predictor.predict(corpus["text"].to_list())
    return corpus.select("accession", "split").select(
        pl.col("accession"),
        pl.lit(predictor.name).alias("model"),
        pl.lit(predictor.version).alias("model_version"),
        pl.col("split"),
        pl.lit(False).alias("abstained"),
        *(
            pl.Series(f"prob_{key}", [row[key] for row in probs], dtype=pl.Float64)
            for key in schemas.label_keys()
        ),
    )


def _choose(corpus: pl.DataFrame, split: str, limit: int | None) -> pl.DataFrame:
    rows = corpus if split == "all" else corpus.filter(pl.col("split") == split)
    return rows if limit is None else rows.head(limit)


def _predict_guidance(args: argparse.Namespace) -> tuple[str, int]:
    """Label press releases. Returns the model's version and how many it labelled."""
    if args.long_docs == "chunk":
        raise ValueError("a guidance model reads excerpts: --long-docs chunk is not for it")
    predictor = GuidancePredictor(args.model, args.device)
    if predictor.made_up and Path(args.out).stem != predictor.name:
        raise ValueError(
            f"this model learned from made-up labels: --out has to be {predictor.name}.parquet"
        )
    releases = _choose(read_releases(args.corpus), args.split, args.limit)
    if releases.is_empty():
        raise ValueError(f"no press releases in split {args.split!r} of {args.corpus}")
    found = releases.select(
        "accession",
        pl.lit(predictor.name).alias("model"),
        pl.lit(predictor.version).alias("model_version"),
        "split",
        pl.Series("label", predictor.predict(releases["text"].to_list()), dtype=pl.String),
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    found.write_parquet(args.out)
    return predictor.version, found.height


def run(args: argparse.Namespace) -> int:
    try:
        if artifact.task_of(args.model) == "guidance":
            version, count = _predict_guidance(args)
            print(f"{version}: {count} press releases written to {args.out}")
            return 0
        corpus = schemas.read_corpus(args.corpus)
        wanted = _choose(corpus, args.split, args.limit)
        if wanted.is_empty():
            print(f"no filings in split {args.split!r} of {args.corpus}", file=sys.stderr)
            return 1
        predictor = load_predictor(args.model, args.device, args.long_docs)
        predictions = predict_corpus(predictor, wanted)
        thresholds = predictor.thresholds
        if args.long_docs == "chunk":
            thresholds = _tune_again(predictor, corpus, predictions, args.limit)
        schemas.write_predictions(predictions, args.out)
        schemas.write_thresholds(thresholds, schemas.thresholds_path(args.out))
    except (OSError, RuntimeError, ValueError) as error:
        print(f"predict failed: {error}", file=sys.stderr)
        return 1
    print(f"{predictor.version}: {predictions.height} filings written to {args.out}")
    return 0


def _tune_again(
    predictor: NamedPredictor, corpus: pl.DataFrame, done: pl.DataFrame, limit: int | None
) -> dict[str, float]:
    """Thresholds from the corpus's validation filings, reusing the predictions already made."""
    validation = _choose(corpus, "validation", limit)
    if validation.is_empty():
        raise ValueError("thresholds need validation filings, and the corpus has none")
    missing = validation.join(done, on="accession", how="anti")
    if not missing.is_empty():
        done = pl.concat([done, predict_corpus(predictor, missing)])
    return tune_from_corpus(validation, done.join(validation, on="accession", how="semi"))

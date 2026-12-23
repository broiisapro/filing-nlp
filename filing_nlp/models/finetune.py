"""Fine-tune the encoder on the corpus, from one config file.

Only train and validation rows are ever looked at: validation decides when to stop and
where each label's threshold is.

With `task: guidance` the corpus is the press releases, and their labels come from a file of
silver labels. No listed test release is ever trained on, whatever that file says.
"""

import argparse
import hashlib
import math
import random
import re
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import polars as pl
import torch
import transformers
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from filing_nlp import schemas
from filing_nlp.corpus.guidance import read_releases
from filing_nlp.eval import metrics
from filing_nlp.eval.rows import label_matrix
from filing_nlp.eval.thresholds import tune_thresholds
from filing_nlp.labeling import release_list
from filing_nlp.labeling.guidance import LABELS as GUIDANCE_LABELS
from filing_nlp.llm import silver
from filing_nlp.models import artifact, predict

# How the version of silver labels looks when a model gave all of them.
_GIVEN_BY_A_MODEL = re.compile(r"llm-[0-9a-f]{12}")


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task: Literal["events", "guidance"] = "events"
    base_model: str  # a name on the Hugging Face hub, or a local folder
    base_revision: str | None = None  # the full commit; required for a hub name
    corpus: str
    labels: str | None = None  # for guidance: the file with the labels to learn from
    test_releases: str | None = None  # for guidance: the list of releases to leave out
    out: str
    device: Literal["mps", "cpu"] | None = None  # None: MPS where there is one
    seed: int = 13
    limit: int | None = Field(default=None, ge=1)  # use only this many filings of each split

    max_tokens: int = Field(default=512, ge=8)
    tail_tokens: int = Field(default=128, ge=1)
    # For guidance: the length of the excerpt that is read, in words and punctuation marks,
    # and how much of it is the start of the release.
    max_pieces: int = Field(default=800, ge=1)
    head_pieces: int = Field(default=150, ge=1)
    # bfloat16 only speeds up the training passes: weights, validation and the saved model
    # are always float32. float16 is left out, because it needs loss scaling to be safe.
    precision: Literal["float32", "bfloat16"] = "float32"
    batch_size: int = Field(default=8, ge=1)
    accumulation_steps: int = Field(default=1, ge=1)
    epochs: int = Field(default=3, ge=1)
    max_steps: int | None = Field(default=None, ge=1)  # stop here even inside an epoch
    learning_rate: float = Field(default=5e-5, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    warmup_fraction: float = Field(default=0.1, ge=0, lt=1)
    max_grad_norm: float = Field(default=1.0, gt=0)
    evaluations_per_epoch: int = Field(default=2, ge=1)
    patience: int = Field(default=2, ge=1)  # evaluations without a better score before stopping

    @model_validator(mode="after")
    def _fits_the_task(self) -> Self:
        given = [name for name in ("labels", "test_releases") if getattr(self, name) is not None]
        if self.task == "events" and given:
            raise ValueError(f"{' and '.join(given)}: only for the guidance task")
        if self.task == "guidance" and len(given) < 2:
            raise ValueError("the guidance task needs labels and test_releases")
        if self.head_pieces >= self.max_pieces:
            raise ValueError("head_pieces must be below max_pieces")
        return self


@dataclass(frozen=True)
class Examples:
    """What a run learns from and is checked on: rows with `text`, `split` and the truth."""

    rows: pl.DataFrame
    keys: list[str]
    truth: np.ndarray  # one row per text, one column per key
    left_out: dict[str, int]
    made_up: bool = False
    labels_version: str | None = None


def load_config(path: Path | str) -> TrainConfig:
    content = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return TrainConfig.model_validate(content)


def load_encoder(config: TrainConfig) -> tuple[Any, Any, str]:
    """Tokenizer, model with a new classification head, and the revision actually used."""
    if Path(config.base_model).is_dir():
        revision = "local"
        where: dict[str, Any] = {"local_files_only": True}
    else:
        # A branch name could move, and the same config would then train something else.
        if not re.fullmatch(r"[0-9a-f]{40}", config.base_revision or ""):
            raise ValueError("base_revision must be the full commit of the base model")
        revision = str(config.base_revision)
        where = {"revision": revision}
    guidance = config.task == "guidance"
    keys = list(GUIDANCE_LABELS) if guidance else schemas.label_keys()
    tokenizer = AutoTokenizer.from_pretrained(config.base_model, **where)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.base_model,
        num_labels=len(keys),
        id2label=dict(enumerate(keys)),
        label2id={key: i for i, key in enumerate(keys)},
        problem_type=f"{'single' if guidance else 'multi'}_label_classification",
        attn_implementation="sdpa",
        # Said outright: otherwise the checkpoint's own type is used, whatever it is.
        dtype=torch.float32,
        **where,
    )
    return tokenizer, model, revision


def batches(lengths: list[int], batch_size: int, rng: random.Random) -> list[list[int]]:
    """Every row once, in random order, with similar lengths kept together."""
    order = list(range(len(lengths)))
    rng.shuffle(order)
    # Sort by length only inside large random groups, so batches differ between epochs.
    group = 32 * batch_size
    result = []
    for start in range(0, len(order), group):
        rows = sorted(order[start : start + group], key=lambda i: lengths[i])
        result += [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]
    rng.shuffle(result)
    return result


def learning_rate_factor(step: int, total: int, warmup: int) -> float:
    """Up in a straight line for `warmup` steps, then down to almost zero at the end."""
    if step < warmup:
        return (step + 1) / warmup
    return (total - step) / max(1, total - warmup)


def evaluation_steps(steps_per_epoch: int, per_epoch: int, total: int) -> list[int]:
    """The steps after which validation is checked: evenly spaced, and always the last one."""
    checks = math.ceil(total / steps_per_epoch) * per_epoch
    planned = {math.ceil(k * steps_per_epoch / per_epoch) for k in range(1, checks + 1)}
    return sorted({step for step in planned if step < total} | {total})


def make_optimizer(model: Any, config: TrainConfig) -> torch.optim.Optimizer:
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.learning_rate)


def _split(data: Examples, split: str, limit: int | None) -> tuple[list[str], np.ndarray]:
    """The texts of a split, and the truth about them."""
    chosen = np.flatnonzero((data.rows["split"] == split).to_numpy())[:limit]
    if not len(chosen):
        raise ValueError(f"the corpus has no {split} filings")
    return data.rows["text"].gather(chosen).to_list(), data.truth[chosen]


def event_examples(corpus: pl.DataFrame) -> Examples:
    rows = corpus.filter(pl.col("split") != "test")
    return Examples(
        rows=rows,
        keys=schemas.label_keys(),
        truth=label_matrix(rows["labels"].to_list()),
        left_out={},
    )


def guidance_examples(
    releases: pl.DataFrame, labels: pl.DataFrame, test_releases: Path | str
) -> Examples:
    """Press releases joined with their silver labels, without the listed test releases.

    Those are found by accession number, and by text in case one was filed twice.
    """
    listed = release_list.read_sample(Path(test_releases))
    wanted = {"accession", "model", "model_version", "split", "label"}
    if set(labels.columns) != wanted:
        raise ValueError(f"labels: expected the columns {', '.join(sorted(wanted))}")
    if labels["accession"].is_duplicated().any():
        raise ValueError("labels: a release is listed more than once")
    if unknown := set(labels["label"].drop_nulls()) - set(GUIDANCE_LABELS):
        raise ValueError(f"labels: unknown labels {sorted(map(str, unknown))}")
    sources = labels.select("model", "model_version").unique().rows()
    if len(sources) != 1:
        raise ValueError(f"labels: expected one model and version, found {len(sources)}")
    model, version = sources[0]

    rows = releases.join(
        labels.select("accession", "label", labelled_as="split"),
        on="accession",
        maintain_order="left",
    )
    if missing := labels.height - rows.height:
        raise ValueError(f"labels: {missing} releases have no text in the corpus")
    if not rows["split"].is_in(["train", "validation"]).all() or not (
        rows["split"].equals(rows["labelled_as"])
    ):
        raise ValueError("labels: the split must be train or validation, as in the corpus")

    texts = {release.text_sha256 for release in listed.releases}
    hashes = [hashlib.sha256(text.encode()).hexdigest() for text in rows["text"]]
    held_back = pl.col("accession").is_in(listed.accessions) | pl.Series(
        [found in texts for found in hashes], dtype=pl.Boolean
    )
    usable = rows.filter(~held_back)
    readable = usable.filter(pl.col("label").is_not_null()).drop("labelled_as")
    chosen = readable["label"].to_list()
    return Examples(
        rows=readable,
        keys=list(GUIDANCE_LABELS),
        truth=np.array([[label == key for key in GUIDANCE_LABELS] for label in chosen], dtype=bool),
        left_out={
            "test_releases": rows.height - usable.height,
            "no_label": usable.height - readable.height,
        },
        made_up=model != silver.MODEL_NAME or not _GIVEN_BY_A_MODEL.fullmatch(version),
        labels_version=version,
    )


def _guidance(
    config: TrainConfig, releases: pl.DataFrame, out: Path | str
) -> tuple[Examples, dict[str, Any]]:
    """What to learn from, with long releases cut, and what training.json says about it."""
    if config.labels is None or config.test_releases is None:  # refused by the config already
        raise ValueError("the guidance task needs labels and test_releases")
    data = guidance_examples(releases, pl.read_parquet(config.labels), config.test_releases)
    if data.made_up and predict.MADE_UP not in Path(out).name:
        raise ValueError(
            f"these labels are made up: the name of the model folder must have {predict.MADE_UP!r} "
            f"in it, unlike {out}"
        )
    prompt = silver.load_prompt()
    excerpt = {
        "max_pieces": config.max_pieces,
        "head_pieces": config.head_pieces,
        "passages": prompt.passages,
        "context_lines": prompt.context_lines,
        "cut_note": prompt.cut_note,
    }
    texts = predict.excerpts(data.rows["text"].to_list(), excerpt)
    details = {
        "made_up_labels": data.made_up,
        "labels_version": data.labels_version,
        "labels_hash": schemas.file_sha256(config.labels),
        "test_releases_hash": schemas.file_sha256(config.test_releases),
        "left_out": data.left_out,
        "excerpt": excerpt,
    }
    return replace(data, rows=data.rows.with_columns(pl.Series("text", texts))), details


def train(
    config: TrainConfig, corpus: pl.DataFrame, corpus_hash: str, out: Path | str
) -> dict[str, Any]:
    """Train, keep the weights that did best on validation, and write the model folder."""
    device = predict.resolve_device(config.device)
    one_label = config.task == "guidance"
    details: dict[str, Any] = {}
    if one_label:
        data, details = _guidance(config, corpus, out)
    else:
        data = event_examples(corpus)
    folder = artifact.start(out)
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)

    tokenizer, model, revision = load_encoder(config)
    model.to(device)
    fit_texts, fit_truth = _split(data, "train", config.limit)
    check_texts, check_targets = _split(data, "validation", config.limit)
    fit_ids, check_ids = (
        predict.encode(tokenizer, texts, config.max_tokens, config.tail_tokens)
        for texts in (fit_texts, check_texts)
    )
    fit_targets = torch.tensor(fit_truth, dtype=torch.float32)
    print(f"{len(fit_ids)} training and {len(check_ids)} validation filings", flush=True)

    lengths = [len(row) for row in fit_ids]
    batches_per_epoch = math.ceil(len(lengths) / config.batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / config.accumulation_steps)
    total = min(config.epochs * steps_per_epoch, config.max_steps or sys.maxsize)
    warmup = max(1, int(config.warmup_fraction * total))
    evaluate_at = evaluation_steps(steps_per_epoch, config.evaluations_per_epoch, total)
    optimizer = make_optimizer(model, config)

    def updates() -> Iterator[list[list[int]]]:
        """The batches that make up each optimizer step."""
        while True:
            epoch = batches(lengths, config.batch_size, rng)
            for start in range(0, len(epoch), config.accumulation_steps):
                yield epoch[start : start + config.accumulation_steps]

    loss_function = (
        torch.nn.functional.cross_entropy
        if one_label
        else torch.nn.functional.binary_cross_entropy_with_logits
    )
    peak = 0
    losses: list[float] = []
    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {}
    thresholds: dict[str, float] = {}
    tuned: dict[str, float] = {}
    without_better = 0
    begun = time.perf_counter()
    training_seconds = 0.0
    model.train()
    for step, update in zip(range(total), updates(), strict=False):
        step_begun = time.perf_counter()
        for group in optimizer.param_groups:
            group["lr"] = config.learning_rate * learning_rate_factor(step, total, warmup)
        rows_in_update = sum(len(rows) for rows in update)
        step_loss = 0.0
        for rows in update:
            batch = predict.collate(tokenizer, [fit_ids[i] for i in rows], device)
            targets = fit_targets[rows].to(device)
            if step == 0:
                _check_devices(model, batch, device)
            with torch.autocast(
                device.type, torch.bfloat16, enabled=config.precision == "bfloat16"
            ):
                logits = model(**batch).logits
            loss = loss_function(logits.float(), targets)
            # Weighted by size, so a short last batch counts for what it is.
            loss = loss * len(rows) / rows_in_update
            loss.backward()
            step_loss += loss.item()
            if device.type == "mps":
                peak = max(peak, torch.mps.driver_allocated_memory())
        if not math.isfinite(step_loss):
            raise RuntimeError(f"the loss is {step_loss} at step {step + 1}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(step_loss)
        training_seconds += time.perf_counter() - step_begun

        done = step + 1
        if done not in evaluate_at:
            continue
        probs = predict.probabilities(model, tokenizer, check_ids, device, 2 * config.batch_size)
        if one_label:
            score = score_one_label(probs, check_targets, data.keys)
        else:
            tuned, score = score_validation(probs, check_targets)
        recent = losses[history[-1]["step"] if history else 0 :]
        entry = {
            "step": done,
            "train_loss": sum(recent) / len(recent),
            "validation_loss": cross_entropy(probs, check_targets, one_label),
            "validation_macro_f1": score,
        }
        history.append(entry)
        print(
            f"step {done}/{total}  train loss {entry['train_loss']:.4f}  "
            f"validation loss {entry['validation_loss']:.4f}  macro-F1 {score:.4f}  "
            f"{training_seconds / done:.2f} s a step  peak {peak / 1e9:.1f} GB",
            flush=True,
        )
        if not best or score > best["validation_macro_f1"]:
            best, thresholds, without_better = entry, tuned, 0
            model.save_pretrained(folder)
            tokenizer.save_pretrained(folder)
        else:
            without_better += 1
            if without_better >= config.patience:
                print(f"stopping: no better score in {without_better} evaluations", flush=True)
                break

    training = {
        "task": config.task,
        "base_model": config.base_model,
        "base_revision": revision,
        "seed": config.seed,
        "corpus_hash": corpus_hash,
        "device": device.type,
        "seconds": time.perf_counter() - begun,
        "peak_memory_bytes": peak if device.type == "mps" else None,
        "max_tokens": config.max_tokens,
        "tail_tokens": config.tail_tokens,
        "seconds_per_step": training_seconds / len(losses),
        "steps": len(losses),
        "best_step": best["step"],
        "validation_macro_f1": best["validation_macro_f1"],
        "training_filings": len(fit_ids),
        "validation_filings": len(check_ids),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "config": config.model_dump(exclude={"corpus", "labels", "test_releases", "out"}),
        "history": history,
        "losses": losses,
        **details,
    }
    artifact.finish(out, thresholds, training)
    return training


def _check_devices(model: Any, batch: dict[str, torch.Tensor], device: torch.device) -> None:
    """Stop if the work is not where it was asked to be."""
    found = {parameter.device.type for parameter in model.parameters()}
    found |= {tensor.device.type for tensor in batch.values()}
    print(f"model and first batch are on: {', '.join(sorted(found))}", flush=True)
    if found != {device.type}:
        raise RuntimeError(f"asked for {device.type}, but the work is on {sorted(found)}")


def score_validation(probs: np.ndarray, truth: np.ndarray) -> tuple[dict[str, float], float]:
    """Thresholds tuned on validation, and validation macro-F1 with them."""
    keys = schemas.label_keys()
    thresholds = tune_thresholds(probs, truth, ["validation"] * len(probs))
    predicted = metrics.decide(probs, thresholds, keys, np.zeros(len(probs), dtype=np.bool_))
    return thresholds, metrics.score(truth, predicted, keys).macro_f1


def score_one_label(probs: np.ndarray, truth: np.ndarray, keys: list[str]) -> float:
    """Macro-F1 when each text gets its most likely label."""
    predicted = np.eye(len(keys), dtype=np.bool_)[probs.argmax(axis=1)]
    return metrics.score(truth, predicted, keys).macro_f1


def cross_entropy(probs: np.ndarray, targets: np.ndarray, one_label: bool = False) -> float:
    clipped = np.clip(probs, 1e-7, 1 - 1e-7)
    if one_label:
        return float(-np.log(clipped[targets]).mean())
    return float(-np.where(targets, np.log(clipped), np.log(1 - clipped)).mean())


def run(args: argparse.Namespace) -> int:
    try:
        given = {
            name: getattr(args, name)
            for name in ("corpus", "out", "device", "seed", "limit")
            if getattr(args, name, None) is not None
        }
        # Validated again with the options in place, so they get the same checks as the file.
        config = TrainConfig.model_validate({**load_config(args.config).model_dump(), **given})
    except (OSError, ValidationError, yaml.YAMLError) as error:
        print(f"train: cannot use {args.config}: {error}", file=sys.stderr)
        return 2
    try:
        read = read_releases if config.task == "guidance" else schemas.read_corpus
        corpus = read(config.corpus)
        training = train(config, corpus, schemas.file_sha256(config.corpus), config.out)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"train failed: {error}", file=sys.stderr)
        return 1
    print(
        f"best validation macro-F1 {training['validation_macro_f1']:.4f} at step "
        f"{training['best_step']}, written to {config.out}"
    )
    return 0

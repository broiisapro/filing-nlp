"""Write and open a saved model folder. Its files are listed in `filing_nlp.models`."""

import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from filing_nlp import models, schemas


@dataclass(frozen=True)
class SavedModel:
    version: str
    labels: list[str]
    thresholds: dict[str, float]
    max_tokens: int
    tail_tokens: int
    tokenizer: Any
    model: Any


def working_folder(out: Path | str) -> Path:
    """Where a run writes until it is finished, so `out` only ever holds a complete model."""
    out = Path(out)
    return out.with_name(out.name + ".partial")


def start(out: Path | str) -> Path:
    """An empty working folder. Refuses to replace a finished model; clears an unfinished one."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose another folder or move it away")
    partial = working_folder(out)
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    return partial


def finish(
    out: Path | str, thresholds: Mapping[str, float], training: Mapping[str, Any]
) -> models.TrainingInfo:
    """Add what goes beside the weights, check the folder, and move it to `out`."""
    partial = working_folder(out)
    info = models.TrainingInfo.model_validate(training)
    schemas.write_thresholds(thresholds, partial / models.THRESHOLDS_FILE)
    labels = json.dumps(schemas.label_keys(), indent=2)
    (partial / models.LABELS_FILE).write_text(labels + "\n", encoding="utf-8")
    text = json.dumps(dict(training), indent=2, allow_nan=False)
    (partial / models.TRAINING_FILE).write_text(text + "\n", encoding="utf-8")
    models.validate_model_folder(partial)
    partial.rename(out)
    return info


def load(folder: Path | str) -> SavedModel:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"no model folder at {folder}")
    models.validate_model_folder(folder)
    info = models.read_training_info(folder)
    extra = info.model_extra or {}
    try:
        max_tokens, tail_tokens = int(extra["max_tokens"]), int(extra["tail_tokens"])
    except KeyError as error:
        raise schemas.SchemaError(f"{models.TRAINING_FILE}: missing {error}") from error
    return SavedModel(
        version=models.model_version(folder),
        labels=schemas.label_keys(),
        thresholds=schemas.read_thresholds(folder / models.THRESHOLDS_FILE),
        max_tokens=max_tokens,
        tail_tokens=tail_tokens,
        tokenizer=AutoTokenizer.from_pretrained(folder, local_files_only=True),
        model=AutoModelForSequenceClassification.from_pretrained(
            folder, local_files_only=True, use_safetensors=True, dtype=torch.float32
        ),
    )

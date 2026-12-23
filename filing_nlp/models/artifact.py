"""Write and open a saved model folder. Its files are listed in `filing_nlp.models`.

A folder exported to ONNX has the same files, with `model.onnx` in place of the weights.
A guidance model has no thresholds: it gives each press release its most likely label.
"""

import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import onnxruntime
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from filing_nlp import models, schemas
from filing_nlp.labeling.guidance import LABELS as GUIDANCE_LABELS

ONNX_FILE = "model.onnx"
_BESIDE_WEIGHTS = tuple(name for name in models.MODEL_FOLDER_FILES if name != models.WEIGHTS_FILE)


@dataclass(frozen=True)
class SavedModel:
    version: str
    labels: list[str]
    thresholds: dict[str, float]
    max_tokens: int
    tail_tokens: int
    tokenizer: Any
    model: Any  # a transformers model, or an ONNX Runtime session


@dataclass(frozen=True)
class SavedGuidanceModel(SavedModel):
    made_up_labels: bool  # trained on labels that no model or person really gave
    excerpt: dict[str, Any]  # how a long release is cut, for `predict.excerpts`


def task_of(folder: Path | str) -> str:
    """`events` or `guidance`. A folder that does not say is an 8-K model."""
    path = Path(folder) / models.TRAINING_FILE
    if not path.is_file():
        return "events"
    return str(json.loads(path.read_text(encoding="utf-8")).get("task", "events"))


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
    guidance = training.get("task") == "guidance"
    if not guidance:
        schemas.write_thresholds(thresholds, partial / models.THRESHOLDS_FILE)
    labels = json.dumps(list(GUIDANCE_LABELS) if guidance else schemas.label_keys(), indent=2)
    (partial / models.LABELS_FILE).write_text(labels + "\n", encoding="utf-8")
    text = json.dumps(dict(training), indent=2, allow_nan=False)
    (partial / models.TRAINING_FILE).write_text(text + "\n", encoding="utf-8")
    if guidance:
        _check_guidance_folder(partial)
    else:
        models.validate_model_folder(partial)
    partial.rename(out)
    return info


def finish_onnx(out: Path | str, source: Path | str, details: Mapping[str, Any]) -> None:
    """Add the files of the model it came from, check the folder, and move it to `out`."""
    partial, source = working_folder(out), Path(source)
    for path in source.iterdir():
        if path.is_file() and path.name not in (models.WEIGHTS_FILE, models.TRAINING_FILE):
            shutil.copyfile(path, partial / path.name)
    training = json.loads((source / models.TRAINING_FILE).read_text(encoding="utf-8"))
    text = json.dumps({**training, **details}, indent=2, allow_nan=False)
    (partial / models.TRAINING_FILE).write_text(text + "\n", encoding="utf-8")
    load_onnx(partial)
    partial.rename(out)


def _load(folder: Path, version: str, model: Any) -> SavedModel:
    info = models.read_training_info(folder)
    extra = info.model_extra or {}
    try:
        max_tokens, tail_tokens = int(extra["max_tokens"]), int(extra["tail_tokens"])
    except KeyError as error:
        raise schemas.SchemaError(f"{models.TRAINING_FILE}: missing {error}") from error
    return SavedModel(
        version=version,
        labels=schemas.label_keys(),
        thresholds=schemas.read_thresholds(folder / models.THRESHOLDS_FILE),
        max_tokens=max_tokens,
        tail_tokens=tail_tokens,
        tokenizer=AutoTokenizer.from_pretrained(folder, local_files_only=True),
        model=model,
    )


def load(folder: Path | str) -> SavedModel:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"no model folder at {folder}")
    if task_of(folder) != "events":
        raise ValueError(f"{folder} holds a {task_of(folder)} model, not one for 8-K filings")
    models.validate_model_folder(folder)
    return _load(folder, models.model_version(folder), _weights(folder))


def _weights(folder: Path) -> Any:
    return AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, dtype=torch.float32
    )


def _check_guidance_folder(folder: Path) -> None:
    needed = [name for name in models.MODEL_FOLDER_FILES if name != models.THRESHOLDS_FILE]
    missing = [name for name in needed if not (folder / name).is_file()]
    if missing:
        raise schemas.SchemaError(f"model folder {folder}: missing {', '.join(missing)}")
    if json.loads((folder / models.LABELS_FILE).read_text("utf-8")) != list(GUIDANCE_LABELS):
        raise schemas.SchemaError(f"{models.LABELS_FILE} does not match the guidance labels")


def load_guidance(folder: Path | str) -> SavedGuidanceModel:
    folder = Path(folder)
    if task_of(folder) != "guidance":
        raise ValueError(f"{folder} does not hold a guidance model")
    _check_guidance_folder(folder)
    details = models.read_training_info(folder).model_extra or {}
    try:
        return SavedGuidanceModel(
            version=models.model_version(folder),
            labels=list(GUIDANCE_LABELS),
            thresholds={},
            max_tokens=int(details["max_tokens"]),
            tail_tokens=int(details["tail_tokens"]),
            tokenizer=AutoTokenizer.from_pretrained(folder, local_files_only=True),
            model=_weights(folder),
            made_up_labels=bool(details["made_up_labels"]),
            excerpt=dict(details["excerpt"]),
        )
    except KeyError as error:
        raise schemas.SchemaError(f"{models.TRAINING_FILE}: missing {error}") from error


def is_onnx(folder: Path | str) -> bool:
    return (Path(folder) / ONNX_FILE).is_file()


def open_onnx(path: Path) -> onnxruntime.InferenceSession:
    try:
        return onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    except Exception as error:  # its exceptions share no class of their own
        raise RuntimeError(f"{path} cannot be opened: {error}") from error


def load_onnx(folder: Path | str) -> SavedModel:
    folder = Path(folder)
    missing = [name for name in _BESIDE_WEIGHTS if not (folder / name).is_file()]
    if missing:
        raise schemas.SchemaError(f"model folder {folder}: missing {', '.join(missing)}")
    if json.loads((folder / models.LABELS_FILE).read_text("utf-8")) != schemas.label_keys():
        raise schemas.SchemaError(f"{models.LABELS_FILE} does not match the keys in labels.yaml")
    path = folder / ONNX_FILE
    version = "ft-onnx-" + schemas.file_sha256(path)[:12]
    return _load(folder, version, open_onnx(path))

"""Models, and the layout of a saved fine-tuned model folder.

Importing this package must stay cheap: it does not import torch.
"""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from filing_nlp import schemas

CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"
TOKENIZER_CONFIG_FILE = "tokenizer_config.json"
THRESHOLDS_FILE = "thresholds.json"
LABELS_FILE = "labels.json"  # the label keys, in order
TRAINING_FILE = "training.json"

MODEL_FOLDER_FILES = (
    CONFIG_FILE,
    WEIGHTS_FILE,
    TOKENIZER_CONFIG_FILE,
    THRESHOLDS_FILE,
    LABELS_FILE,
    TRAINING_FILE,
)


class TrainingInfo(BaseModel):
    """What training.json records. Further details may be added."""

    model_config = ConfigDict(extra="allow")

    base_model: str
    base_revision: str
    seed: int
    corpus_hash: str  # schemas.file_sha256 of corpus.parquet
    device: str
    seconds: float = Field(ge=0)
    peak_memory_bytes: int | None = Field(ge=0)  # None where it cannot be measured


def model_version(folder: Path | str) -> str:
    return "ft-" + schemas.file_sha256(Path(folder) / WEIGHTS_FILE)[:12]


def read_training_info(folder: Path | str) -> TrainingInfo:
    text = (Path(folder) / TRAINING_FILE).read_text(encoding="utf-8")
    try:
        return TrainingInfo.model_validate_json(text)
    except ValidationError as error:
        raise schemas.SchemaError(f"{TRAINING_FILE}: {error}") from error


def validate_model_folder(folder: Path | str) -> None:
    folder = Path(folder)
    missing = [name for name in MODEL_FOLDER_FILES if not (folder / name).is_file()]
    if missing:
        raise schemas.SchemaError(f"model folder {folder}: missing {', '.join(missing)}")
    labels = json.loads((folder / LABELS_FILE).read_text(encoding="utf-8"))
    if labels != schemas.label_keys():
        raise schemas.SchemaError(f"{LABELS_FILE} does not match the keys in labels.yaml")
    schemas.read_thresholds(folder / THRESHOLDS_FILE)
    read_training_info(folder)

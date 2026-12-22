"""The label set and the files that different parts of the project exchange.

Read and write those files through this module: every read and write is checked.
"""

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from functools import cache
from pathlib import Path

import polars as pl
import yaml

LABELS_PATH = Path(__file__).resolve().parents[1] / "configs" / "labels.yaml"
SPLITS = ("train", "validation", "test")

CORPUS_COLUMNS = (
    "accession",
    "cik",
    "company",
    "acceptance_ts",
    "text",
    "labels",
    "split",
    "heldout_company",
)
# A predictions file has these, then one probability column per label.
PREDICTION_COLUMNS = ("accession", "model", "model_version", "split", "abstained")

_ACCESSION = re.compile(r"[0-9]{10}-[0-9]{2}-[0-9]{6}")


class SchemaError(ValueError):
    """A file or table does not have the agreed shape."""


@dataclass(frozen=True)
class Label:
    key: str
    code: str | None  # None for "other"
    title: str
    short_name: str


def load_labels(path: Path | str = LABELS_PATH) -> list[Label]:
    content = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    entries = content.get("labels") if isinstance(content, dict) else None
    if not isinstance(entries, list) or not entries:
        raise SchemaError(f"{path}: expected a non-empty list under 'labels'")

    names = {field.name for field in fields(Label)}
    labels = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise SchemaError(f"{path}: every label must be a mapping, got {entry!r}")
        if set(entry) != names:
            raise SchemaError(f"{path}: a label needs exactly {sorted(names)}, got {entry!r}")
        for name in ("key", "title", "short_name"):
            if not isinstance(entry[name], str) or not entry[name].strip():
                raise SchemaError(f"{path}: {name} must be non-empty text in {entry!r}")
        code = entry["code"]
        if code is not None and not isinstance(code, str):
            raise SchemaError(f"{path}: code must be quoted text or null in {entry!r}")
        expected = "other" if code is None else "item_" + code.replace(".", "_")
        if entry["key"] != expected:
            raise SchemaError(f"{path}: key {entry['key']!r} does not match code {code!r}")
        labels.append(Label(**entry))

    keys = [label.key for label in labels]
    if len(set(keys)) != len(keys):
        raise SchemaError(f"{path}: a label is listed twice")
    if "other" not in keys:
        raise SchemaError(f"{path}: the 'other' label is missing")
    if keys != sorted(keys):
        raise SchemaError(f"{path}: labels must be listed in key order")
    return labels


@cache
def _default_keys() -> tuple[str, ...]:
    return tuple(label.key for label in load_labels())


def label_keys() -> list[str]:
    """Label keys in the order of labels.yaml."""
    return list(_default_keys())


def prob_columns() -> list[str]:
    return [f"prob_{key}" for key in label_keys()]


def _check_columns(df: pl.DataFrame, expected: list[str], what: str) -> None:
    missing = [name for name in expected if name not in df.columns]
    if missing:
        raise SchemaError(f"{what}: missing columns: {', '.join(missing)}")
    extra = [name for name in df.columns if name not in expected]
    if extra:
        raise SchemaError(f"{what}: unexpected columns: {', '.join(extra)}")


def _check_type(ok: bool, df: pl.DataFrame, column: str, wanted: str, what: str) -> None:
    if not ok:
        raise SchemaError(f"{what}: {column} must be {wanted}, got {df.schema[column]}")


def _check_no_nulls(df: pl.DataFrame, what: str) -> None:
    for column in df.columns:
        if df[column].null_count():
            raise SchemaError(f"{what}: null values in {column}")


def _check_rows(df: pl.DataFrame, bad: pl.Expr, problem: str, what: str) -> None:
    """Refuse the table if any row matches `bad`, naming the first such filing."""
    rows = df.filter(bad)
    if rows.height:
        first = rows["accession"][0]
        raise SchemaError(f"{what}: {problem} ({rows.height} rows, first: {first!r})")


def _check_filings(df: pl.DataFrame, what: str) -> None:
    """Rules shared by both files: well-formed, unique accessions and known splits."""
    wrong = [a for a in df["accession"] if not _ACCESSION.fullmatch(a)]
    if wrong:
        raise SchemaError(
            f"{what}: accession must look like 0000320193-24-000001, got {wrong[0]!r}"
        )
    _check_rows(df, pl.col("accession").is_duplicated(), "accession listed more than once", what)
    _check_rows(df, ~pl.col("split").is_in(SPLITS), f"split must be one of {SPLITS}", what)


def validate_corpus(df: pl.DataFrame) -> None:
    what = "corpus"
    _check_columns(df, list(CORPUS_COLUMNS), what)
    types = df.schema
    for column in ("accession", "company", "text", "split"):
        _check_type(types[column] == pl.String, df, column, "text", what)
    _check_type(types["cik"].is_integer(), df, "cik", "a whole number", what)
    ts = types["acceptance_ts"]
    is_utc = isinstance(ts, pl.Datetime) and ts.time_zone == "UTC"
    _check_type(is_utc, df, "acceptance_ts", "a UTC datetime", what)
    _check_type(types["labels"] == pl.List(pl.String), df, "labels", "a list of text", what)
    _check_type(types["heldout_company"] == pl.Boolean, df, "heldout_company", "boolean", what)
    _check_no_nulls(df, what)
    _check_filings(df, what)

    _check_rows(df, pl.col("cik") <= 0, "cik must be positive", what)
    _check_rows(df, pl.col("text").str.contains(r"^\s*$"), "text is empty", what)
    _check_rows(df, pl.col("labels").list.len() == 0, "no labels", what)
    known = set(label_keys())
    for accession, labels in zip(df["accession"], df["labels"].to_list(), strict=True):
        unknown = [label for label in labels if label not in known]
        if unknown:
            raise SchemaError(f"{what}: unknown label {unknown[0]!r} in {accession}")
        if labels != sorted(set(labels)):
            raise SchemaError(f"{what}: labels must be sorted without repeats in {accession}")

    _check_rows(
        df,
        pl.col("heldout_company") & (pl.col("split") == "train"),
        "a held-out company is in train",
        what,
    )
    _check_rows(
        df,
        pl.col("heldout_company").n_unique().over("cik") > 1,
        "heldout_company must be the same for every filing of a company",
        what,
    )


def validate_predictions(df: pl.DataFrame) -> None:
    what = "predictions"
    probs = prob_columns()
    _check_columns(df, [*PREDICTION_COLUMNS, *probs], what)
    if [name for name in df.columns if name in probs] != probs:
        raise SchemaError(f"{what}: probability columns must follow the order of labels.yaml")
    for column in ("accession", "model", "model_version", "split"):
        _check_type(df.schema[column] == pl.String, df, column, "text", what)
    _check_type(df.schema["abstained"] == pl.Boolean, df, "abstained", "boolean", what)
    for column in probs:
        _check_type(df.schema[column].is_float(), df, column, "a float", what)
    _check_no_nulls(df, what)
    _check_filings(df, what)

    for column in probs:
        outside = pl.col(column).is_nan() | (pl.col(column) < 0) | (pl.col(column) > 1)
        _check_rows(df, outside, f"{column} must be between 0 and 1", what)
    for column in ("model", "model_version"):
        _check_rows(df, pl.col(column) == "", f"{column} is empty", what)
        if df[column].n_unique() > 1:
            raise SchemaError(f"{what}: a file holds one {column}, found several")


def validate_thresholds(thresholds: object) -> None:
    """Thresholds are a JSON object giving every label a number from 0 to 1."""
    if not isinstance(thresholds, Mapping):
        raise SchemaError("thresholds: expected a JSON object")
    keys = label_keys()
    missing = [key for key in keys if key not in thresholds]
    if missing:
        raise SchemaError(f"thresholds: missing: {', '.join(missing)}")
    unknown = [str(key) for key in thresholds if key not in keys]
    if unknown:
        raise SchemaError(f"thresholds: unknown: {', '.join(unknown)}")
    for key, value in thresholds.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise SchemaError(f"thresholds: {key} must be a number, got {value!r}")
        if math.isnan(value) or not 0 <= value <= 1:
            raise SchemaError(f"thresholds: {key} must be between 0 and 1, got {value}")


def read_corpus(path: Path | str) -> pl.DataFrame:
    df = pl.read_parquet(path)
    validate_corpus(df)
    return df


def write_corpus(df: pl.DataFrame, path: Path | str) -> None:
    validate_corpus(df)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)


def read_predictions(path: Path | str) -> pl.DataFrame:
    df = pl.read_parquet(path)
    validate_predictions(df)
    return df


def write_predictions(df: pl.DataFrame, path: Path | str) -> None:
    validate_predictions(df)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)


def thresholds_path(predictions: Path | str) -> Path:
    """`preds/ft.parquet` keeps its thresholds in `preds/ft.thresholds.json`."""
    return Path(predictions).with_suffix(".thresholds.json")


def read_thresholds(path: Path | str) -> dict[str, float]:
    thresholds = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_thresholds(thresholds)
    return {key: float(thresholds[key]) for key in label_keys()}


def write_thresholds(thresholds: Mapping[str, float], path: Path | str) -> None:
    validate_thresholds(thresholds)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(dict(thresholds), indent=2) + "\n", encoding="utf-8")


def file_sha256(path: Path | str) -> str:
    """Used wherever a file's identity is recorded, such as the corpus or model weights."""
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

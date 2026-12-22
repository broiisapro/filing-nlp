import hashlib
import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from filing_nlp import schemas

Change = Callable[[pl.DataFrame], pl.DataFrame]


def set_first(column: str, value: Any) -> Change:
    """Replace one value in the first row, keeping the column type."""

    def change(df: pl.DataFrame) -> pl.DataFrame:
        values = df[column].to_list()
        values[0] = value
        return df.with_columns(pl.Series(column, values, dtype=df.schema[column]))

    return change


def test_the_made_up_corpus_is_valid_and_round_trips(
    corpus_df: pl.DataFrame, corpus_path: Path
) -> None:
    assert schemas.read_corpus(corpus_path).equals(corpus_df)
    assert set(corpus_df["split"]) == {"train", "validation", "test"}
    heldout = corpus_df.filter("heldout_company")
    assert set(heldout["split"]) == {"validation", "test"}


BAD_CORPUS: list[tuple[str, Change, str]] = [
    ("missing column", lambda df: df.drop("company"), "missing columns: company"),
    ("extra column", lambda df: df.with_columns(pl.lit(1).alias("x")), "unexpected columns: x"),
    ("cik as text", lambda df: df.with_columns(pl.col("cik").cast(pl.String)), "cik"),
    ("company as number", lambda df: df.with_columns(pl.col("cik").alias("company")), "company"),
    (
        "time without zone",
        lambda df: df.with_columns(pl.col("acceptance_ts").dt.replace_time_zone(None)),
        "acceptance_ts",
    ),
    (
        "time not in UTC",
        lambda df: df.with_columns(
            pl.col("acceptance_ts").dt.convert_time_zone("America/New_York")
        ),
        "acceptance_ts",
    ),
    ("labels as text", lambda df: df.with_columns(pl.col("labels").list.join(",")), "labels"),
    ("flag as number", lambda df: df.with_columns(pl.col("heldout_company").cast(pl.Int8)), "held"),
    ("null value", set_first("company", None), "null values in company"),
    ("short accession", set_first("accession", "320193-24-1"), "accession"),
    ("cik not positive", set_first("cik", 0), "cik"),
    ("empty text", set_first("text", ""), "text is empty"),
    ("blank text", set_first("text", " \n\t "), "text is empty"),
    ("no labels", set_first("labels", []), "no labels"),
    ("unknown label", set_first("labels", ["item_9_01"]), "unknown label"),
    ("null label", set_first("labels", [None]), "unknown label"),
    ("unsorted labels", set_first("labels", ["other", "item_1_01"]), "sorted"),
    ("repeated label", set_first("labels", ["other", "other"]), "sorted"),
    ("unknown split", set_first("split", "dev"), "split"),
    (
        "held-out company in train",
        lambda df: df.with_columns(pl.col("heldout_company") | (pl.col("cik") == 1001)),
        "held-out",
    ),
    (
        "company only partly held out",
        lambda df: df.with_columns(pl.col("heldout_company") & (pl.col("split") == "test")),
        "same for every filing",
    ),
    ("duplicate accession", lambda df: pl.concat([df, df.head(1)]), "more than once"),
]


@pytest.mark.parametrize(
    ("change", "message"), [c[1:] for c in BAD_CORPUS], ids=[c[0] for c in BAD_CORPUS]
)
def test_a_bad_corpus_file_is_refused(
    corpus_df: pl.DataFrame, tmp_path: Path, change: Change, message: str
) -> None:
    path = tmp_path / "bad.parquet"
    change(corpus_df).write_parquet(path)
    with pytest.raises(schemas.SchemaError, match=message):
        schemas.read_corpus(path)


def test_a_bad_corpus_is_never_written(corpus_df: pl.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "corpus.parquet"
    with pytest.raises(schemas.SchemaError):
        schemas.write_corpus(set_first("text", "")(corpus_df), path)
    assert not path.exists()


def test_the_made_up_predictions_are_valid_and_round_trip(
    predictions_df: pl.DataFrame, predictions_path: Path
) -> None:
    assert schemas.read_predictions(predictions_path).equals(predictions_df)
    assert predictions_df["abstained"].sum() == 1


BAD_PREDICTIONS: list[tuple[str, Change, str]] = [
    ("missing label", lambda df: df.drop("prob_other"), "missing columns: prob_other"),
    ("missing flag", lambda df: df.drop("abstained"), "missing columns: abstained"),
    ("extra column", lambda df: df.with_columns(pl.lit(1).alias("x")), "unexpected columns: x"),
    ("labels out of order", lambda df: df.select(df.columns[::-1]), "order"),
    ("whole numbers", lambda df: df.with_columns(pl.col("prob_other").cast(pl.Int8)), "float"),
    ("flag as text", lambda df: df.with_columns(pl.col("abstained").cast(pl.String)), "abstained"),
    ("null probability", set_first("prob_other", None), "null values in prob_other"),
    ("not a number", set_first("prob_other", float("nan")), "between 0 and 1"),
    ("above one", set_first("prob_other", 1.5), "between 0 and 1"),
    ("below zero", set_first("prob_other", -0.1), "between 0 and 1"),
    ("bad accession", set_first("accession", "abc"), "accession"),
    ("unknown split", set_first("split", "dev"), "split"),
    ("two models", set_first("model", "another"), "one model"),
    ("two versions", set_first("model_version", "example-2"), "one model_version"),
    (
        "empty version",
        lambda df: df.with_columns(pl.lit("").alias("model_version")),
        "model_version",
    ),
    ("duplicate filing", lambda df: pl.concat([df, df.head(1)]), "more than once"),
]


@pytest.mark.parametrize(
    ("change", "message"),
    [c[1:] for c in BAD_PREDICTIONS],
    ids=[c[0] for c in BAD_PREDICTIONS],
)
def test_a_bad_predictions_file_is_refused(
    predictions_df: pl.DataFrame, tmp_path: Path, change: Change, message: str
) -> None:
    path = tmp_path / "bad.parquet"
    change(predictions_df).write_parquet(path)
    with pytest.raises(schemas.SchemaError, match=message):
        schemas.read_predictions(path)


def thresholds() -> dict[str, float]:
    return dict.fromkeys(schemas.label_keys(), 0.5)


def test_thresholds_sit_beside_the_predictions_file(tmp_path: Path) -> None:
    preds = tmp_path / "ft.parquet"
    path = schemas.thresholds_path(preds)
    assert path == tmp_path / "ft.thresholds.json"
    schemas.write_thresholds(thresholds(), path)
    assert schemas.read_thresholds(path) == thresholds()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ({k: v for k, v in thresholds().items() if k != "other"}, "missing: other"),
        (thresholds() | {"item_9_01": 0.5}, "unknown: item_9_01"),
        (thresholds() | {"other": 1.5}, "between 0 and 1"),
        (thresholds() | {"other": float("nan")}, "between 0 and 1"),
        (thresholds() | {"other": "0.5"}, "number"),
        (thresholds() | {"other": True}, "number"),
        ([0.5], "object"),
    ],
)
def test_a_bad_thresholds_file_is_refused(tmp_path: Path, content: object, message: str) -> None:
    path = tmp_path / "ft.thresholds.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(schemas.SchemaError, match=message):
        schemas.read_thresholds(path)


def test_file_sha256(tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"abc")
    assert schemas.file_sha256(path) == hashlib.sha256(b"abc").hexdigest()


def test_fixture_times_are_utc(corpus_df: pl.DataFrame) -> None:
    first = corpus_df["acceptance_ts"][0]
    assert isinstance(first, datetime)
    offset = first.utcoffset()
    assert offset is not None
    assert offset.total_seconds() == 0

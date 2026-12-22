"""A small made-up corpus and predictions file shared by the tests.

Companies 1001-1005 appear in every split. Companies 2001 and 2002 are held out,
so they appear only in validation and test. Every label occurs in every split.
"""

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from filing_nlp import schemas

SEEN_COMPANIES = [1001, 1002, 1003, 1004, 1005]
HELDOUT_COMPANIES = [2001, 2002]

SENTENCES = {
    "item_1_01": "signed a five-year supply contract with a large customer.",
    "item_1_02": "ended its distribution arrangement with a former partner.",
    "item_2_01": "closed its purchase of a regional software business.",
    "item_2_02": "reported higher quarterly revenue and earnings per share.",
    "item_2_03": "borrowed under a new term loan that matures in 2030.",
    "item_3_02": "sold new shares to two investors in a private placement.",
    "item_5_02": "said its finance chief will step down and named a successor.",
    "item_5_03": "approved changes to its corporate bylaws.",
    "item_5_07": "counted shareholder ballots from its annual meeting.",
    "item_7_01": "will show slides at an investor conference.",
    "item_8_01": "announced a share repurchase program and a dividend.",
    "other": "disclosed a security incident at one data centre.",
}


def _corpus_rows() -> list[dict[str, object]]:
    keys = list(SENTENCES)
    everyone = SEEN_COMPANIES + HELDOUT_COMPANIES
    plan = [
        ("train", [2019, 2020, 2021, 2022], SEEN_COMPANIES, 2 * len(keys)),
        ("validation", [2023], everyone, len(keys)),
        ("test", [2024, 2025], everyone, len(keys)),
    ]
    rows: list[dict[str, object]] = []
    for split, years, companies, singles in plan:
        label_sets = [[keys[i % len(keys)]] for i in range(singles)]
        label_sets += [["item_1_01", "item_2_03"], ["item_2_02", "item_7_01"]]
        for i, labels in enumerate(label_sets):
            cik = companies[i % len(companies)]
            accepted = datetime(years[i % len(years)], 1 + i % 12, 1 + i % 27, 21, 5, tzinfo=UTC)
            name = f"Example Company {cik}"
            body = " ".join(f"The company {SENTENCES[key]}" for key in labels)
            rows.append(
                {
                    "accession": f"{cik:010d}-{accepted.year % 100:02d}-{len(rows) + 1:06d}",
                    "cik": cik,
                    "company": name,
                    "acceptance_ts": accepted,
                    "text": f"{name} update dated {accepted:%d %B %Y}. {body}",
                    "labels": sorted(labels),
                    "split": split,
                    "heldout_company": cik in HELDOUT_COMPANIES,
                }
            )
    return rows


@pytest.fixture
def corpus_df() -> pl.DataFrame:
    return pl.DataFrame(_corpus_rows())


@pytest.fixture
def predictions_df(corpus_df: pl.DataFrame) -> pl.DataFrame:
    """Predictions for validation and test: mostly right, some wrong, one abstention."""
    keys = schemas.label_keys()
    rows: list[dict[str, object]] = []
    scored = corpus_df.filter(pl.col("split") != "train")
    for i, filing in enumerate(scored.iter_rows(named=True)):
        abstained = i == 3
        # Every fifth filing gets the next label over instead of the right one.
        guessed = {
            keys[(keys.index(label) + 1) % len(keys)] if i % 5 == 4 else label
            for label in filing["labels"]
        }
        row: dict[str, object] = {
            "accession": filing["accession"],
            "model": "example",
            "model_version": "example-1",
            "split": filing["split"],
            "abstained": abstained,
        }
        for key in keys:
            row[f"prob_{key}"] = 0.0 if abstained else (0.9 if key in guessed else 0.1)
        rows.append(row)
    return pl.DataFrame(rows)


@pytest.fixture
def corpus_path(corpus_df: pl.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "corpus.parquet"
    schemas.write_corpus(corpus_df, path)
    return path


@pytest.fixture
def predictions_path(predictions_df: pl.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "example.parquet"
    schemas.write_predictions(predictions_df, path)
    return path

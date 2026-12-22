"""Match a predictions file to the filings it should cover."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from filing_nlp import schemas


class RowMismatchError(ValueError):
    """The predictions do not cover exactly the filings of the split."""


@dataclass(frozen=True)
class ScoredRows:
    """The filings of one split, in corpus order, with what a model said about each."""

    accessions: list[str]
    truth: NDArray[np.bool_]
    probs: NDArray[np.float64]
    abstained: NDArray[np.bool_]
    heldout_company: NDArray[np.bool_]


def label_matrix(labels: list[list[str]]) -> NDArray[np.bool_]:
    """One row per filing and one column per label, in the order of labels.yaml."""
    column = {key: i for i, key in enumerate(schemas.label_keys())}
    matrix = np.zeros((len(labels), len(column)), dtype=np.bool_)
    for row, names in enumerate(labels):
        for name in names:
            matrix[row, column[name]] = True
    return matrix


def scored_rows(corpus: pl.DataFrame, predictions: pl.DataFrame, split: str) -> ScoredRows:
    """Refuses predictions that miss a filing or add one: both would change the score."""
    if split not in schemas.SPLITS:
        raise ValueError(f"split must be one of {schemas.SPLITS}, got {split!r}")
    schemas.validate_corpus(corpus)
    schemas.validate_predictions(predictions)
    filings = corpus.filter(pl.col("split") == split)
    predicted = predictions.filter(pl.col("split") == split)
    if filings.height == 0:
        raise RowMismatchError(f"the corpus has no {split} filings")

    wanted, got = set(filings["accession"]), set(predicted["accession"])
    problems = []
    if missing := sorted(wanted - got):
        problems.append(f"{len(missing)} filing(s) have no prediction, first {missing[0]}")
    if extra := sorted(got - wanted):
        problems.append(f"{len(extra)} prediction(s) are not in the corpus, first {extra[0]}")
    if problems:
        raise RowMismatchError(f"{split}: " + "; ".join(problems))

    ordered = filings.select("accession").join(
        predicted, on="accession", how="left", maintain_order="left", validate="1:1"
    )
    return ScoredRows(
        accessions=filings["accession"].to_list(),
        truth=label_matrix(filings["labels"].to_list()),
        probs=ordered.select(schemas.prob_columns()).to_numpy().astype(np.float64),
        abstained=ordered["abstained"].to_numpy().astype(np.bool_),
        heldout_company=filings["heldout_company"].to_numpy().astype(np.bool_),
    )

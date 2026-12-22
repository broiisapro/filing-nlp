"""Choose the probability at which each label counts as a yes.

Only validation filings may decide this. Test filings would make the test score too good,
and a model's probabilities on its own training filings are too confident.
"""

from collections.abc import Sequence

import numpy as np
import polars as pl
from numpy.typing import NDArray

from filing_nlp import schemas
from filing_nlp.eval.rows import scored_rows

TUNING_SPLIT = "validation"
DEFAULT_THRESHOLD = 0.5


def tune_thresholds(
    probs: NDArray[np.floating], labels: NDArray[np.bool_], split: Sequence[str] | pl.Series
) -> dict[str, float]:
    """The threshold with the best F1 for each label, on validation filings only.

    `probs` and `labels` have one row per filing and one column per label, in the order of
    labels.yaml. `split` holds the split of every filing, and anything but validation is
    refused. A filing gets a label when its probability is at or above the threshold.
    """
    if isinstance(split, str):
        raise TypeError("give one split per filing, not one name for all of them")
    others = sorted(set(split) - {TUNING_SPLIT})
    if others:
        raise ValueError(f"thresholds are tuned on validation filings only, got {others}")
    keys = schemas.label_keys()
    if probs.shape != labels.shape or probs.ndim != 2 or probs.shape[1] != len(keys):
        raise ValueError(f"shapes {probs.shape} and {labels.shape} do not fit {len(keys)} labels")
    if len(split) != len(probs):
        raise ValueError(f"give one split per filing: {len(split)} for {len(probs)} filings")
    if len(probs) == 0:
        raise ValueError("no filings to tune on")
    exact = probs.astype(np.float64)
    if not ((exact >= 0) & (exact <= 1)).all():
        raise ValueError("probabilities must be between 0 and 1")
    truth = labels.astype(np.bool_)
    return {key: _best_threshold(exact[:, i], truth[:, i]) for i, key in enumerate(keys)}


def _best_threshold(probs: NDArray[np.float64], truth: NDArray[np.bool_]) -> float:
    positives = int(truth.sum())
    if positives == 0:
        return DEFAULT_THRESHOLD
    values, which = np.unique(probs, return_inverse=True)
    # For a cut at each distinct value: the filings at or above it, and how many are right.
    predicted = np.bincount(which)[::-1].cumsum()[::-1]
    correct = np.bincount(which, weights=truth)[::-1].cumsum()[::-1]
    f1 = 2 * correct / (predicted + positives)

    # Cut midway to the next lower value, so that a filing scored a little lower still passes.
    cuts = values.copy()
    middle = (values[:-1] + values[1:]) / 2
    cuts[1:] = np.where(middle > values[:-1], middle, values[1:])
    best = cuts[f1 == f1.max()]
    return float(best[np.abs(best - DEFAULT_THRESHOLD).argmin()])


def tune_from_corpus(corpus: pl.DataFrame, predictions: pl.DataFrame) -> dict[str, float]:
    """Tune on the validation filings of a corpus. Every one of them needs a prediction."""
    rows = scored_rows(corpus, predictions, TUNING_SPLIT)
    return tune_thresholds(rows.probs, rows.truth, [TUNING_SPLIT] * len(rows.accessions))

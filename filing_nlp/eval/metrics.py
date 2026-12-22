"""Scores for multi-label predictions, and how sure they are.

Truth and predictions are boolean arrays with one row per filing and one column per label.
A label with no positives and no predictions scores F1 = 0, like scikit-learn's
`zero_division=0`, so macro F1 always averages over every label.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

BoolArray = NDArray[np.bool_]
FloatArray = NDArray[np.float64]

CALIBRATION_BINS = 15
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 13
_PERCENTILES = (2.5, 97.5)


@dataclass(frozen=True)
class LabelScore:
    precision: float
    recall: float
    f1: float
    support: int
    true_positives: int
    false_positives: int
    false_negatives: int


@dataclass(frozen=True)
class Scores:
    filings: int
    macro_f1: float
    micro_f1: float
    micro_precision: float
    micro_recall: float
    subset_accuracy: float
    per_label: dict[str, LabelScore]


@dataclass(frozen=True)
class Interval:
    """A value on all filings, and the 95% bootstrap interval around it."""

    value: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        """For a difference between two models: whether one is better."""
        return self.low > 0 or self.high < 0


def _ratio(top: FloatArray, bottom: FloatArray) -> FloatArray:
    return np.divide(top, bottom, out=np.zeros_like(top), where=bottom > 0)


def _check(truth: BoolArray, predicted: BoolArray) -> None:
    if truth.ndim != 2 or truth.shape != predicted.shape:
        raise ValueError(f"truth and predictions differ in shape: {truth.shape}, {predicted.shape}")
    if len(truth) == 0:
        raise ValueError("no filings to score")
    if truth.dtype != np.bool_ or predicted.dtype != np.bool_:
        raise TypeError("truth and predictions must be boolean")


def decide(
    probs: NDArray[np.floating],
    thresholds: Mapping[str, float],
    keys: Sequence[str],
    abstained: BoolArray,
) -> BoolArray:
    """Turn probabilities into labels. An abstention predicts no label at all."""
    cuts = np.array([thresholds[key] for key in keys], dtype=np.float64)
    decided: BoolArray = probs.astype(np.float64) >= cuts
    return decided & ~abstained[:, np.newaxis]


def score(truth: BoolArray, predicted: BoolArray, keys: Sequence[str]) -> Scores:
    _check(truth, predicted)
    if truth.shape[1] != len(keys):
        raise ValueError(f"shape {truth.shape} does not fit {len(keys)} labels")
    tp = (truth & predicted).sum(axis=0).astype(np.float64)
    fp = (~truth & predicted).sum(axis=0).astype(np.float64)
    fn = (truth & ~predicted).sum(axis=0).astype(np.float64)
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    all_tp, all_fp, all_fn = (np.array([counts.sum()]) for counts in (tp, fp, fn))
    return Scores(
        filings=len(truth),
        macro_f1=float(f1.mean()),
        micro_f1=float(_ratio(2 * all_tp, 2 * all_tp + all_fp + all_fn)[0]),
        micro_precision=float(_ratio(all_tp, all_tp + all_fp)[0]),
        micro_recall=float(_ratio(all_tp, all_tp + all_fn)[0]),
        subset_accuracy=float((truth == predicted).all(axis=1).mean()),
        per_label={
            key: LabelScore(
                precision=float(precision[i]),
                recall=float(recall[i]),
                f1=float(f1[i]),
                support=int(tp[i] + fn[i]),
                true_positives=int(tp[i]),
                false_positives=int(fp[i]),
                false_negatives=int(fn[i]),
            )
            for i, key in enumerate(keys)
        },
    )


def calibration_errors(
    probs: NDArray[np.floating],
    truth: BoolArray,
    keys: Sequence[str],
    bins: int = CALIBRATION_BINS,
) -> dict[str, float]:
    """Expected calibration error of each label, over bins of equal width.

    In each bin, the gap between the mean probability and the share of filings that have
    the label, weighted by the filings in the bin. Report the mean over labels. This means
    nothing for a model that only answers yes or no.
    """
    if probs.shape != truth.shape or truth.shape[1] != len(keys):
        raise ValueError(f"shapes {probs.shape} and {truth.shape} do not fit {len(keys)} labels")
    if len(truth) == 0:
        raise ValueError("no filings to score")
    errors = {}
    for i, key in enumerate(keys):
        column = probs[:, i].astype(np.float64)
        which = np.minimum((column * bins).astype(np.int64), bins - 1)
        predicted = np.bincount(which, weights=column, minlength=bins)
        actual = np.bincount(which, weights=truth[:, i], minlength=bins)
        errors[key] = float(np.abs(predicted - actual).sum() / len(column))
    return errors


def _per_filing(truth: BoolArray, predicted: BoolArray) -> FloatArray:
    """One row per filing, so that counts for any sample are a weighted sum of rows."""
    _check(truth, predicted)
    exact = (truth == predicted).all(axis=1, keepdims=True)
    parts = [truth & predicted, ~truth & predicted, truth & ~predicted, exact]
    return np.hstack(parts).astype(np.float64)


def _headline(counts: FloatArray, filings: int) -> dict[str, FloatArray]:
    """The headline scores for each row of summed counts."""
    tp, fp, fn = np.split(counts[:, :-1], 3, axis=1)
    all_tp, all_fp, all_fn = tp.sum(axis=1), fp.sum(axis=1), fn.sum(axis=1)
    return {
        "macro_f1": _ratio(2 * tp, 2 * tp + fp + fn).mean(axis=1),
        "micro_f1": _ratio(2 * all_tp, 2 * all_tp + all_fp + all_fn),
        "subset_accuracy": counts[:, -1] / filings,
    }


def _sample_weights(filings: int, samples: int, seed: int) -> FloatArray:
    """How often each filing is drawn in each sample."""
    rng = np.random.default_rng(seed)
    draws = (rng.integers(0, filings, size=filings) for _ in range(samples))
    return np.stack([np.bincount(d, minlength=filings) for d in draws]).astype(np.float64)


def _interval(value: FloatArray, sampled: FloatArray) -> Interval:
    low, high = np.percentile(sampled, _PERCENTILES)
    return Interval(value=float(value[0]), low=float(low), high=float(high))


def bootstrap_intervals(
    truth: BoolArray,
    predicted: BoolArray,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Interval]:
    """Macro F1, micro F1 and subset accuracy with intervals from resampling filings."""
    rows = _per_filing(truth, predicted)
    weights = _sample_weights(len(rows), samples, seed)
    value = _headline(rows.sum(axis=0, keepdims=True), len(rows))
    sampled = _headline(weights @ rows, len(rows))
    return {name: _interval(value[name], sampled[name]) for name in value}


def paired_differences(
    truth: BoolArray,
    first: BoolArray,
    second: BoolArray,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Interval]:
    """`first` minus `second`, with both models scored on the same filings in every sample."""
    rows_first, rows_second = _per_filing(truth, first), _per_filing(truth, second)
    filings = len(truth)
    weights = _sample_weights(filings, samples, seed)
    results = {}
    values = [_headline(r.sum(axis=0, keepdims=True), filings) for r in (rows_first, rows_second)]
    sampled = [_headline(weights @ r, filings) for r in (rows_first, rows_second)]
    for name in values[0]:
        results[name] = _interval(
            values[0][name] - values[1][name], sampled[0][name] - sampled[1][name]
        )
    return results

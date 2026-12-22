"""Metrics, intervals, thresholds, and matching predictions to filings."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from filing_nlp import schemas
from filing_nlp.eval.metrics import (
    bootstrap_intervals,
    calibration_errors,
    decide,
    paired_differences,
    score,
)
from filing_nlp.eval.rows import RowMismatchError, scored_rows
from filing_nlp.eval.thresholds import tune_from_corpus, tune_thresholds

KEYS = schemas.label_keys()


def _matrix(rows: list[list[int]]) -> np.ndarray:
    return np.array(rows, dtype=bool)


def _random_case(seed: int, filings: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Truth and predictions where some labels are missing from one side or from both."""
    rng = np.random.default_rng(seed)
    rates = rng.uniform(0.05, 0.6, size=len(KEYS))
    truth = rng.random((filings, len(KEYS))) < rates
    flips = rng.random(truth.shape) < 0.2
    predicted = truth ^ flips
    truth[:, 0] = False  # predicted but never true
    predicted[:, 1] = False  # true but never predicted
    truth[:, 2] = predicted[:, 2] = False  # neither
    return truth, predicted


# Metrics


@pytest.mark.parametrize("seed", range(20))
def test_macro_f1_matches_sklearn_reference(seed: int) -> None:
    truth, predicted = _random_case(seed)
    ours = score(truth, predicted, KEYS)

    assert ours.macro_f1 == pytest.approx(
        f1_score(truth, predicted, average="macro", zero_division=0)
    )
    assert ours.micro_f1 == pytest.approx(
        f1_score(truth, predicted, average="micro", zero_division=0)
    )
    assert ours.micro_precision == pytest.approx(
        precision_score(truth, predicted, average="micro", zero_division=0)
    )
    assert ours.micro_recall == pytest.approx(
        recall_score(truth, predicted, average="micro", zero_division=0)
    )
    assert ours.subset_accuracy == pytest.approx(accuracy_score(truth, predicted))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, average=None, zero_division=0
    )
    for i, key in enumerate(KEYS):
        label = ours.per_label[key]
        assert (label.precision, label.recall, label.f1) == pytest.approx(
            (precision[i], recall[i], f1[i])
        )
        assert label.support == support[i]


def test_scores_worked_out_by_hand() -> None:
    # Label:        a  b  c          a  b  c
    truth = _matrix([[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0]])
    predicted = _matrix([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 1, 0]])
    # a: tp 1, fp 1, fn 1 -> F1 = 2*1 / (2*1 + 1 + 1) = 1/2
    # b: tp 2, fp 1, fn 0 -> F1 = 2*2 / (2*2 + 1 + 0) = 4/5
    # c: no positives and no predictions -> F1 = 0
    # macro F1 = (1/2 + 4/5 + 0) / 3 = 13/30
    # micro: tp 3, fp 2, fn 1 -> P = 3/5, R = 3/4, F1 = 6 / (6 + 2 + 1) = 2/3
    # subset accuracy: only the first filing is exactly right -> 1/4
    result = score(truth, predicted, ["a", "b", "c"])

    assert result.macro_f1 == pytest.approx(13 / 30)
    assert result.micro_precision == pytest.approx(3 / 5)
    assert result.micro_recall == pytest.approx(3 / 4)
    assert result.micro_f1 == pytest.approx(2 / 3)
    assert result.subset_accuracy == pytest.approx(1 / 4)
    b = result.per_label["b"]
    assert (b.true_positives, b.false_positives, b.false_negatives, b.support) == (2, 1, 0, 2)
    assert result.filings == 4


def test_score_refuses_empty_or_mismatched_input() -> None:
    with pytest.raises(ValueError, match="no filings"):
        score(np.zeros((0, 2), dtype=bool), np.zeros((0, 2), dtype=bool), ["a", "b"])
    with pytest.raises(ValueError, match="shape"):
        score(_matrix([[1, 0]]), _matrix([[1, 0], [0, 1]]), ["a", "b"])
    with pytest.raises(ValueError, match="shape"):
        score(_matrix([[1, 0]]), _matrix([[1, 0]]), ["a", "b", "c"])


def test_a_probability_at_the_threshold_counts_as_yes() -> None:
    probs = np.array([[0.3, 0.7], [0.29, 0.71]])
    decided = decide(probs, {"a": 0.3, "b": 0.71}, ["a", "b"], np.array([False, False]))
    assert decided.tolist() == [[True, False], [False, True]]


def test_an_abstention_predicts_nothing_and_still_counts() -> None:
    truth = _matrix([[1, 0], [1, 0]])
    probs = np.array([[0.9, 0.0], [0.0, 0.0]])
    abstained = np.array([False, True])
    # A threshold of 0 would otherwise turn an abstention into a yes for every label.
    decided = decide(probs, {"a": 0.0, "b": 0.5}, ["a", "b"], abstained)

    assert decided.tolist() == [[True, False], [False, False]]
    result = score(truth, decided, ["a", "b"])
    assert result.per_label["a"].recall == pytest.approx(0.5)
    assert result.filings == 2


# Calibration


def test_calibration_error_worked_out_by_hand() -> None:
    # Bins are 1/15 wide. 0.90 and 0.92 share bin 13 (0.867 to 0.933); 0.1 is in bin 1.
    probs = np.array([[0.90], [0.92], [0.10], [0.10]])
    truth = _matrix([[1], [0], [0], [0]])
    # bin 13: mean 0.91, half are positive -> gap 0.41, weight 2/4
    # bin 1:  mean 0.10, none are positive -> gap 0.10, weight 2/4
    # 0.205 + 0.05 = 0.255
    assert calibration_errors(probs, truth, ["a"])["a"] == pytest.approx(0.255)


def test_calibration_error_covers_both_ends_of_the_range() -> None:
    probs = np.array([[0.0], [1.0]])
    assert calibration_errors(probs, _matrix([[0], [1]]), ["a"])["a"] == pytest.approx(0.0)
    assert calibration_errors(probs, _matrix([[1], [0]]), ["a"])["a"] == pytest.approx(1.0)


# Intervals


def test_bootstrap_is_the_same_for_the_same_seed() -> None:
    truth, predicted = _random_case(1)
    first = bootstrap_intervals(truth, predicted, seed=7)
    assert bootstrap_intervals(truth, predicted, seed=7) == first
    assert bootstrap_intervals(truth, predicted, seed=8) != first


def test_bootstrap_scores_whole_filings_drawn_with_replacement() -> None:
    """The fast version gives what drawing rows and asking scikit-learn gives."""
    truth, predicted = _random_case(2, filings=40)
    rng = np.random.default_rng(5)
    macro, micro, subset = [], [], []
    for _ in range(200):
        rows = rng.integers(0, len(truth), size=len(truth))
        macro.append(f1_score(truth[rows], predicted[rows], average="macro", zero_division=0))
        micro.append(f1_score(truth[rows], predicted[rows], average="micro", zero_division=0))
        subset.append(accuracy_score(truth[rows], predicted[rows]))

    result = bootstrap_intervals(truth, predicted, samples=200, seed=5)
    for name, values in (("macro_f1", macro), ("micro_f1", micro), ("subset_accuracy", subset)):
        low, high = np.percentile(values, [2.5, 97.5])
        assert (result[name].low, result[name].high) == pytest.approx((low, high))


def test_interval_holds_the_score_and_narrows_with_more_filings() -> None:
    truth, predicted = _random_case(3)
    small = bootstrap_intervals(truth, predicted)["micro_f1"]
    large = bootstrap_intervals(np.tile(truth, (16, 1)), np.tile(predicted, (16, 1)))["micro_f1"]
    assert small.low < small.value < small.high
    assert large.value == pytest.approx(small.value)
    assert (large.high - large.low) < (small.high - small.low) / 2


def test_paired_difference_of_a_model_with_itself_is_exactly_zero() -> None:
    truth, predicted = _random_case(4)
    for gap in paired_differences(truth, predicted, predicted).values():
        assert (gap.value, gap.low, gap.high) == (0.0, 0.0, 0.0)
        assert not gap.excludes_zero


def test_paired_difference_separates_a_clear_win_from_a_tie() -> None:
    rng = np.random.default_rng(0)
    truth = rng.random((400, 4)) < 0.4
    good = truth ^ (rng.random(truth.shape) < 0.05)
    bad = truth ^ (rng.random(truth.shape) < 0.35)
    also_good = truth ^ (rng.random(truth.shape) < 0.05)

    win = paired_differences(truth, good, bad)["macro_f1"]
    assert win.low > 0 and win.excludes_zero
    loss = paired_differences(truth, bad, good)["macro_f1"]
    assert loss.high < 0 and loss.excludes_zero
    assert loss.value == pytest.approx(-win.value)
    tie = paired_differences(truth, good, also_good)["macro_f1"]
    assert tie.low < 0 < tie.high and not tie.excludes_zero


def test_paired_difference_uses_the_same_filings_for_both_models() -> None:
    """Two models that differ on one filing in 400 differ by little in every sample."""
    truth, predicted = _random_case(6, filings=400)
    other = predicted.copy()
    other[0] = ~other[0]
    gap = paired_differences(truth, predicted, other)["micro_f1"]
    alone = bootstrap_intervals(truth, predicted)["micro_f1"]
    assert (gap.high - gap.low) < (alone.high - alone.low) / 2


# Thresholds


def test_thresholds_tuned_on_validation_only(
    corpus_df: pl.DataFrame, predictions_df: pl.DataFrame
) -> None:
    rng = np.random.default_rng(0)
    noisy = predictions_df.with_columns(
        pl.Series(name, rng.random(predictions_df.height)) for name in schemas.prob_columns()
    )
    before = tune_from_corpus(corpus_df, noisy)

    everything_else = pl.Series([KEYS[1:]] * corpus_df.height)
    is_test = pl.col("split") == "test"
    changed = corpus_df.with_columns(
        pl.when(is_test).then(everything_else).otherwise(pl.col("labels")).alias("labels")
    )
    assert (
        changed.filter(is_test)["labels"].to_list() != corpus_df.filter(is_test)["labels"].to_list()
    )
    assert tune_from_corpus(changed, noisy) == before

    # The same change to validation does move them, so the check above can fail.
    is_validation = pl.col("split") == "validation"
    moved = corpus_df.with_columns(
        pl.when(is_validation).then(everything_else).otherwise(pl.col("labels")).alias("labels")
    )
    assert tune_from_corpus(moved, noisy) != before


@pytest.mark.parametrize("other", ["train", "test", "val", ""])
def test_tuning_refuses_any_split_but_validation(other: str) -> None:
    probs = np.full((3, len(KEYS)), 0.5)
    truth = np.zeros((3, len(KEYS)), dtype=bool)
    with pytest.raises(ValueError, match="validation"):
        tune_thresholds(probs, truth, ["validation", other, "validation"])
    with pytest.raises(ValueError, match="validation"):
        tune_thresholds(probs, truth, [other] * 3)


def test_tuning_needs_the_split_of_every_row() -> None:
    probs = np.full((3, len(KEYS)), 0.5)
    truth = np.zeros((3, len(KEYS)), dtype=bool)
    with pytest.raises(ValueError, match="one split per filing"):
        tune_thresholds(probs, truth, ["validation"])
    with pytest.raises(TypeError, match="one split per filing"):
        tune_thresholds(probs, truth, "validation")
    with pytest.raises(ValueError, match="no filings"):
        tune_thresholds(probs[:0], truth[:0], [])


def test_tuning_refuses_values_that_are_not_probabilities() -> None:
    truth = np.zeros((2, len(KEYS)), dtype=bool)
    for bad in (np.nan, -0.1, 1.1):
        probs = np.full((2, len(KEYS)), 0.5)
        probs[1, 3] = bad
        with pytest.raises(ValueError, match="between 0 and 1"):
            tune_thresholds(probs, truth, ["validation"] * 2)


def _tune_one(probabilities: list[float], positives: list[int], dtype: type = np.float64) -> float:
    """Tune the first label, with nothing to learn for the others."""
    probs = np.zeros((len(probabilities), len(KEYS)), dtype=dtype)
    probs[:, 0] = probabilities
    truth = np.zeros(probs.shape, dtype=bool)
    truth[:, 0] = positives
    return tune_thresholds(probs, truth, ["validation"] * len(probs))[KEYS[0]]


def test_threshold_lies_midway_between_the_filings_it_separates() -> None:
    assert _tune_one([0.1, 0.2, 0.6, 0.8], [0, 0, 1, 1]) == pytest.approx(0.4)


def _f1(truth: np.ndarray, predicted: np.ndarray) -> float:
    hits = int((truth & predicted).sum())
    marked = int(truth.sum()) + int(predicted.sum())
    return 2 * hits / marked if marked else 0.0


def test_threshold_gives_the_best_f1_of_every_possible_cut() -> None:
    rng = np.random.default_rng(3)
    for _ in range(25):
        probs = np.round(rng.random((40, len(KEYS))), 2)  # rounding makes ties
        truth = rng.random(probs.shape) < 0.3
        tuned = tune_thresholds(probs, truth, ["validation"] * len(probs))
        for i, key in enumerate(KEYS):
            cuts = np.unique(probs[:, i])
            best = max(_f1(truth[:, i], probs[:, i] >= cut) for cut in cuts)
            assert _f1(truth[:, i], probs[:, i] >= tuned[key]) == pytest.approx(best)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_threshold_separates_neighbouring_values(dtype: type) -> None:
    # Halfway between two neighbours rounds to one of them, sometimes the lower one.
    low = dtype(0.3)
    for _ in range(4):
        high = np.nextafter(low, dtype(1))
        threshold = _tune_one([float(low), float(high)], [0, 1], dtype=dtype)
        assert float(low) < threshold <= float(high)
        low = high


def test_a_label_without_positives_keeps_the_default() -> None:
    assert _tune_one([0.1, 0.9], [0, 0]) == 0.5


def test_equally_good_thresholds_go_to_the_one_nearest_half() -> None:
    # Cuts at 0.15 and 0.55 both give F1 = 2/3: tp 2 fp 2, or tp 1 fp 0 fn 1.
    assert _tune_one([0.1, 0.2, 0.3, 0.4, 0.7], [0, 1, 0, 0, 1]) == pytest.approx(0.55)


def test_tuned_thresholds_can_be_saved(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    probs = rng.random((30, len(KEYS)))
    tuned = tune_thresholds(probs, probs > 0.4, ["validation"] * 30)
    path = tmp_path / "x.thresholds.json"
    schemas.write_thresholds(tuned, path)
    assert schemas.read_thresholds(path) == tuned
    assert list(tuned) == KEYS


# Matching predictions to filings


def test_rows_line_up_by_accession_not_by_position(
    corpus_df: pl.DataFrame, predictions_df: pl.DataFrame
) -> None:
    straight = scored_rows(corpus_df, predictions_df, "test")
    shuffled = scored_rows(
        corpus_df, predictions_df.sample(fraction=1, shuffle=True, seed=1), "test"
    )
    np.testing.assert_array_equal(straight.probs, shuffled.probs)
    np.testing.assert_array_equal(straight.abstained, shuffled.abstained)

    test = corpus_df.filter(pl.col("split") == "test")
    assert straight.accessions == test["accession"].to_list()
    assert straight.heldout_company.tolist() == test["heldout_company"].to_list()
    for labels, row in zip(test["labels"].to_list(), straight.truth, strict=True):
        assert [key for key, yes in zip(KEYS, row, strict=True) if yes] == labels


def test_missing_and_extra_predictions_are_refused(
    corpus_df: pl.DataFrame, predictions_df: pl.DataFrame
) -> None:
    first = corpus_df.filter(pl.col("split") == "test")["accession"][0]
    without_first = pl.col("accession") != first
    with pytest.raises(RowMismatchError, match=f"1 filing.* no prediction.*{first}"):
        scored_rows(corpus_df, predictions_df.filter(without_first), "test")
    with pytest.raises(RowMismatchError, match=f"1 prediction.* not in the corpus.*{first}"):
        scored_rows(corpus_df.filter(without_first), predictions_df, "test")
    # A filing the predictions file puts in another split counts as missing.
    moved = predictions_df.with_columns(
        pl.when(~without_first).then(pl.lit("validation")).otherwise(pl.col("split")).alias("split")
    )
    with pytest.raises(RowMismatchError, match=first):
        scored_rows(corpus_df, moved, "test")
    with pytest.raises(RowMismatchError, match=first):
        tune_from_corpus(corpus_df, moved)


def test_an_empty_or_unknown_split_is_refused(
    corpus_df: pl.DataFrame, predictions_df: pl.DataFrame
) -> None:
    only_test = pl.col("split") == "test"
    with pytest.raises(RowMismatchError, match="no validation filings"):
        scored_rows(corpus_df.filter(only_test), predictions_df.filter(only_test), "validation")
    with pytest.raises(ValueError, match="split"):
        scored_rows(corpus_df, predictions_df, "tset")

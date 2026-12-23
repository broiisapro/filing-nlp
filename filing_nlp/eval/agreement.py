"""Scores for models that give each document exactly one label, against labels given by hand.

Documents are counted in a table with a row for each label given by hand and a column for each
label the model gave, plus a last column for documents it gave no answer for. Those stay in,
and count as wrong. Every score comes from that table.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from filing_nlp.eval.metrics import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    FloatArray,
    Interval,
    LabelScore,
    interval,
    ratio,
    sample_weights,
)

NO_ANSWER = "no answer"


@dataclass(frozen=True)
class Agreement:
    documents: int
    accuracy: Interval
    macro_f1: Interval
    # None if both sides gave every document the same one label: there is no agreement
    # beyond chance to measure.
    kappa: Interval | None
    per_label: dict[str, LabelScore]
    table: dict[str, dict[str, int]]


def _cells(
    by_hand: Sequence[str], answers: Sequence[str | None], labels: Sequence[str]
) -> NDArray[np.int64]:
    """For each document, its cell in the table, counted along the rows."""
    if len(by_hand) != len(answers):
        raise ValueError(f"{len(by_hand)} labels and {len(answers)} answers")
    if not by_hand:
        raise ValueError("no documents to score")
    column: dict[str | None, int] = {label: i for i, label in enumerate(labels)}
    unknown = {*by_hand, *answers} - {*labels, None}
    if unknown or None in by_hand:
        raise ValueError(f"not labels: {sorted(map(str, unknown)) or 'no label'}")
    column[None] = len(labels)
    width = len(labels) + 1
    pairs = zip(by_hand, answers, strict=True)
    return np.array([column[hand] * width + column[answer] for hand, answer in pairs])


def _headline(tables: FloatArray) -> dict[str, FloatArray]:
    """Scores for each table. Kappa is NaN where chance alone gives full agreement."""
    size = tables.shape[1]
    right = np.diagonal(tables, axis1=1, axis2=2)
    hand, answered = tables.sum(axis=2), tables.sum(axis=1)
    total = hand.sum(axis=1)
    # Nobody gives "no answer" by hand, so it adds nothing here and only lowers agreement.
    chance = (hand * answered[:, :size]).sum(axis=1) / total**2
    accuracy = right.sum(axis=1) / total
    with np.errstate(invalid="ignore", divide="ignore"):
        kappa = np.where(chance < 1, (accuracy - chance) / (1 - chance), np.nan)
    f1 = ratio(2 * right, hand + answered[:, :size])
    return {"accuracy": accuracy, "macro_f1": f1.mean(axis=1), "kappa": kappa}


def _with_interval(value: FloatArray, sampled: FloatArray) -> Interval | None:
    defined = sampled[~np.isnan(sampled)]
    return None if np.isnan(value[0]) or not len(defined) else interval(value, defined)


def agreement(
    by_hand: Sequence[str],
    answers: Sequence[str | None],
    labels: Sequence[str],
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Agreement:
    """Accuracy, macro F1 and Cohen's kappa, with intervals from resampling documents."""
    size = len(labels)
    cells = _cells(by_hand, answers, labels)
    rows = np.zeros((len(cells), size * (size + 1)), dtype=np.float64)
    rows[np.arange(len(cells)), cells] = 1
    table = rows.sum(axis=0).reshape(1, size, size + 1)
    drawn = (sample_weights(len(cells), samples, seed) @ rows).reshape(samples, size, size + 1)
    value, sampled = _headline(table), _headline(drawn)

    counts = table[0].astype(int)
    per_label = {}
    for i, label in enumerate(labels):
        tp = int(counts[i, i])
        fp, fn = int(counts[:, i].sum()) - tp, int(counts[i].sum()) - tp
        per_label[label] = LabelScore(
            precision=tp / (tp + fp) if tp + fp else 0.0,
            recall=tp / (tp + fn) if tp + fn else 0.0,
            f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
            support=tp + fn,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
        )
    columns = (*labels, NO_ANSWER)
    return Agreement(
        documents=len(cells),
        accuracy=interval(value["accuracy"], sampled["accuracy"]),
        macro_f1=interval(value["macro_f1"], sampled["macro_f1"]),
        kappa=_with_interval(value["kappa"], sampled["kappa"]),
        per_label=per_label,
        table={
            label: dict(zip(columns, counts[i].tolist(), strict=True))
            for i, label in enumerate(labels)
        },
    )

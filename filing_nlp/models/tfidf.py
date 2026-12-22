"""The TF-IDF baseline: words and word pairs, with one logistic regression per label.

The vocabulary, the word weights and the regressions come from train filings only, and
the thresholds from validation filings only.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import sklearn
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from filing_nlp import schemas
from filing_nlp.eval.rows import label_matrix
from filing_nlp.eval.thresholds import TUNING_SPLIT, tune_thresholds

VECTORIZER = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 200_000,
    "sublinear_tf": True,
}
# Nothing here is random, so the same corpus always gives the same model.
REGRESSION = {"alpha": 1.0, "class_weight": "balanced", "solver": "lbfgs", "max_iter": 1000}


class TfidfBaseline:
    """A `Predictor`. Make one with `fit`."""

    def __init__(self, first_chars: int | None, version: str) -> None:
        self.name = "tfidf" if first_chars is None else f"tfidf-first-{first_chars}"
        self.version = version
        self.labels = schemas.label_keys()
        self.thresholds: dict[str, float] = {}
        self._first_chars = first_chars
        self._vectorizer = TfidfVectorizer(**VECTORIZER)
        # A label that no train filing has, or that all have, gets a fixed probability.
        self._per_label: list[LogisticRegression | float] = []

    @property
    def vocabulary(self) -> set[str]:
        return set(self._vectorizer.vocabulary_)

    def _cut(self, texts: list[str]) -> list[str]:
        return [text[: self._first_chars] for text in texts]

    def _learn(self, texts: list[str], truth: NDArray[np.bool_]) -> None:
        features = self._vectorizer.fit_transform(self._cut(texts))
        for column in truth.T:
            if column.all() or not column.any():
                self._per_label.append(float(column[0]))
            else:
                model = LogisticRegression(**REGRESSION)
                self._per_label.append(model.fit(features, column))

    def probabilities(self, texts: list[str]) -> NDArray[np.float64]:
        """One row per text and one column per label, in the order of labels.yaml."""
        probs = np.zeros((len(texts), len(self.labels)), dtype=np.float64)
        if texts:
            features = self._vectorizer.transform(self._cut(texts))
            for i, model in enumerate(self._per_label):
                if isinstance(model, float):
                    probs[:, i] = model
                else:
                    probs[:, i] = model.predict_proba(features)[:, 1]
        return probs

    def predict(self, texts: list[str]) -> list[dict[str, float]]:
        rows = self.probabilities(texts).tolist()
        return [dict(zip(self.labels, row, strict=True)) for row in rows]

    def predict_corpus(self, corpus: pl.DataFrame) -> pl.DataFrame:
        """The shared predictions table, for every filing of every split."""
        probs = self.probabilities(corpus["text"].to_list())
        return corpus.select(
            "accession",
            pl.lit(self.name).alias("model"),
            pl.lit(self.version).alias("model_version"),
            "split",
            pl.lit(False).alias("abstained"),
            *(pl.Series(name, probs[:, i]) for i, name in enumerate(schemas.prob_columns())),
        )


def _version(learned_from: pl.DataFrame, first_chars: int | None) -> str:
    """Names the settings and the filings that decided the model, not the test filings."""
    digest = hashlib.sha256()
    settings = [VECTORIZER, REGRESSION, first_chars, sklearn.__version__]
    digest.update(json.dumps(settings, sort_keys=True).encode())
    for row in learned_from.select("accession", "split", "labels", "text").iter_rows():
        digest.update(json.dumps(row).encode())
    return "tfidf-" + digest.hexdigest()[:12]


def fit(corpus: pl.DataFrame, first_chars: int | None = None) -> TfidfBaseline:
    """Train on the train filings and tune thresholds on the validation filings.

    With `first_chars`, only the start of each text is used, in training and prediction.
    A model that does nearly as well on so little text points to leaked labels.
    """
    if first_chars is not None and first_chars < 1:
        raise ValueError(f"first_chars must be positive, got {first_chars}")
    schemas.validate_corpus(corpus)
    train = corpus.filter(pl.col("split") == "train")
    validation = corpus.filter(pl.col("split") == TUNING_SPLIT)
    for name, filings in (("train", train), (TUNING_SPLIT, validation)):
        if filings.height == 0:
            raise ValueError(f"the corpus has no {name} filings")

    version = _version(pl.concat([train, validation]), first_chars)
    model = TfidfBaseline(first_chars, version)
    model._learn(train["text"].to_list(), label_matrix(train["labels"].to_list()))
    model.thresholds = tune_thresholds(
        model.probabilities(validation["text"].to_list()),
        label_matrix(validation["labels"].to_list()),
        validation["split"],
    )
    return model


def run_baseline(
    corpus: pl.DataFrame, out: Path | str, first_chars: int | None = None
) -> pl.DataFrame:
    """Train, predict every split, and write the predictions with the thresholds beside them."""
    model = fit(corpus, first_chars=first_chars)
    predictions = model.predict_corpus(corpus)
    schemas.write_predictions(predictions, out)
    schemas.write_thresholds(model.thresholds, schemas.thresholds_path(out))
    return predictions

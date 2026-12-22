"""Get what a model said about the filings of a split, ready to be scored."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from filing_nlp import schemas
from filing_nlp.eval.metrics import decide
from filing_nlp.eval.rows import ScoredRows, scored_rows

# `tfidf`, or `tfidf-first-200` for the same baseline on the first 200 characters of each text.
_BASELINE = re.compile(r"tfidf(?:-first-([0-9]+))?")
YES_OR_NO_THRESHOLD = 0.5


class CandidateError(ValueError):
    """A model's files cannot be used."""


@dataclass(frozen=True)
class Candidate:
    name: str
    version: str
    thresholds: dict[str, float]
    yes_or_no: bool  # answers 0 or 1, so it has no probabilities to calibrate
    rows: ScoredRows

    @property
    def decided(self) -> NDArray[np.bool_]:
        """The labels it gives each filing."""
        keys = schemas.label_keys()
        return decide(self.rows.probs, self.thresholds, keys, self.rows.abstained)


def first_chars(name: str) -> int | None:
    """How much of each text a model name says it reads, or None for all of it."""
    match = _BASELINE.fullmatch(name)
    return int(match[1]) if match and match[1] else None


def predictions_path(folder: Path | str, name: str) -> Path:
    return Path(folder) / f"{name}.parquet"


def load_candidate(
    name: str, corpus: pl.DataFrame, folder: Path | str, split: str
) -> Candidate | None:
    """None if the model has no predictions file yet.

    The TF-IDF baseline is always trained again on this corpus, which takes little time and
    means its file can't be left over from another one.
    """
    path = predictions_path(folder, name)
    if _BASELINE.fullmatch(name):
        # Imported here because scikit-learn is slow to load and the other models don't need it.
        from filing_nlp.models.tfidf import run_baseline

        predictions = run_baseline(corpus, path, first_chars=first_chars(name))
    elif path.is_file():
        predictions = schemas.read_predictions(path)
    else:
        return None

    written_as = predictions["model"][0]
    if written_as != name:
        raise CandidateError(f"{path} holds predictions of {written_as!r}, not of {name!r}")
    try:
        rows = scored_rows(corpus, predictions, split)
    except ValueError as error:
        raise CandidateError(f"{name}: {error}") from error
    yes_or_no = bool(np.isin(rows.probs, (0.0, 1.0)).all())
    thresholds_path = schemas.thresholds_path(path)
    if thresholds_path.is_file():
        thresholds = schemas.read_thresholds(thresholds_path)
    elif yes_or_no:
        thresholds = dict.fromkeys(schemas.label_keys(), YES_OR_NO_THRESHOLD)
    else:
        raise CandidateError(f"{name}: it gives probabilities, so {thresholds_path} is needed")
    return Candidate(
        name=name,
        version=predictions["model_version"][0],
        thresholds=thresholds,
        yes_or_no=yes_or_no,
        rows=rows,
    )

"""Classify pasted texts or filings named by accession number, without a server.

    classifier = open_classifier("stub")
    [result] = classifier.classify_texts(["Sales rose."])
    [result] = classifier.classify_accessions(["0000320193-25-000007"])

Texts are cleaned exactly as the corpus is, because that is what the model learned from. A
request that cannot be answered raises a `RequestError`, whose message can be shown as it is.
"""

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from filing_nlp.corpus.clean import clean_html, clean_text, decode_html
from filing_nlp.interfaces import Predictor
from filing_nlp.serve.errors import BadInput, TooLarge
from filing_nlp.serve.filings import FilingStore
from filing_nlp.serve.model import open_predictor

MAX_ITEMS = 32
# An int8 model's memory grows steeply with the number of filings it holds at once: a server
# for one peaked at 6.6 GB with 32 and at 2.1 GB with 8. It gets a request in groups of this
# size. Its answer for a filing moves a little with the filings beside it, so the group is as
# large as fits a 2.7 GB host: on 200 validation filings, groups of 8 changed nothing.
INT8_GROUP = 8
# Far longer than the text of an 8-K, and short enough that cleaning a text made to be slow to
# clean still ends.
MAX_TEXT_CHARS = 50_000
DATA = "data"  # where `filing-nlp fetch` writes by default


@dataclass(frozen=True)
class Result:
    accession: str | None
    """None for a pasted text."""
    probabilities: dict[str, float] | None
    """One per label, or None if cleaning left nothing to classify."""
    labels: list[str]
    """Those whose probability is at or above their threshold."""
    text: str
    """What the model was given."""


def group_size(predictor: Predictor, most: int) -> int:
    """How many of `most` texts the model is given at a time."""
    return min(most, INT8_GROUP) if predictor.version.startswith("ft-onnx-") else most


def predict_in_groups(predictor: Predictor, texts: list[str], size: int) -> list[dict[str, float]]:
    """`predict` over the texts, `size` of them at a time."""
    return [
        row
        for start in range(0, len(texts), size)
        for row in predictor.predict(texts[start : start + size])
    ]


class Classifier:
    def __init__(
        self, predictor: Predictor, filings: FilingStore, *, max_items: int = MAX_ITEMS
    ) -> None:
        self.version = predictor.version
        self.labels = predictor.labels
        self.thresholds = predictor.thresholds
        self.data = filings.data
        self._predictor = predictor
        self._filings = filings
        self._max_items = max_items
        self._group = group_size(predictor, max_items)
        self._lock = threading.Lock()  # A model and its tokenizer take one caller at a time.

    def classify_texts(self, texts: list[str]) -> list[Result]:
        self._check_count("texts", texts)
        for number, text in enumerate(texts):
            if len(text) > MAX_TEXT_CHARS:
                raise TooLarge(
                    f"texts.{number} has {len(text)} characters; the most is {MAX_TEXT_CHARS}"
                )
            try:
                text.encode("utf-8")
            except UnicodeEncodeError:
                raise BadInput(f"texts.{number} holds half of a character pair") from None
        return self._classify([None] * len(texts), [clean_text(text) for text in texts])

    def classify_accessions(self, accessions: list[str]) -> list[Result]:
        self._check_count("accessions", accessions)
        documents = self._filings.documents(accessions)
        return self._classify(accessions, [clean_html(decode_html(page)) for page in documents])

    def close(self) -> None:
        self._filings.close()

    def _check_count(self, kind: str, items: Sequence[str]) -> None:
        if not 1 <= len(items) <= self._max_items:
            raise BadInput(f"send 1 to {self._max_items} {kind}, not {len(items)}")

    def _classify(self, accessions: Sequence[str | None], texts: list[str]) -> list[Result]:
        # Cleaning can leave nothing, for a filing that only lists exhibits. The model would
        # still give numbers for an empty text, and they would mean nothing.
        full = [text for text in texts if text]
        with self._lock:
            answers = iter(predict_in_groups(self._predictor, full, self._group))
        results = []
        for accession, text in zip(accessions, texts, strict=True):
            probabilities = next(answers) if text else None
            labels = [
                key
                for key in self.labels
                if probabilities is not None and probabilities[key] >= self.thresholds[key]
            ]
            results.append(Result(accession, probabilities, labels, text))
        return results


def open_classifier(
    model: str,
    *,
    data: Path | str | None = None,
    device: str | None = None,
    max_items: int = MAX_ITEMS,
) -> Classifier:
    """Load `stub` or a saved model folder, once. Raises `ModelUnavailable` if it cannot be.

    `data` holds filings asked for by accession number. Those not in it are downloaded, which
    needs SEC_USER_AGENT.
    """
    predictor = open_predictor(model, device)
    return Classifier(predictor, FilingStore(Path(data or DATA)), max_items=max_items)

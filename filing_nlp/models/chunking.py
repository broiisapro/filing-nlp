"""Read a long filing in overlapping windows, so that its middle counts too.

Each label gets its highest probability in any window. That raises probabilities on long
filings, so thresholds tuned for the head-and-tail way do not fit: tune them again.
"""

from typing import Any, Protocol

import numpy as np

OVERLAP_TOKENS = 128


class TokenModel(Protocol):
    """A model that takes token ids, whatever library runs it."""

    name: str
    version: str
    labels: list[str]
    thresholds: dict[str, float]
    tokenizer: Any
    max_tokens: int

    def probabilities(self, rows: list[list[int]]) -> np.ndarray: ...


def windows(tokenizer: Any, text: str, max_tokens: int, overlap: int) -> list[list[int]]:
    """Token ids with special tokens, one row per window. The last window ends with the text."""
    room = max_tokens - tokenizer.num_special_tokens_to_add()
    if not 0 <= overlap < room:
        raise ValueError(f"overlap must be between 0 and {room - 1}, got {overlap}")
    ids = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
    last = max(0, len(ids) - room)
    starts = [*range(0, last, room - overlap), last]
    return [
        [tokenizer.cls_token_id, *ids[start : start + room], tokenizer.sep_token_id]
        for start in starts
    ]


class ChunkedPredictor:
    """The same model, shown every part of a long text. Short texts get the same answer."""

    def __init__(self, model: TokenModel) -> None:
        self._model = model
        self.name = f"{model.name}-chunk"
        self.version = f"{model.version}-chunk"
        self.labels = model.labels
        self.thresholds = model.thresholds

    def predict(self, texts: list[str]) -> list[dict[str, float]]:
        if not texts:
            return []
        model = self._model
        per_text = [windows(model.tokenizer, t, model.max_tokens, OVERLAP_TOKENS) for t in texts]
        probs = model.probabilities([row for rows in per_text for row in rows])
        first = np.cumsum([0] + [len(rows) for rows in per_text[:-1]])
        highest = np.maximum.reduceat(probs, first, axis=0)
        return [dict(zip(self.labels, row, strict=True)) for row in highest.tolist()]

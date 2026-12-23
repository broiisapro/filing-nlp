"""Turn passages and questions into vectors with a small model that runs on this computer.

Texts that mean something similar get vectors that point the same way.
"""

from typing import Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from transformers import AutoModel, AutoTokenizer

from filing_nlp.models.predict import resolve_device

# 133 MB, MIT licence, downloaded once. The commit is fixed: vectors of two versions can't be
# compared, and a model that changes would silently break every index.
MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
DIMENSION = 384
LONGEST_INPUT = 512
# The model was trained with this in front of questions, and with nothing in front of passages.
QUESTION = "Represent this sentence for searching relevant passages: "
BATCH = 64

Vectors = NDArray[np.float32]


class Embedder(Protocol):
    """Vectors have length 1, one row for each text."""

    name: str
    revision: str
    dimension: int

    def passages(self, texts: list[str]) -> Vectors: ...

    def question(self, text: str) -> Vectors: ...


class LocalEmbedder:
    name = MODEL
    revision = REVISION
    dimension = DIMENSION

    def __init__(self, device: str | None = None) -> None:
        self._device = resolve_device(device)
        self._tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        model = AutoModel.from_pretrained(
            MODEL, revision=REVISION, use_safetensors=True, dtype=torch.float32
        )
        self._model = model.to(self._device).eval()

    def passages(self, texts: list[str]) -> Vectors:
        # Texts of similar length go together, so little is spent on padding.
        order = sorted(range(len(texts)), key=lambda n: len(texts[n]))
        found = np.zeros((len(texts), DIMENSION), dtype=np.float32)
        for start in range(0, len(order), BATCH):
            places = order[start : start + BATCH]
            found[places] = self._embed([texts[place] for place in places])
        return found

    def question(self, text: str) -> Vectors:
        vector: Vectors = self._embed([QUESTION + text])[0]
        return vector

    @torch.inference_mode()
    def _embed(self, texts: list[str]) -> Vectors:
        inputs = self._tokenizer(
            texts, padding=True, truncation=True, max_length=LONGEST_INPUT, return_tensors="pt"
        ).to(self._device)
        first = self._model(**inputs).last_hidden_state[:, 0]
        vectors: Vectors = torch.nn.functional.normalize(first, dim=1).cpu().numpy()
        return vectors

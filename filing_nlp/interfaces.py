"""The interfaces between the parts that call a model and the parts that provide one."""

from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypedDict, runtime_checkable

from filing_nlp import schemas


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    model: str

    @classmethod
    def of_text(cls, text: str, model: str = "mock") -> "Completion":
        """A made-up reply for mocks and tests, with no token usage."""
        return cls(text=text, input_tokens=0, output_tokens=0, model=model)


@runtime_checkable
class LLMProvider(Protocol):
    def complete(
        self, messages: list[Message], response_format: dict[str, Any] | None = None
    ) -> Completion: ...


@runtime_checkable
class Predictor(Protocol):
    version: str
    labels: list[str]
    thresholds: dict[str, float]

    def predict(self, texts: list[str]) -> list[dict[str, float]]:
        """One {label key: probability} per text."""
        ...


class StubPredictor:
    """The same answer for every text: earnings results, and nothing else.

    For tests, and for serving with `--model stub`.
    """

    def __init__(self) -> None:
        self.version = "stub"
        self.labels = schemas.label_keys()
        self.thresholds = dict.fromkeys(self.labels, 0.5)

    def predict(self, texts: list[str]) -> list[dict[str, float]]:
        return [{key: 0.9 if key == "item_2_02" else 0.1 for key in self.labels} for _ in texts]

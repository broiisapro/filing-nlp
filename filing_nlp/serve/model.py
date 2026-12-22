"""Open the model that `serve` and `bench` were asked for."""

import importlib
from pathlib import Path

from filing_nlp.interfaces import Predictor, StubPredictor

STUB = "stub"


class ModelUnavailable(RuntimeError):
    """The model asked for cannot be loaded."""


def open_predictor(model: str, device: str | None) -> Predictor:
    """`stub`, or a saved model folder."""
    if model == STUB:
        return StubPredictor()
    if not Path(model).is_dir():
        raise ModelUnavailable(f"{model}: no such model folder (or use `{STUB}`)")
    try:
        loader = importlib.import_module("filing_nlp.models.predict").load_predictor
    except (ModuleNotFoundError, AttributeError):
        raise ModelUnavailable(f"{model}: loading saved models is not available yet") from None
    try:
        predictor: Predictor = loader(Path(model), device or "cpu")
    except (OSError, ValueError, RuntimeError) as error:
        raise ModelUnavailable(f"{model}: {error}") from error
    return predictor

"""Opening the model to serve: what is said when it cannot be done."""

import sys
from pathlib import Path

import pytest
from safetensors import SafetensorError

from filing_nlp import cli
from filing_nlp.models import predict
from filing_nlp.serve.model import ModelUnavailable, open_predictor


def failing_loader(error: Exception) -> object:
    def load(path: Path, device: str | None = None) -> None:
        raise error

    return load


def test_a_library_missing_at_import_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(sys.modules, "filing_nlp.models.predict")
    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` fail

    with pytest.raises(ModelUnavailable, match="'torch' is not installed"):
        open_predictor(str(tmp_path), "cpu")


def test_a_library_missing_while_loading_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = ModuleNotFoundError("No module named 'sentencepiece'", name="sentencepiece")
    monkeypatch.setattr(predict, "load_predictor", failing_loader(error))

    with pytest.raises(ModelUnavailable, match="'sentencepiece' is not installed"):
        open_predictor(str(tmp_path), "cpu")


def test_an_import_that_fails_for_another_reason_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = ImportError("this tokenizer requires the protobuf library")
    monkeypatch.setattr(predict, "load_predictor", failing_loader(error))

    with pytest.raises(ModelUnavailable, match="requires the protobuf library"):
        open_predictor(str(tmp_path), "cpu")


def test_damaged_weights_are_an_error_not_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = SafetensorError("Error while deserializing header: header too large")
    monkeypatch.setattr(predict, "load_predictor", failing_loader(error))

    with pytest.raises(ModelUnavailable, match=r"safetensors.*header too large"):
        open_predictor(str(tmp_path), "cpu")


def test_the_command_exits_1_and_names_the_library(
    tmp_path: Path,
    corpus_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    error = ModuleNotFoundError("No module named 'sentencepiece'", name="sentencepiece")
    monkeypatch.setattr(predict, "load_predictor", failing_loader(error))
    args = ["bench", "--model", str(tmp_path), "--corpus", str(corpus_path)]

    assert cli.main([*args, "--out", str(tmp_path)]) == 1
    assert "sentencepiece" in capsys.readouterr().err

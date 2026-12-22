import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest

from filing_nlp import interfaces, models, schemas


def test_stub_predictor_is_a_predictor_with_fixed_answers() -> None:
    stub = interfaces.StubPredictor()
    assert isinstance(stub, interfaces.Predictor)
    assert stub.version == "stub"
    assert stub.labels == schemas.label_keys()
    assert stub.thresholds == dict.fromkeys(stub.labels, 0.5)
    first, second = stub.predict(["one text", "another"])
    assert first == second
    assert list(first) == stub.labels
    assert [key for key, p in first.items() if p >= stub.thresholds[key]] == ["item_2_02"]
    assert stub.predict([]) == []


def test_stub_answers_are_separate_copies() -> None:
    first, second = interfaces.StubPredictor().predict(["a", "b"])
    first["other"] = 1.0
    assert second["other"] != 1.0


def test_completion_is_frozen_and_easy_to_fake() -> None:
    completion = interfaces.Completion.of_text("{}")
    assert completion == interfaces.Completion(
        text="{}", input_tokens=0, output_tokens=0, model="mock"
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        completion.text = "changed"  # type: ignore[misc]


def test_any_object_with_complete_is_a_provider() -> None:
    class Echo:
        def complete(
            self, messages: list[interfaces.Message], response_format: dict | None = None
        ) -> interfaces.Completion:
            return interfaces.Completion.of_text(messages[-1]["content"])

    provider = Echo()
    assert isinstance(provider, interfaces.LLMProvider)
    assert provider.complete([{"role": "user", "content": "hi"}]).text == "hi"


def test_importing_the_shared_modules_does_not_load_torch() -> None:
    code = (
        "import sys; import filing_nlp.interfaces, filing_nlp.models, filing_nlp.schemas; "
        "print(sorted({'torch', 'transformers'} & set(sys.modules)))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def training() -> dict[str, object]:
    return {
        "base_model": "example/encoder",
        "base_revision": "abc123",
        "seed": 1,
        "corpus_hash": "0" * 64,
        "device": "cpu",
        "seconds": 1.5,
        "peak_memory_bytes": None,
    }


def make_model_folder(folder: Path) -> Path:
    folder.mkdir(exist_ok=True)
    (folder / "config.json").write_text("{}")
    (folder / "model.safetensors").write_bytes(b"weights")
    (folder / "tokenizer_config.json").write_text("{}")
    (folder / "thresholds.json").write_text(json.dumps(dict.fromkeys(schemas.label_keys(), 0.5)))
    (folder / "labels.json").write_text(json.dumps(schemas.label_keys()))
    (folder / "training.json").write_text(json.dumps(training()))
    return folder


def test_a_complete_model_folder_is_accepted(tmp_path: Path) -> None:
    folder = make_model_folder(tmp_path / "model")
    models.validate_model_folder(folder)
    assert models.read_training_info(folder).seed == 1


def test_model_version_comes_from_the_weights(tmp_path: Path) -> None:
    folder = make_model_folder(tmp_path / "model")
    # SHA-256 of b"weights" starts with these twelve characters.
    assert models.model_version(folder) == "ft-9a129038d9a0"


def test_extra_training_details_are_kept(tmp_path: Path) -> None:
    folder = make_model_folder(tmp_path / "model")
    (folder / "training.json").write_text(json.dumps(training() | {"seconds_per_step": 0.2}))
    assert models.read_training_info(folder).model_extra == {"seconds_per_step": 0.2}


@pytest.mark.parametrize(
    "name",
    [
        "config.json",
        "model.safetensors",
        "tokenizer_config.json",
        "thresholds.json",
        "labels.json",
        "training.json",
    ],
)
def test_a_missing_model_file_is_refused(tmp_path: Path, name: str) -> None:
    folder = make_model_folder(tmp_path / "model")
    (folder / name).unlink()
    with pytest.raises(schemas.SchemaError, match=name):
        models.validate_model_folder(folder)


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("labels.json", ["other"], "labels.json"),
        ("thresholds.json", {"other": 0.5}, "missing"),
        ("training.json", {k: v for k, v in training().items() if k != "seed"}, "seed"),
        ("training.json", training() | {"seconds": -1}, "seconds"),
    ],
)
def test_a_bad_model_file_is_refused(
    tmp_path: Path, name: str, content: object, message: str
) -> None:
    folder = make_model_folder(tmp_path / "model")
    (folder / name).write_text(json.dumps(content))
    with pytest.raises(schemas.SchemaError, match=message):
        models.validate_model_folder(folder)

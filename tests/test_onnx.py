"""Exporting the tiny encoder to ONNX, and opening the result like any other model."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import polars as pl
import pytest

from filing_nlp import schemas
from filing_nlp.models import export_onnx, finetune, predict

TINY_MODEL = Path(__file__).parent / "fixtures" / "tiny_model"
LONG = "The company amended its credit agreement and borrowed more money. " * 200


@pytest.fixture(scope="module")
def model_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The tiny encoder with a trained head; made once, because an export takes seconds."""
    folder = tmp_path_factory.mktemp("onnx")
    keys = schemas.label_keys()
    corpus = pl.DataFrame(
        {
            "text": [f"Filing number {i} about topic {i % 12}." for i in range(48)],
            "labels": [[keys[i % 12]] for i in range(48)],
            "split": ["train"] * 24 + ["validation"] * 24,
        }
    )
    config = finetune.TrainConfig(
        base_model=str(TINY_MODEL), corpus="unused", out="unused", device="cpu", max_steps=3
    )
    finetune.train(config, corpus, "0" * 64, folder / "model")
    return folder / "model"


def export(model_folder: Path, name: str, int8: bool) -> Path:
    out = model_folder.parent / name
    if not out.exists():
        args = argparse.Namespace(model=str(model_folder), out=str(out), int8=int8, device=None)
        assert export_onnx.run(args) == 0
    return out


def test_float_export_equals_pytorch(model_folder: Path) -> None:
    out = export(model_folder, "float.onnx", int8=False)
    texts = ["Short.", LONG, "A director resigned today.", "Net revenue rose 5% to $1.2bn"] * 5

    torch_rows = predict.load_predictor(model_folder, "cpu").predict(texts)
    onnx_rows = predict.load_predictor(out, "cpu").predict(texts)

    assert len(onnx_rows) == len(texts)
    for a, b in zip(torch_rows, onnx_rows, strict=True):
        assert a == pytest.approx(b, abs=1e-4)


def test_int8_export_is_smaller_and_close(model_folder: Path) -> None:
    whole = export(model_folder, "float.onnx", int8=False)
    small = export(model_folder, "int8.onnx", int8=True)
    texts = ["Short.", LONG, "A director resigned today."]

    # The tiny model's file is mostly graph, so the saving is measured against its weights.
    size = {folder: (folder / "model.onnx").stat().st_size for folder in (whole, small)}
    weights = (model_folder / "model.safetensors").stat().st_size
    assert size[whole] - size[small] > 0.6 * weights
    operations = {node.op_type for node in onnx.load(small / "model.onnx").graph.node}
    assert "MatMulInteger" in operations
    float_rows = predict.load_predictor(whole, "cpu").predict(texts)
    int8_rows = predict.load_predictor(small, "cpu").predict(texts)
    assert float_rows != int8_rows
    for a, b in zip(float_rows, int8_rows, strict=True):
        assert a == pytest.approx(b, abs=0.05)


def test_int8_weights_cannot_overflow_on_any_cpu(model_folder: Path) -> None:
    """x86 CPUs without VNNI add two products of a uint8 and a weight in 16 bits.

    Weights of up to 64 always fit (2 * 255 * 64 < 32,768). Weights of up to 127 do not, and
    such a CPU then gives wrong answers without an error. This holds on every machine, so the
    test does not depend on the one it runs on.
    """
    graph = onnx.load(export(model_folder, "int8.onnx", int8=True) / "model.onnx").graph
    stored = {tensor.name: onnx.numpy_helper.to_array(tensor) for tensor in graph.initializer}
    weights = [
        stored[node.input[1]]
        for node in graph.node
        if node.op_type == "MatMulInteger" and node.input[1] in stored
    ]

    assert len(weights) >= 3 * 4  # four matrices in each of the three layers
    assert max(int(np.abs(weight.astype(int)).max()) for weight in weights) <= 64


def test_exporting_again_gives_the_same_version(model_folder: Path) -> None:
    """Python shuffles sets of strings per process; 1 and 3 order the attention types differently."""
    script = (
        "import sys; from filing_nlp.models import export_onnx as e; e.export(*sys.argv[1:], True)"
    )
    folders = [model_folder.parent / f"again-{seed}" for seed in (1, 3)]
    exports = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(model_folder), str(folder)],
            env={**os.environ, "PYTHONHASHSEED": folder.name[-1]},
        )
        for folder in folders
    ]
    assert [process.wait() for process in exports] == [0, 0]
    first, second = (predict.load_predictor(folder).version for folder in folders)
    assert first == second


@pytest.mark.parametrize(("name", "int8"), [("float.onnx", False), ("int8.onnx", True)])
def test_file_holds_nothing_about_the_machine_that_made_it(
    model_folder: Path, name: str, int8: bool
) -> None:
    """Paths and line numbers would also give the same model another version elsewhere."""
    content = (export(model_folder, name, int8) / "model.onnx").read_bytes()
    assert b"stack_trace" not in content
    assert b"export_onnx" not in content
    assert str(Path.home()).encode() not in content


def test_folder_says_what_it_is_and_where_it_came_from(model_folder: Path) -> None:
    whole = export(model_folder, "float.onnx", int8=False)
    small = export(model_folder, "int8.onnx", int8=True)
    source = predict.load_predictor(model_folder, "cpu")
    opened = [predict.load_predictor(folder, "cpu") for folder in (whole, small)]

    assert len({source.version, opened[0].version, opened[1].version}) == 3
    for predictor, folder, precision in zip(
        opened, (whole, small), ("float32", "int8"), strict=True
    ):
        assert predictor.version == "ft-onnx-" + schemas.file_sha256(folder / "model.onnx")[:12]
        assert predictor.thresholds == source.thresholds
        training = json.loads((folder / "training.json").read_text())
        assert training["exported_from"] == source.version
        assert training["onnx_precision"] == precision
        assert not (folder / "model.safetensors").exists()


def test_predict_command_names_the_onnx_model(
    model_folder: Path, corpus_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "ft-onnx.parquet"
    args = argparse.Namespace(
        model=str(export(model_folder, "int8.onnx", int8=True)),
        corpus=str(corpus_path),
        split="validation",
        out=str(out),
        device=None,
        limit=None,
        long_docs="head-tail",
    )

    assert predict.run(args) == 0
    assert set(schemas.read_predictions(out)["model"]) == {"ft-onnx"}


def test_mps_is_refused_rather_than_ignored(model_folder: Path) -> None:
    out = export(model_folder, "float.onnx", int8=False)
    with pytest.raises(ValueError, match="CPU"):
        predict.load_predictor(out, "mps")


def test_a_broken_onnx_file_is_a_plain_error(model_folder: Path, tmp_path: Path) -> None:
    source = export(model_folder, "float.onnx", int8=False)
    broken = tmp_path / "broken"
    broken.mkdir()
    for path in source.iterdir():
        (broken / path.name).write_bytes(path.read_bytes())
    (broken / "model.onnx").write_bytes(b"not a model")
    with pytest.raises(RuntimeError, match="cannot be opened"):
        predict.load_predictor(broken, "cpu")

    (broken / "thresholds.json").unlink()
    with pytest.raises(schemas.SchemaError, match=r"missing thresholds\.json"):
        predict.load_predictor(broken, "cpu")


def test_export_never_replaces_a_finished_folder(
    model_folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = export(model_folder, "float.onnx", int8=False)
    args = argparse.Namespace(model=str(model_folder), out=str(out), int8=False, device=None)

    assert export_onnx.run(args) == 1
    assert "already exists" in capsys.readouterr().err

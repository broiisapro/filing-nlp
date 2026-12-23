"""Export a saved model to ONNX, by itself or with int8 weights for a faster CPU."""

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from filing_nlp.models import artifact, predict

# The float export must give PyTorch's logits to within this.
TOLERANCE = 1e-4


class _Logits(torch.nn.Module):
    """The model with plain tensors in and out, which is what the exporter needs."""

    def __init__(self, model: Any) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
        return logits


def _example(vocabulary: int, rows: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random tokens, the last row half padding."""
    generator = torch.Generator().manual_seed(length)
    ids = torch.randint(0, vocabulary, (rows, length), generator=generator)
    mask = torch.ones_like(ids)
    mask[-1, length // 2 :] = 0
    return ids, mask


def _export_float(model: torch.nn.Module, vocabulary: int, path: Path) -> None:
    batch = torch.export.Dim("batch", min=1, max=4096)
    length = torch.export.Dim("length", min=2, max=8192)
    shape = {0: batch, 1: length}
    torch.onnx.export(
        model,
        _example(vocabulary, 2, 70),
        path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_shapes={"input_ids": shape, "attention_mask": shape},
        dynamo=True,
        external_data=False,
        verbose=False,
    )


@torch.inference_mode()
def _largest_difference(model: torch.nn.Module, vocabulary: int, path: Path) -> float:
    """Between the two models' logits, at sizes other than the one used for the export."""
    session = artifact.open_onnx(path)
    worst = 0.0
    for rows, size in ((1, 16), (3, 130), (2, 512)):
        ids, mask = _example(vocabulary, rows, size)
        inputs = {"input_ids": ids.numpy(), "attention_mask": mask.numpy()}
        difference = model(ids, mask).numpy() - session.run(None, inputs)[0]
        worst = max(worst, float(np.abs(difference).max()))
    return worst


def export(source: Path | str, out: Path | str, int8: bool) -> Path:
    """Write an ONNX model folder. The thresholds are the source model's."""
    saved = artifact.load(source)
    folder = artifact.start(out)
    model = _Logits(saved.model).eval()
    vocabulary = saved.model.config.vocab_size
    with tempfile.TemporaryDirectory(dir=folder.parent) as scratch:
        plain = Path(scratch) / "float.onnx"
        _export_float(model, vocabulary, plain)
        difference = _largest_difference(model, vocabulary, plain)
        print(f"largest logit difference from PyTorch: {difference:.1e}")
        if not difference <= TOLERANCE:
            raise RuntimeError(f"the export differs from PyTorch by {difference}")
        target = folder / artifact.ONNX_FILE
        if int8:
            quantize_dynamic(
                plain,
                target,
                weight_type=QuantType.QInt8,
                # With one scale per matrix the answers drift about twice as far.
                per_channel=True,
                # Weights of up to 64, not 127. x86 CPUs without VNNI add two products in 16
                # bits, which larger weights overflow: the answers are then wrong, with no error.
                reduce_range=True,
            )
        else:
            plain.rename(target)
    artifact.finish_onnx(
        out,
        source,
        {
            "exported_from": saved.version,
            "onnx_precision": "int8" if int8 else "float32",
            "logit_difference_before_quantizing": difference,
        },
    )
    return Path(out)


def run(args: argparse.Namespace) -> int:
    if args.device == "mps":
        print("export-onnx: ONNX models run on the CPU here, not on mps", file=sys.stderr)
        return 2
    try:
        folder = export(args.model, args.out, args.int8)
        version = predict.load_predictor(folder).version
    except (OSError, RuntimeError, ValueError) as error:
        print(f"export-onnx failed: {error}", file=sys.stderr)
        return 1
    size = (folder / artifact.ONNX_FILE).stat().st_size
    print(f"{version}: {size / 1e6:.0f} MB written to {folder}")
    return 0

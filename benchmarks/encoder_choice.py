"""Time one candidate encoder: fine-tune it on made-up filings, then classify on the CPU.

    uv run python benchmarks/encoder_choice.py modernbert --out result.json
    uv run --with sentencepiece python benchmarks/encoder_choice.py deberta --out result.json

Run one at a time on an otherwise quiet machine; two runs share the GPU and spoil both timings.
The text is random words with a few cue words per label, so a working setup learns it quickly.
"""

import argparse
import json
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CANDIDATES = {
    "modernbert": {
        "name": "answerdotai/ModernBERT-base",
        "revision": "8949b909ec900327062f0ebf497f51aef5e6f0c8",
        "licence": "Apache-2.0",
        "attention": "sdpa",
    },
    "deberta": {
        "name": "microsoft/deberta-v3-small",
        "revision": "a36c739020e01763fe789b4b85e2df55d6180012",
        "licence": "MIT",
        "attention": "eager",  # the only implementation this architecture has
    },
}
MAX_TOKENS = 512
NUM_LABELS = 12
CUES_PER_LABEL = 15
TRAIN_FILINGS = 10_000
VALIDATION_FILINGS = 2_000
EPOCHS = 3

FILLER_TEXT = """
the company of and to in a on for by with its as that has been was agreement date shares common
stock quarter year million board directors officer notes credit facility holders interest rate
payment terms conditions subsidiary business operations market results management statement period
compared net total cash income financial securities exchange
"""
FILLER = FILLER_TEXT.split()
CUES = [
    "supply contract signed",
    "contract terminated early",
    "purchase completed closing",
    "revenue earnings quarter",
    "borrowed loan debt",
    "unregistered private placement",
    "appointed resigned chief",
    "bylaws amended charter",
    "votes cast meeting",
    "presentation investors webcast",
    "announced lawsuit settlement",
    "miscellaneous other matter",
]


def made_up_filings(count: int, seed: int) -> tuple[list[str], torch.Tensor]:
    """Texts of more than 512 tokens, each with one to three labels and their cue words."""
    rng = random.Random(seed)
    texts = []
    targets = torch.zeros(count, NUM_LABELS)
    for row in range(count):
        words = rng.choices(FILLER, k=600)
        for label in rng.sample(range(NUM_LABELS), k=rng.choice([1, 1, 1, 2, 3])):
            targets[row, label] = 1.0
            for _ in range(CUES_PER_LABEL):
                words[rng.randrange(400)] = CUES[label]
        texts.append(" ".join(words))
    return texts, targets


def load(candidate: dict[str, str]) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(candidate["name"], revision=candidate["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(
        candidate["name"],
        revision=candidate["revision"],
        num_labels=NUM_LABELS,
        problem_type="multi_label_classification",
        attn_implementation=candidate["attention"],
        # Said outright: by default the weights keep the checkpoint's type, which is float16 for one.
        dtype=torch.float32,
    )
    return tokenizer, model


def encode(tokenizer: Any, texts: list[str]) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        texts, truncation=True, max_length=MAX_TOKENS, padding="max_length", return_tensors="pt"
    )
    if not bool(encoded["attention_mask"].all()):
        raise RuntimeError("a made-up filing is shorter than 512 tokens; timings would be too good")
    return dict(encoded)


def train(model: Any, inputs: dict[str, torch.Tensor], targets: torch.Tensor, args: Any) -> dict:
    device = torch.device("mps")
    model.to(device).train()
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.learning_rate,
    )
    warmup = max(1, args.steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup))
    autocast_type = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(args.precision)

    losses, seconds, peak_driver = [], [], 0
    for step in range(args.steps):
        rows = slice(step * args.batch_size, (step + 1) * args.batch_size)
        batch = {key: value[rows].to(device) for key, value in inputs.items()}
        batch["labels"] = targets[rows].to(device)
        if step == 0:
            devices = {next(model.parameters()).device.type, batch["input_ids"].device.type}
            print(f"model and batch are on: {', '.join(sorted(devices))}", flush=True)
            if devices != {"mps"}:
                raise RuntimeError(f"asked for mps, running on {devices}")
        torch.mps.synchronize()
        start = time.perf_counter()
        with torch.autocast("mps", dtype=autocast_type, enabled=autocast_type is not None):
            loss = model(**batch).loss
        loss.backward()
        peak_driver = max(peak_driver, torch.mps.driver_allocated_memory())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        schedule.step()
        losses.append(loss.item())
        torch.mps.synchronize()
        seconds.append(time.perf_counter() - start)
        if step % 10 == 0:
            print(f"step {step:3d}  loss {losses[-1]:.4f}  {seconds[-1]:.2f} s", flush=True)

    # What always answering with each label's frequency would score: learning means beating this.
    share = targets.mean(dim=0).clamp(1e-6, 1 - 1e-6)
    guessing = -(share * share.log() + (1 - share) * (1 - share).log()).mean().item()
    edge = max(1, min(10, args.steps // 2))
    return {
        "steps": args.steps,
        "batch_size": args.batch_size,
        # The first steps compile kernels, so they are left out of the typical time.
        "seconds_per_step": statistics.median(seconds[min(5, args.steps // 2) :]),
        "first_step_seconds": seconds[0],
        "peak_driver_gb": peak_driver / 1e9,
        "nan": any(value != value or value == float("inf") for value in losses),
        "loss_of_guessing": guessing,
        "loss_first": statistics.fmean(losses[:edge]),
        "loss_last": statistics.fmean(losses[-edge:]),
        "losses": losses,
    }


@torch.inference_mode()
def classify(
    model: Any, inputs: dict[str, torch.Tensor], device: str, batch: int, runs: int
) -> dict:
    """Seconds per filing, after two runs that don't count."""
    model.to(device).eval()
    seconds = []
    for run in range(runs + 2):
        first = (run * batch) % (len(inputs["input_ids"]) - batch + 1)
        rows = {key: value[first : first + batch].to(device) for key, value in inputs.items()}
        start = time.perf_counter()
        model(**rows).logits.cpu()
        seconds.append((time.perf_counter() - start) / batch)
    seconds = sorted(seconds[2:])
    return {
        "device": device,
        "batch_size": batch,
        "p50_ms": 1000 * statistics.median(seconds),
        "p95_ms": 1000 * seconds[min(len(seconds) - 1, int(0.95 * len(seconds)))],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("candidate", choices=sorted(CANDIDATES))
    parser.add_argument(
        "--precision", choices=["float32", "float16", "bfloat16"], default="float32"
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--cpu-runs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if not torch.backends.mps.is_available():
        raise SystemExit("this benchmark needs MPS")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise SystemExit(
            "unset PYTORCH_ENABLE_MPS_FALLBACK: it hides operations that run on the CPU"
        )

    torch.manual_seed(args.seed)
    candidate = CANDIDATES[args.candidate]
    tokenizer, model = load(candidate)
    texts, targets = made_up_filings(args.steps * args.batch_size, args.seed)
    inputs = encode(tokenizer, texts)

    load_before = os.getloadavg()[0]
    training = train(model, inputs, targets, args)
    on_mps = classify(model, inputs, "mps", batch=32, runs=6)
    on_cpu = classify(model, inputs, "cpu", batch=1, runs=args.cpu_runs)

    training_hours = (
        EPOCHS * TRAIN_FILINGS / args.batch_size * training["seconds_per_step"]
        + EPOCHS * VALIDATION_FILINGS * on_mps["p50_ms"] / 1000
    ) / 3600
    result = {
        **candidate,
        "parameters_millions": sum(p.numel() for p in model.parameters()) / 1e6,
        "precision": args.precision,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cpu_threads": torch.get_num_threads(),
        "load_average": [load_before, os.getloadavg()[0]],
        "training": training,
        "inference": [on_mps, on_cpu],
        "full_run_hours": training_hours,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    training["losses"] = f"{len(training['losses'])} values"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

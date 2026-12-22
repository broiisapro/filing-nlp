"""`filing-nlp bench`: how long the classifier takes, on filings of real length.

Times are for one call of `predict`, which is what a caller waits for. The first calls
of each run are thrown away. The report says which machine and library versions the
numbers came from, and how busy the machine was.
"""

import argparse
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from filing_nlp import schemas
from filing_nlp.interfaces import Predictor
from filing_nlp.serve.model import ModelUnavailable, open_predictor

BATCH_SIZES = (1, 32)
DOCUMENTS = 200  # how many filings to sample, unless --limit says otherwise
WARMUP_CALLS = 3
MIN_CALLS = 20  # fewer than this and a 95th percentile means little
LIBRARIES = ("torch", "transformers", "onnxruntime", "numpy", "polars")


def measure(
    predictor: Predictor,
    texts: list[str],
    batch_size: int,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, float]:
    """Time `predict` on full batches, going round the texts again if they run out."""
    calls = max(MIN_CALLS, math.ceil(len(texts) / batch_size))

    def batch(number: int) -> list[str]:
        start = number * batch_size
        return [texts[i % len(texts)] for i in range(start, start + batch_size)]

    for number in range(WARMUP_CALLS):
        predictor.predict(batch(number))
    times = []
    for number in range(calls):
        documents = batch(number)
        start = clock()
        predictor.predict(documents)
        times.append((clock() - start) * 1000)

    total_ms = sum(times)
    documents_timed = calls * batch_size
    return {
        "batch_size": batch_size,
        "calls": calls,
        "documents": documents_timed,
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "ms_per_document": total_ms / documents_timed,
        "documents_per_second": documents_timed / total_ms * 1000,
    }


def load_texts(corpus: Path | str, limit: int, seed: int) -> list[str]:
    """A sample of the test filings, so that lengths are those the model will meet."""
    df = schemas.read_corpus(corpus)
    test = df.filter(pl.col("split") == "test")
    texts = (test if test.height else df)["text"].to_list()
    if not texts:
        raise schemas.SchemaError(f"{corpus}: no filings to time")
    return random.Random(seed).sample(texts, min(limit, len(texts)))


def is_busy(load: float, cores: int) -> bool:
    """Whether other work was taking a real share of the machine before the run."""
    return load > cores / 2


def _processor() -> str:
    try:
        if sys.platform == "darwin":
            command = ["sysctl", "-n", "machdep.cpu.brand_string"]
            return subprocess.run(
                command, capture_output=True, text=True, check=True
            ).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.machine()


def _machine() -> dict[str, Any]:
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return {
        "system": f"{platform.system()} {platform.release()}",
        "architecture": platform.machine(),
        "processor": _processor(),
        "cores": os.cpu_count() or 1,
        "memory_gb": round(memory / 2**30, 1),
    }


def _libraries() -> dict[str, str]:
    return {"python": platform.python_version()} | {name: version(name) for name in LIBRARIES}


def _table(report: dict[str, Any]) -> str:
    machine = report["machine"]
    lines = [
        f"{report['model_version']} on {report['device']}, {machine['processor']}, "
        f"{machine['cores']} cores",
        f"{report['text_characters']['documents']} filings, median "
        f"{report['text_characters']['p50']:.0f} characters",
        f"{'':10}{'p50 ms':>10}{'p95 ms':>10}{'ms/doc':>10}{'docs/s':>10}",
    ]
    for result in report["results"]:
        lines.append(
            f"batch {result['batch_size']:<4}{result['p50_ms']:>10.2f}{result['p95_ms']:>10.2f}"
            f"{result['ms_per_document']:>10.2f}{result['documents_per_second']:>10.1f}"
        )
    if report["busy"]:
        lines.append("The machine was busy with other work: measure again before quoting these.")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    device = args.device or "cpu"
    seed = args.seed or 0
    try:
        texts = load_texts(args.corpus, args.limit or DOCUMENTS, seed)
        predictor = open_predictor(args.model, device)
    except (OSError, pl.exceptions.PolarsError, schemas.SchemaError, ModelUnavailable) as error:
        print(f"filing-nlp bench: {error}", file=sys.stderr)
        return 1

    before = os.getloadavg()
    sizes = (args.batch_size,) if args.batch_size else BATCH_SIZES
    results = [measure(predictor, texts, size) for size in sizes]
    after = os.getloadavg()

    machine = _machine()
    lengths = [len(text) for text in texts]
    report = {
        "measured_at": f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}",
        "model_version": predictor.version,
        "device": device,
        "seed": seed,
        "warmup_calls": WARMUP_CALLS,
        "text_characters": {
            "documents": len(lengths),
            "p50": float(np.percentile(lengths, 50)),
            "p95": float(np.percentile(lengths, 95)),
            "max": max(lengths),
        },
        "results": results,
        "machine": machine,
        "libraries": _libraries(),
        "load_average": {"before": list(before), "after": list(after)},
        "busy": is_busy(before[0], machine["cores"]),
    }

    path = Path(args.out) / f"bench-{predictor.version}-{device}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(_table(report))
    print(f"written to {path}")
    return 0

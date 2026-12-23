"""`filing-nlp bench`: how long the classifier takes, on filings of real length.

A time is how long the model takes over one batch, handed to it as `serve` hands it a
request. That is one call of `predict`, except for an int8 model, which gets a large batch
in groups; `filings_at_once` in each result says how many it was given. The first calls of
each run are thrown away. The report says which machine and library versions the numbers
came from, and how busy the machine was.

`--model tfidf` times the TF-IDF baseline on the same filings and batches. It is fitted
from the corpus first, as for its predictions, which takes a while and is not timed.

For a model that `serve` can open, the report also has the peak memory of a real server
process that loaded it and answered the same filings: `peak_memory_bytes`, and in
`peak_memory_scope` what that figure covers.
"""

import argparse
import json
import math
import os
import platform
import random
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl

from filing_nlp import schemas
from filing_nlp.interfaces import Predictor
from filing_nlp.models import tfidf
from filing_nlp.serve.api import MAX_BODY_BYTES
from filing_nlp.serve.classify import (
    MAX_ITEMS,
    MAX_TEXT_CHARS,
    group_size,
    predict_in_groups,
)
from filing_nlp.serve.model import STUB, ModelUnavailable, open_predictor

TFIDF = "tfidf"
# Loading a model on a busy machine takes a while.
START_SECONDS = 300
STOP_SECONDS = 60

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
    """Time the model on full batches, going round the texts again if they run out."""
    calls = max(MIN_CALLS, math.ceil(len(texts) / batch_size))

    def batch(number: int) -> list[str]:
        start = number * batch_size
        return [texts[i % len(texts)] for i in range(start, start + batch_size)]

    group = group_size(predictor, batch_size)
    for number in range(WARMUP_CALLS):
        predict_in_groups(predictor, batch(number), group)
    times = []
    for number in range(calls):
        documents = batch(number)
        start = clock()
        predict_in_groups(predictor, documents, group)
        times.append((clock() - start) * 1000)

    total_ms = sum(times)
    documents_timed = calls * batch_size
    return {
        "batch_size": batch_size,
        "filings_at_once": group,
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


class MemoryNotMeasured(Exception):
    """The server could not be run to the end; the message says why."""


def request_batches(texts: list[str]) -> list[list[str]]:
    """The texts in requests the API accepts, by their number and by their size in bytes."""
    batches: list[list[str]] = []
    size = 0
    for text in texts:
        if len(text) > MAX_TEXT_CHARS:
            continue
        # As the client sends it, with room for the comma and the frame around the list.
        added = len(json.dumps(text).encode()) + 2
        if not batches or len(batches[-1]) == MAX_ITEMS or size + added > MAX_BODY_BYTES - 100:
            batches.append([])
            size = 0
        batches[-1].append(text)
        size += added
    return batches


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    return port


def _wait_until_ready(server: "subprocess.Popen[bytes]", client: httpx.Client) -> None:
    deadline = time.monotonic() + START_SECONDS
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise MemoryNotMeasured("the server ended before it answered")
        try:
            if client.get("/health").status_code == 200:
                return
        except httpx.TransportError:
            time.sleep(0.1)
    raise MemoryNotMeasured(f"the server did not answer within {START_SECONDS} s")


def _stop(server: "subprocess.Popen[bytes]") -> int:
    """End the server and return the most memory it held, in bytes."""
    status = Path(f"/proc/{server.pid}/status")
    peak = 0
    if sys.platform == "linux":
        # Linux also counts what the parent held in the figure of `wait4`, so ask it first.
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                peak = int(line.split()[1]) * 1024
    server.terminate()
    deadline = time.monotonic() + STOP_SECONDS
    while True:
        pid, code, usage = os.wait4(server.pid, os.WNOHANG)
        if pid:
            break
        if time.monotonic() > deadline:
            server.kill()
        time.sleep(0.05)
    server.returncode = os.waitstatus_to_exitcode(code)
    return peak or usage.ru_maxrss


def serving_memory(model: str, device: str, texts: list[str]) -> dict[str, Any]:
    """The peak memory of `filing-nlp serve` with the model loaded, after answering the texts."""
    port = _free_port()
    command = [sys.executable, "-m", "filing_nlp.cli", "serve", "--model", model]
    command += ["--device", device, "--port", str(port)]
    batches = request_batches(texts)
    with tempfile.TemporaryFile() as log:
        server = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            address = f"http://127.0.0.1:{port}"
            with httpx.Client(base_url=address, timeout=START_SECONDS, trust_env=False) as client:
                _wait_until_ready(server, client)
                for batch in batches:
                    client.post("/classify", json={"texts": batch}).raise_for_status()
            peak = _stop(server)
        except (MemoryNotMeasured, httpx.HTTPError, OSError) as error:
            log.seek(0)
            said = log.read().decode(errors="replace").strip().splitlines()
            raise MemoryNotMeasured(f"{error}. {said[-1] if said else ''}".strip()) from error
        finally:
            if server.returncode is None:
                server.kill()
                server.wait()
    scope = (
        "serving process, peak resident memory, after answering the sample filings over HTTP "
        f"in requests of up to {MAX_ITEMS}"
    )
    if device == "mps":
        scope += ", GPU memory not counted"
    return {"peak_memory_bytes": peak, "peak_memory_scope": scope}


def _open(model: str, device: str, corpus: Path | str) -> Predictor:
    if model != TFIDF:
        return open_predictor(model, device)
    if device != "cpu":
        raise ModelUnavailable("the TF-IDF baseline runs on the CPU only")
    return tfidf.fit(schemas.read_corpus(corpus))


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
    lines += [
        f"batch {result['batch_size']}: the model got {result['filings_at_once']} filings at "
        "a time, as `serve` gives them to it"
        for result in report["results"]
        if result["filings_at_once"] < result["batch_size"]
    ]
    if memory := report.get("peak_memory_bytes"):
        lines.append(f"peak memory of a server with the model: {memory / 1e9:.2f} GB")
    if report["busy"]:
        lines.append("The machine was busy with other work: measure again before quoting these.")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    device = args.device or "cpu"
    seed = args.seed or 0
    # Read before this run does anything, so that only other work counts as busy.
    before = os.getloadavg()
    try:
        texts = load_texts(args.corpus, args.limit or DOCUMENTS, seed)
        predictor = _open(args.model, device, args.corpus)
    except (OSError, ValueError, pl.exceptions.PolarsError, ModelUnavailable) as error:
        print(f"filing-nlp bench: {error}", file=sys.stderr)
        return 1

    sizes = (args.batch_size,) if args.batch_size else BATCH_SIZES
    results = [measure(predictor, texts, size) for size in sizes]
    after = os.getloadavg()

    # After the times, which a second copy of the model would disturb.
    memory: dict[str, Any] = {}  # left out of the report unless it was measured
    problem = None
    if args.model != TFIDF:
        model = args.model if args.model == STUB else str(Path(args.model).resolve())
        try:
            memory = serving_memory(model, device, texts)
        except MemoryNotMeasured as error:
            problem = str(error)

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
        **memory,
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
    if problem:
        print(f"filing-nlp bench: memory while serving not measured: {problem}", file=sys.stderr)
        return 1
    return 0

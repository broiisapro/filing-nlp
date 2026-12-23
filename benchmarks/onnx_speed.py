"""Compare a saved model with its ONNX exports on the CPU: same answers, size and speed.

    uv run python benchmarks/onnx_speed.py --corpus corpus.parquet --models model model.onnx model-int8.onnx

The first folder is the reference. The TF-IDF baseline is trained on the spot and timed too.
The models take turns on every filing, so other work on the machine slows them all alike.
The load average is printed with the times: on a busy machine they mean little. With
`--quiet 5`, each table waits for the load average to fall below 5.
"""

import argparse
import os
import statistics
import time
from pathlib import Path

import polars as pl

from filing_nlp import schemas
from filing_nlp.interfaces import Predictor
from filing_nlp.models import predict, tfidf


def load_average() -> str:
    return f"load average {os.getloadavg()[0]:.1f} on {os.cpu_count()} cores"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--filings", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--quiet", type=float, help="start timing below this load average")
    args = parser.parse_args()

    corpus = schemas.read_corpus(args.corpus)
    validation = corpus.filter(pl.col("split") == "validation")
    texts = validation.sample(args.filings, seed=13)["text"].to_list()
    # Every filing repeated until it fills the window: the slowest a filing can be.
    full = [" ".join([text] * (1 + 600 // len(text.split()))) for text in texts]
    saved = {folder.name: predict.load_predictor(folder, "cpu") for folder in args.models}
    models: dict[str, Predictor] = {**saved, "tfidf": tfidf.fit(corpus)}
    reference = args.models[0].name
    answers = saved[reference].predict(texts)

    for title, chosen in (("as they are", texts), ("filling 512 tokens", full)):
        while args.quiet is not None and os.getloadavg()[0] >= args.quiet:
            time.sleep(5)
        print(f"\n{args.filings} validation filings {title}, one at a time, {args.rounds} rounds")
        print(f"before: {load_average()}", flush=True)
        seconds: dict[str, list[float]] = {name: [] for name in models}
        for turn in range(args.rounds + 1):
            for text in chosen:
                for name, model in models.items():
                    start = time.perf_counter()
                    model.predict([text])
                    if turn:  # the first round only warms up
                        seconds[name].append(time.perf_counter() - start)
        slowest = statistics.median(seconds[reference])
        for name, times in seconds.items():
            median = statistics.median(times)
            p95 = statistics.quantiles(times, n=20)[-1]
            print(
                f"{name:20} median {1000 * median:6.1f} ms   p95 {1000 * p95:6.1f} ms   "
                f"{slowest / median:.2f} times as fast"
            )
        print(f"after:  {load_average()}", flush=True)

    print()
    for folder in args.models:
        rows = zip(answers, saved[folder.name].predict(texts), strict=True)
        worst = max(abs(a[key] - b[key]) for a, b in rows for key in a)
        size = sum(path.stat().st_size for path in folder.iterdir()) / 1e6
        print(f"{folder.name:20} {size:6.0f} MB   largest probability difference {worst:.1e}")


if __name__ == "__main__":
    main()

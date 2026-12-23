"""Compare a saved model with its ONNX exports on the CPU: same answers, size and speed.

    uv run python benchmarks/onnx_speed.py --corpus corpus.parquet --models model model.onnx model-int8.onnx

The first folder is the reference. The models take turns on every filing, so other work on the
machine slows them all alike: trust the ratios more than the milliseconds.
"""

import argparse
import statistics
import time
from pathlib import Path

import polars as pl

from filing_nlp import schemas
from filing_nlp.models import predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--filings", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()

    validation = schemas.read_corpus(args.corpus).filter(pl.col("split") == "validation")
    texts = validation.sample(args.filings, seed=13)["text"].to_list()
    # Every filing repeated until it fills the window: the slowest a filing can be.
    full = [" ".join([text] * (1 + 600 // len(text.split()))) for text in texts]
    models = {folder: predict.load_predictor(folder, "cpu") for folder in args.models}
    reference = models[args.models[0]].predict(texts)

    for title, chosen in (("as they are", texts), ("filling 512 tokens", full)):
        seconds: dict[Path, list[float]] = {folder: [] for folder in models}
        for turn in range(args.rounds + 1):
            for text in chosen:
                for folder, model in models.items():
                    start = time.perf_counter()
                    model.predict([text])
                    if turn:  # the first round only warms up
                        seconds[folder].append(time.perf_counter() - start)
        print(f"\n{args.filings} validation filings {title}, one at a time, {args.rounds} rounds")
        slowest = statistics.median(seconds[args.models[0]])
        for folder, times in seconds.items():
            median = statistics.median(times)
            print(
                f"{folder.name:24} {1000 * median:6.0f} ms   {slowest / median:.2f} times as fast"
            )

    print()
    for folder, model in models.items():
        rows = zip(reference, model.predict(texts), strict=True)
        worst = max(abs(a[key] - b[key]) for a, b in rows for key in a)
        size = sum(path.stat().st_size for path in folder.iterdir()) / 1e6
        print(f"{folder.name:24} {size:6.0f} MB   largest probability difference {worst:.1e}")


if __name__ == "__main__":
    main()

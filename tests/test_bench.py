"""The speed benchmark: what it times, what it leaves out and what it writes down."""

import itertools
import json
import time
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from filing_nlp import bench, cli, schemas
from filing_nlp.interfaces import StubPredictor
from filing_nlp.models import finetune, tfidf
from filing_nlp.serve.api import MAX_BODY_BYTES
from filing_nlp.serve.classify import MAX_ITEMS

TINY_MODEL = Path(__file__).parent / "fixtures" / "tiny_model"


class FakeClock:
    """Time that moves only when the predictor says it has worked."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Worker(StubPredictor):
    def __init__(self, clock: FakeClock, seconds: list[float]) -> None:
        super().__init__()
        self.clock = clock
        self.seconds = seconds  # per call; the last one repeats
        self.batches: list[list[str]] = []

    def predict(self, texts: list[str]) -> list[dict[str, float]]:
        cost = self.seconds[min(len(self.batches), len(self.seconds) - 1)]
        self.batches.append(texts)
        self.clock.now += cost
        return super().predict(texts)


class Sleeper(StubPredictor):
    def predict(self, texts: list[str]) -> list[dict[str, float]]:
        time.sleep(0.02)
        return super().predict(texts)


TEXTS = [f"filing number {i}" for i in range(10)]


def test_warm_up_calls_are_not_timed() -> None:
    clock = FakeClock()
    worker = Worker(clock, [5.0] * bench.WARMUP_CALLS + [0.010])

    result = bench.measure(worker, TEXTS, batch_size=1, clock=clock)

    assert result["p50_ms"] == pytest.approx(10)
    assert result["p95_ms"] == pytest.approx(10)
    assert result["documents_per_second"] == pytest.approx(100)


def test_percentiles_are_of_the_time_one_call_takes() -> None:
    clock = FakeClock()
    timed = [0.001 * n for n in range(1, 21)]
    worker = Worker(clock, [0.0] * bench.WARMUP_CALLS + timed)

    result = bench.measure(worker, TEXTS, batch_size=1, clock=clock)

    assert result["calls"] == 20
    assert result["p50_ms"] == pytest.approx(10.5)
    assert result["p95_ms"] == pytest.approx(19.05)
    assert result["ms_per_document"] == pytest.approx(10.5)


def test_every_batch_is_full_even_when_the_texts_run_out() -> None:
    clock = FakeClock()
    worker = Worker(clock, [0.064])

    result = bench.measure(worker, TEXTS, batch_size=32, clock=clock)

    assert {len(batch) for batch in worker.batches} == {32}
    assert result["calls"] == bench.MIN_CALLS
    assert result["documents"] == 32 * bench.MIN_CALLS
    assert result["ms_per_document"] == pytest.approx(2)
    assert result["documents_per_second"] == pytest.approx(500)


def test_every_text_is_timed_at_least_once() -> None:
    clock = FakeClock()
    texts = [f"filing {i}" for i in range(50)]
    worker = Worker(clock, [0.001])

    bench.measure(worker, texts, batch_size=1, clock=clock)

    timed = worker.batches[bench.WARMUP_CALLS :]
    assert [batch[0] for batch in timed] == texts


def test_a_model_that_takes_20_ms_measures_as_20_ms() -> None:
    result = bench.measure(Sleeper(), TEXTS, batch_size=1)

    assert 20 <= result["p50_ms"] < 35


def test_texts_are_a_seeded_sample_of_the_test_filings(
    corpus_df: pl.DataFrame, corpus_path: Path
) -> None:
    test_texts = set(corpus_df.filter(pl.col("split") == "test")["text"])

    first = bench.load_texts(corpus_path, limit=5, seed=1)

    assert len(first) == 5
    assert set(first) <= test_texts
    assert bench.load_texts(corpus_path, limit=5, seed=1) == first
    assert bench.load_texts(corpus_path, limit=5, seed=2) != first


def test_the_command_runs_on_the_stub_and_writes_what_it_ran_on(
    corpus_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "reports"

    code = cli.main(["bench", "--model", "stub", "--corpus", str(corpus_path), "--out", str(out)])

    assert code == 0
    report = json.loads((out / "bench-stub-cpu.json").read_text(encoding="utf-8"))
    assert [result["batch_size"] for result in report["results"]] == [1, 32]
    assert report["model_version"] == "stub"
    assert report["device"] == "cpu"
    assert report["text_characters"]["p50"] > 0
    assert report["machine"]["cores"] >= 1
    assert report["machine"]["processor"]
    assert report["libraries"]["torch"]
    assert len(report["load_average"]["before"]) == 3
    printed = capsys.readouterr().out
    assert "p95" in printed
    assert "batch 32" in printed


def test_one_batch_size_can_be_asked_for(corpus_path: Path, tmp_path: Path) -> None:
    args = ["bench", "--model", "stub", "--corpus", str(corpus_path), "--batch-size", "4"]

    assert cli.main([*args, "--out", str(tmp_path)]) == 0

    report = json.loads((tmp_path / "bench-stub-cpu.json").read_text(encoding="utf-8"))
    assert [result["batch_size"] for result in report["results"]] == [4]


@pytest.mark.parametrize(
    ("load", "cores", "busy"), [(0.5, 8, False), (5.0, 8, True), (1.5, 2, True)]
)
def test_a_busy_machine_is_said_to_be_busy(load: float, cores: int, busy: bool) -> None:
    assert bench.is_busy(load, cores) is busy


def test_a_missing_corpus_is_an_error_not_a_crash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["bench", "--model", "stub", "--corpus", str(tmp_path / "none.parquet")]

    assert cli.main([*args, "--out", str(tmp_path)]) == 1
    assert "none.parquet" in capsys.readouterr().err


def test_a_model_that_cannot_be_loaded_is_an_error_not_a_crash(
    corpus_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["bench", "--model", str(tmp_path / "no-model"), "--corpus", str(corpus_path)]

    assert cli.main([*args, "--out", str(tmp_path)]) == 1
    assert "no-model" in capsys.readouterr().err


def test_an_empty_corpus_is_an_error_not_a_crash(
    corpus_df: pl.DataFrame, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "corpus.parquet"
    corpus_df.clear().write_parquet(path)

    assert cli.main(["bench", "--model", "stub", "--corpus", str(path)]) == 1
    assert "no filings" in capsys.readouterr().err


# --- the TF-IDF baseline --------------------------------------------------------------------


def report_in(folder: Path) -> dict[str, Any]:
    [path] = folder.glob("bench-*.json")
    report: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == f"bench-{report['model_version']}-{report['device']}.json"
    return report


def bench_line(model: str, corpus: Path, out: Path, *extra: str) -> int:
    line = ["bench", "--model", model, "--corpus", str(corpus), "--out", str(out)]
    return cli.main([*line, "--batch-size", "4", *extra])


def test_the_baseline_is_timed_on_the_same_filings(corpus_path: Path, tmp_path: Path) -> None:
    assert bench_line("tfidf", corpus_path, tmp_path / "tfidf") == 0
    assert bench_line("stub", corpus_path, tmp_path / "stub") == 0

    baseline, stub = report_in(tmp_path / "tfidf"), report_in(tmp_path / "stub")
    # The version of the predictions that are scored, so the two can be put side by side.
    assert baseline["model_version"] == tfidf.fit(schemas.read_corpus(corpus_path)).version
    assert baseline["text_characters"] == stub["text_characters"]
    assert baseline["results"][0]["calls"] == stub["results"][0]["calls"]
    assert "peak_memory_bytes" not in baseline  # `serve` does not serve it
    assert "peak_memory_scope" not in baseline


def test_the_baseline_runs_on_the_cpu_only(
    corpus_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert bench_line("tfidf", corpus_path, tmp_path, "--device", "mps") == 1
    assert "CPU" in capsys.readouterr().err


def test_a_corpus_the_baseline_cannot_learn_from_is_an_error(
    corpus_df: pl.DataFrame, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "corpus.parquet"
    schemas.write_corpus(corpus_df.filter(pl.col("split") == "test"), path)

    assert bench_line("tfidf", path, tmp_path) == 1
    assert "train" in capsys.readouterr().err


# --- memory while serving -------------------------------------------------------------------


def test_the_memory_of_a_real_server_is_measured(corpus_path: Path, tmp_path: Path) -> None:
    assert bench_line("stub", corpus_path, tmp_path) == 0

    report = report_in(tmp_path)
    assert report["peak_memory_bytes"] > 20_000_000  # no Python server is smaller
    assert report["peak_memory_scope"].startswith("serving process, peak resident memory")


def test_a_loaded_model_is_in_the_memory_figure(corpus_path: Path, tmp_path: Path) -> None:
    model = tmp_path / "model"
    config = finetune.TrainConfig(
        base_model=str(TINY_MODEL),
        corpus=str(corpus_path),
        out=str(model),
        device="cpu",
        max_steps=1,
    )
    finetune.train(config, schemas.read_corpus(corpus_path), "0" * 64, model)
    texts = schemas.read_corpus(corpus_path)["text"].to_list()[:4]

    loaded = bench.serving_memory(str(model), "cpu", texts)
    empty = bench.serving_memory("stub", "cpu", texts)

    assert loaded["peak_memory_bytes"] > empty["peak_memory_bytes"] + 50_000_000


def test_requests_stay_within_what_the_api_takes() -> None:
    texts = ["a" * 40_000] * 40 + ["b" * 60_000, "short"]

    requests = bench.request_batches(texts)

    assert sum(len(batch) for batch in requests) == 41  # the one over the limit is left out
    for batch in requests:
        assert len(batch) <= MAX_ITEMS
        assert len(json.dumps({"texts": batch}).encode()) <= MAX_BODY_BYTES


def test_a_server_that_does_not_start_keeps_the_times(
    corpus_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def broken(model: str, device: str, texts: list[str]) -> dict[str, Any]:
        raise bench.MemoryNotMeasured("the server ended before it answered")

    monkeypatch.setattr(bench, "serving_memory", broken)

    assert bench_line("stub", corpus_path, tmp_path) == 1

    assert "peak_memory_bytes" not in report_in(tmp_path)
    assert report_in(tmp_path)["results"]
    assert "before it answered" in capsys.readouterr().err


def test_a_server_that_cannot_load_its_model_says_why(tmp_path: Path) -> None:
    with pytest.raises(bench.MemoryNotMeasured, match="no-model"):
        bench.serving_memory(str(tmp_path / "no-model"), "cpu", ["text"])


def test_the_load_is_read_before_the_benchmark_adds_to_it(
    corpus_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fitting the baseline is work of our own, which must not make the machine look busy."""
    order: list[str] = []
    real_fit = tfidf.fit

    def fit(corpus: pl.DataFrame) -> tfidf.TfidfBaseline:
        order.append("fit")
        return real_fit(corpus)

    def load() -> tuple[float, float, float]:
        order.append("load")
        return (0.0, 0.0, 0.0) if order == ["load"] else (99.0, 99.0, 99.0)

    monkeypatch.setattr(tfidf, "fit", fit)
    monkeypatch.setattr(bench.os, "getloadavg", load)

    assert bench_line("tfidf", corpus_path, tmp_path) == 0

    assert order[:2] == ["load", "fit"]
    assert report_in(tmp_path)["busy"] is False


class CountingPredictor(StubPredictor):
    """Records how many texts each call of `predict` was given."""

    def __init__(self, version: str) -> None:
        super().__init__()
        self.version = version
        self.given: list[int] = []

    def predict(self, texts: list[str]) -> list[dict[str, float]]:
        self.given.append(len(texts))
        return super().predict(texts)


@pytest.mark.parametrize(
    ("version", "at_once"), [("ft-onnx-0123456789ab", 8), ("ft-0123456789ab", 32)]
)
def test_a_batch_is_handed_to_the_model_as_serve_hands_it_a_request(
    version: str, at_once: int
) -> None:
    """An int8 model gets 32 filings in groups, so that is what a request of 32 costs."""
    predictor = CountingPredictor(version)
    ticks = itertools.count()

    result = bench.measure(predictor, ["text"] * 40, 32, clock=lambda: next(ticks))

    assert set(predictor.given) == {at_once}
    assert result["filings_at_once"] == at_once
    # The groups of one batch are timed together, as one.
    assert result["p50_ms"] == pytest.approx(1000)
    assert result["documents"] == result["calls"] * 32


def test_the_table_says_when_a_batch_was_split(
    corpus_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    int8 = CountingPredictor("ft-onnx-0123456789ab")
    monkeypatch.setattr(bench, "open_predictor", lambda model, device: int8)
    monkeypatch.setattr(bench, "serving_memory", lambda model, device, texts: {})

    # The batch sizes `bench` uses when none is asked for.
    line = ["bench", "--model", "stub", "--corpus", str(corpus_path), "--out", str(tmp_path)]
    assert cli.main(line) == 0

    assert "batch 32: the model got 8 filings at a time, as `serve` gives them" in (
        capsys.readouterr().out
    )
    assert [r["filings_at_once"] for r in report_in(tmp_path)["results"]] == [1, 8]

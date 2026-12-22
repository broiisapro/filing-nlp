"""The speed benchmark: what it times, what it leaves out and what it writes down."""

import json
import time
from pathlib import Path

import polars as pl
import pytest

from filing_nlp import bench, cli
from filing_nlp.interfaces import StubPredictor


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

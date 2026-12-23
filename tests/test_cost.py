"""Cost per 1,000 filings, from recorded usage and a price file, beside local speed."""

import json
from pathlib import Path

import polars as pl
import pytest

from filing_nlp import cli, cost
from filing_nlp.interfaces import Completion, Message
from filing_nlp.llm.recordings import RecordingWriter

MESSAGES: list[Message] = [{"role": "user", "content": "a filing"}]
PRICED = """
llm_baseline:
  model: fake-model
  input_usd_per_million: 0.10
  output_usd_per_million: 0.40
  source: https://models.example.com/pricing
  checked_on: 2026-12-22
"""
UNPRICED = """
llm_baseline:
  model:
  input_usd_per_million:
  output_usd_per_million:
  source:
  checked_on:
"""


def record(
    folder: Path,
    usage: list[tuple[int, int]],
    *,
    accessions: list[str] | None = None,
    model: str = "fake-model",
    prompt_hash: str = "p1",
    made_up: bool = False,
) -> None:
    writer = RecordingWriter(folder, prompt_hash, made_up=made_up)
    for i, (read, written) in enumerate(usage):
        accession = accessions[i] if accessions else f"0000001001-24-{i + 1:06d}"
        writer.add(accession, MESSAGES, None, Completion("{}", read, written, model))


def run(tmp_path: Path, pricing: str, *extra: str) -> int:
    (tmp_path / "pricing.yaml").write_text(pricing, encoding="utf-8")
    return cli.main(
        [
            "cost",
            "--recordings",
            str(tmp_path / "recordings"),
            "--pricing",
            str(tmp_path / "pricing.yaml"),
            "--corpus",
            str(tmp_path / "corpus.parquet"),
            "--out",
            str(tmp_path / "reports"),
            *extra,
        ]
    )


def report(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "reports" / "cost.json").read_text(encoding="utf-8"))


def test_the_worked_example(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Mean 2,000 in and 30 out; at $0.10 and $0.40 a million that is $0.212 per 1,000."""
    record(tmp_path / "recordings", [(1000, 20), (3000, 40)])

    assert run(tmp_path, PRICED) == 0

    found = report(tmp_path)
    assert found["filings_counted"] == 2
    assert found["input_tokens_per_filing"] == 2000
    assert found["output_tokens_per_filing"] == 30
    assert found["usd_per_1000_filings"] == pytest.approx(0.212)
    assert found["price"]["source"] == "https://models.example.com/pricing"
    assert found["price"]["checked_on"] == "2026-12-22"
    printed = capsys.readouterr().out
    assert "$0.212" in printed
    assert printed == (tmp_path / "reports" / "cost.md").read_text(encoding="utf-8")


def test_an_empty_price_says_so_and_is_never_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record(tmp_path / "recordings", [(1000, 20)])

    assert run(tmp_path, UNPRICED) == 0

    assert report(tmp_path)["usd_per_1000_filings"] is None
    printed = capsys.readouterr().out
    assert "price not set" in printed
    assert "$" not in printed


@pytest.mark.parametrize(
    "change",
    [
        ("source: https://models.example.com/pricing", "source:"),
        ("checked_on: 2026-12-22", "checked_on:"),
        ("checked_on: 2026-12-22", "checked_on: last week"),
        ("input_usd_per_million: 0.10", "input_usd_per_million:"),
        ("input_usd_per_million: 0.10", "input_usd_per_million: -1"),
        ("input_usd_per_million: 0.10", "input_usd_per_million: cheap"),
        ("llm_baseline:", "something_else:"),
    ],
)
def test_a_price_needs_both_numbers_a_source_and_a_date(
    tmp_path: Path, change: tuple[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(tmp_path, PRICED.replace(*change)) == 1
    assert "pricing.yaml" in capsys.readouterr().err


def test_the_committed_price_file_can_be_read() -> None:
    cost.load_price(Path(__file__).parents[1] / "configs" / "pricing.yaml")


def test_made_up_answers_and_missing_counts_are_left_out(tmp_path: Path) -> None:
    folder = tmp_path / "recordings"
    record(folder, [(1000, 20), (0, 0)])
    record(folder, [(9, 9)], accessions=["0000001002-24-000009"], made_up=True)

    assert run(tmp_path, PRICED) == 0

    found = report(tmp_path)
    assert found["filings_counted"] == 1
    assert found["input_tokens_per_filing"] == 1000
    assert found["answers_without_counts"] == 1
    assert found["made_up_answers_ignored"] == 1


def test_no_recordings_is_reported_not_priced(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(tmp_path, PRICED) == 0

    assert report(tmp_path)["usd_per_1000_filings"] is None
    assert "no recorded answers" in capsys.readouterr().out


@pytest.mark.parametrize("other", [{"model": "another"}, {"prompt_hash": "p2"}])
def test_answers_from_two_models_or_prompts_are_not_averaged(
    tmp_path: Path, other: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    record(tmp_path / "recordings", [(1000, 20)])
    record(tmp_path / "recordings", [(1000, 20)], accessions=["0000001002-24-000009"], **other)

    assert run(tmp_path, PRICED) == 1
    assert "more than one" in capsys.readouterr().err


def test_a_price_for_another_model_is_pointed_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record(tmp_path / "recordings", [(1000, 20)], model="another")

    assert run(tmp_path, PRICED) == 0
    assert "price is for fake-model" in capsys.readouterr().out


def test_the_test_split_is_priced_when_the_corpus_is_there(
    tmp_path: Path, corpus_df: pl.DataFrame, corpus_path: Path
) -> None:
    test = corpus_df.filter(pl.col("split") == "test")["accession"].to_list()
    record(tmp_path / "recordings", [(1000, 20), (3000, 40)], accessions=test[:2])

    assert run(tmp_path, PRICED) == 0

    found = report(tmp_path)["test_split"]
    assert found == {
        "filings": len(test),
        "recorded": 2,
        "usd": pytest.approx(0.000212 * len(test)),
    }


def bench_report(folder: Path, version: str, busy: bool = False) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    content = {
        "model_version": version,
        "device": "cpu",
        "busy": busy,
        "results": [{"batch_size": 1, "ms_per_document": 25.0}],
    }
    (folder / f"bench-{version}-cpu.json").write_text(json.dumps(content), encoding="utf-8")


def test_local_time_per_1000_filings_comes_from_the_benchmark(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bench_report(tmp_path / "reports", "ft-abc", busy=True)
    bench_report(tmp_path / "reports", "stub")

    assert run(tmp_path, PRICED) == 0

    assert report(tmp_path)["local"] == [
        {
            "model_version": "ft-abc",
            "device": "cpu",
            "batch_size": 1,
            "seconds_per_1000_filings": 25.0,
            "busy": True,
        }
    ]
    printed = capsys.readouterr().out
    assert "25.0 s" in printed
    assert "busy machine" in printed


def test_tokens_the_client_adds_are_left_out_of_the_cost(tmp_path: Path) -> None:
    record(tmp_path / "recordings", [(1600, 20), (1800, 40)])

    assert run(tmp_path, PRICED + "  added_input_tokens: 600\n") == 0

    report = json.loads((tmp_path / "reports" / "cost.json").read_text())
    assert report["input_tokens_per_filing"] == 1100
    assert report["usd_per_1000_filings"] == pytest.approx((1100 * 0.10 + 30 * 0.40) / 1000)
    assert "adds about 600 input tokens" in (tmp_path / "reports" / "cost.md").read_text()

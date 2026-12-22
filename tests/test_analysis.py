"""The `errors` command: which mistakes come first, and which labels get confused."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from filing_nlp import schemas
from filing_nlp.cli import main
from filing_nlp.eval import ledger

KEYS = schemas.label_keys()
A, B, C = "item_1_01", "item_2_02", "item_5_02"


@pytest.fixture(autouse=True)
def ledger_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "ledger" / "test-evaluations.jsonl"
    monkeypatch.setattr(ledger, "LEDGER_PATH", path)
    return path


def _accession(number: int) -> str:
    return f"0000001001-23-{number:06d}"


def _write(
    folder: Path,
    filings: list[tuple[list[str], dict[str, float]]],
    thresholds: dict[str, float] | None,
    *,
    name: str = "ft",
    abstained: tuple[int, ...] = (),
    texts: dict[int, str] | None = None,
) -> Path:
    """Validation filings numbered from 1, each with its labels and the model's answers."""
    corpus = pl.DataFrame(
        [
            {
                "accession": _accession(i),
                "cik": 1001,
                "company": "Example Company",
                "acceptance_ts": datetime(2023, 5, 1, tzinfo=UTC),
                "text": (texts or {}).get(i, f"Text of filing {i}."),
                "labels": sorted(labels),
                "split": "validation",
                "heldout_company": False,
            }
            for i, (labels, _) in enumerate(filings, 1)
        ]
    )
    predictions = pl.DataFrame(
        [
            {
                "accession": _accession(i),
                "model": name,
                "model_version": f"{name}-1",
                "split": "validation",
                "abstained": i in abstained,
                **{f"prob_{key}": float(answers.get(key, 0.0)) for key in KEYS},
            }
            for i, (_, answers) in enumerate(filings, 1)
        ]
    )
    schemas.write_corpus(corpus, folder / "corpus.parquet")
    schemas.write_predictions(predictions, folder / "preds" / f"{name}.parquet")
    if thresholds is not None:
        full = {**dict.fromkeys(KEYS, 0.5), **thresholds}
        schemas.write_thresholds(full, folder / "preds" / f"{name}.thresholds.json")
    return folder


def _errors(folder: Path, *more: str, models: str = "ft", split: str = "validation") -> int:
    paths = ["--corpus", str(folder / "corpus.parquet"), "--preds", str(folder / "preds")]
    out = ["--out", str(folder / "reports")]
    return main(["errors", *paths, *out, "--models", models, "--split", split, *more])


def _report(folder: Path, name: str = "ft-validation") -> Any:
    return json.loads((folder / "reports" / f"errors-{name}.json").read_text())


def _listed(report: Any) -> list[tuple[int, str, str]]:
    return [
        (int(mistake["accession"][-6:]), mistake["label"], mistake["kind"])
        for mistake in report["mistakes"]
    ]


def test_known_mistakes_come_most_confident_first(tmp_path: Path) -> None:
    _write(
        tmp_path,
        [
            ([A], {A: 0.90}),  # right
            ([A], {A: 0.45}),  # misses A, just under 0.5: (0.5 - 0.45) / 0.5 = 0.1
            ([A], {A: 0.90, B: 0.95}),  # adds B: (0.95 - 0.5) / 0.5 = 0.9
            ([B], {B: 0.10}),  # misses B: (0.5 - 0.1) / 0.5 = 0.8
            ([A], {A: 0.80, C: 0.60}),  # adds C, threshold 0.2: (0.6 - 0.2) / 0.8 = 0.5
            ([C], {C: 0.18}),  # misses C: (0.2 - 0.18) / 0.2 = 0.1, though 1 - p is 0.82
            ([A, B], {A: 0.02, B: 0.70}),  # misses A: (0.5 - 0.02) / 0.5 = 0.96
        ],
        {C: 0.2},
    )
    assert _errors(tmp_path) == 0
    report = _report(tmp_path)
    assert _listed(report)[:4] == [
        (7, A, "missed"),
        (3, B, "added"),
        (4, B, "missed"),
        (5, C, "added"),
    ]
    assert set(_listed(report)[4:]) == {(2, A, "missed"), (6, C, "missed")}
    sure = [mistake["confidence"] for mistake in report["mistakes"]]
    assert sure == pytest.approx([0.96, 0.9, 0.8, 0.5, 0.1, 0.1])
    assert report["mistakes_in_all"] == 6
    assert report["filings"] == 7
    assert report["filings_with_a_mistake"] == 6

    first = report["mistakes"][0]
    assert first["actual"] == [A, B] and first["predicted"] == [B]
    assert (first["probability"], first["threshold"]) == (0.02, 0.5)
    assert first["snippet"] == "Text of filing 7."


def test_a_limit_keeps_the_top_and_still_counts_all(tmp_path: Path) -> None:
    filings = [([A], {A: 0.9, B: 0.51 + i / 200}) for i in range(60)]
    _write(tmp_path, filings, {})  # type: ignore[arg-type]
    assert _errors(tmp_path) == 0
    report = _report(tmp_path)
    assert len(report["mistakes"]) == 50
    assert [number for number, _, _ in _listed(report)] == list(range(60, 10, -1))
    assert report["mistakes_in_all"] == 60

    assert _errors(tmp_path, "--limit", "2") == 0
    assert [number for number, _, _ in _listed(_report(tmp_path))] == [60, 59]


def test_confused_labels_are_counted_within_a_filing(tmp_path: Path) -> None:
    _write(
        tmp_path,
        [
            ([A], {B: 0.9}),  # A taken for B
            ([A], {B: 0.8}),  # A taken for B
            ([A], {}),  # A missed, nothing instead
            ([A, C], {A: 0.9, B: 0.9}),  # C taken for B; A is right, so not confused
            ([B], {B: 0.9}),  # right
            ([B], {B: 0.9, C: 0.9}),  # C added, nothing missed
        ],
        {},
    )
    assert _errors(tmp_path) == 0
    report = _report(tmp_path)
    assert report["confused"] == [
        {"actual": A, "predicted": B, "filings": 2},
        {"actual": C, "predicted": B, "filings": 1},
    ]
    a, b = report["labels"][A], report["labels"][B]
    assert (a["filings"], a["found"], a["missed"], a["missed_with_nothing_instead"]) == (4, 1, 3, 1)
    assert a["taken_for"] == {B: 2}
    assert (b["filings"], b["found"], b["added"]) == (2, 2, 3)
    assert report["labels"][C]["added"] == 1


def test_abstentions_are_counted_but_are_not_confident_mistakes(tmp_path: Path) -> None:
    _write(tmp_path, [([A], {}), ([A], {B: 1.0})], None, name="llm", abstained=(1,))
    assert _errors(tmp_path, models="llm") == 0
    report = _report(tmp_path, "llm-validation")
    assert report["abstained"] == 1
    assert {number for number, _, _ in _listed(report)} == {2}
    assert report["confused"] == [{"actual": A, "predicted": B, "filings": 1}]
    assert report["labels"][A]["missed"] == 1


def test_equal_confidence_is_not_listed_in_filing_order(tmp_path: Path) -> None:
    """Yes or no answers are all equally sure. The first 50 by number would be a few companies."""
    _write(tmp_path, [([A], {A: 1.0, B: 1.0})] * 200, None, name="llm")
    assert _errors(tmp_path, models="llm") == 0
    numbers = [number for number, _, _ in _listed(_report(tmp_path, "llm-validation"))]
    assert max(numbers) > 150 and numbers != sorted(numbers)
    before = numbers
    assert _errors(tmp_path, models="llm") == 0
    assert [n for n, _, _ in _listed(_report(tmp_path, "llm-validation"))] == before
    page = (tmp_path / "reports" / "errors-llm-validation.md").read_text()
    assert "fixed random pick" in page


def test_the_page_shows_long_and_awkward_text_safely(tmp_path: Path) -> None:
    text = "First line\n\n# not a heading | <b>bold</b> *star* " + "word " * 200
    _write(tmp_path, [([A], {B: 0.9})], {}, texts={1: text})
    assert _errors(tmp_path) == 0
    snippet = _report(tmp_path)["mistakes"][0]["snippet"]
    assert len(snippet) <= 301 and snippet.endswith("…")
    assert "\n" not in snippet
    page = (tmp_path / "reports" / "errors-ft-validation.md").read_text()
    assert "<b>" not in page and r"\*star\*" in page
    assert "https://www.sec.gov/Archives/edgar/data/1001/000000100123000001/" in page


def test_a_model_without_mistakes_gets_a_report(tmp_path: Path) -> None:
    _write(tmp_path, [([A], {A: 0.9})], {})
    assert _errors(tmp_path) == 0
    assert _report(tmp_path)["mistakes"] == []


def test_a_missing_model_is_skipped(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write(tmp_path, [([A], {B: 0.9})], {})
    assert _errors(tmp_path, models="ft,llm") == 0
    assert "llm.parquet" in capsys.readouterr().err
    assert _errors(tmp_path, models="llm") == 1
    assert _errors(tmp_path, models="../ft") == 2


def test_test_mistakes_are_shown_only_after_a_recorded_scoring(
    corpus_path: Path,
    predictions_df: pl.DataFrame,
    tmp_path: Path,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "preds" / "ft.parquet"
    ft = predictions_df.with_columns(pl.lit("ft").alias("model"))
    schemas.write_predictions(ft, path)
    schemas.write_thresholds(dict.fromkeys(KEYS, 0.5), schemas.thresholds_path(path))
    assert corpus_path.parent == tmp_path

    assert _errors(tmp_path, split="test") == 1
    assert "filing-nlp eval" in capsys.readouterr().err
    evaluate = ["eval", "--corpus", str(corpus_path), "--preds", str(tmp_path / "preds")]
    evaluate += ["--out", str(tmp_path / "reports"), "--models", "ft"]
    # Scoring a few filings doesn't put the rest on record.
    assert main([*evaluate, "--limit", "13"]) == 0
    assert _errors(tmp_path, split="test") == 1
    assert main(evaluate) == 0
    recorded = ledger_path.read_text()
    assert not list((tmp_path / "reports").glob("errors-*"))
    assert _errors(tmp_path, split="test") == 0
    assert _report(tmp_path, "ft")["mistakes"]
    assert ledger_path.read_text() == recorded

    # Another version of the model has not been scored.
    newer = ft.with_columns(pl.lit("example-2").alias("model_version"))
    schemas.write_predictions(newer, path)
    assert _errors(tmp_path, split="test") == 1

"""Versions of the encoder compared filing by filing, and the page that quotes the counts."""

import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from filing_nlp import schemas
from filing_nlp.analysis.versions import main
from filing_nlp.eval import ledger

ROOT = Path(__file__).parents[1]
VARIANTS = ROOT / "reports" / "variants"
KEYS = schemas.label_keys()
A, B, OTHER_EVENTS = "item_1_01", "item_2_02", "item_8_01"
SHORT = "company agreement"
LONG = " ".join(f"company {number} agreement" for number in range(60))

# Text, true labels, and the probabilities of the main model, the copy and the third version.
FILINGS: list[tuple[str, list[str], tuple[dict[str, float], ...]]] = [
    (SHORT, [A], ({A: 0.9}, {A: 0.8}, {A: 0.9})),
    (SHORT, [B], ({B: 0.4}, {B: 0.4}, {B: 0.4})),
    (LONG, [A, B], ({A: 0.9}, {A: 0.9}, {A: 0.9, B: 0.9})),
    (LONG, [A], ({A: 0.9, B: 0.6}, {A: 0.9, B: 0.4}, {A: 0.9, B: 0.6, OTHER_EVENTS: 0.7})),
]
NAMES = ("ft", "ft-onnx", "ft-chunk")


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(ledger, "LEDGER_PATH", tmp_path / "ledger.jsonl")
    model = tmp_path / "model"
    shutil.copytree(ROOT / "tests" / "fixtures" / "tiny_model", model)
    (model / "training.json").write_text(json.dumps({"max_tokens": 32, "tail_tokens": 8}))
    return tmp_path


def _run(folder: Path, split: str = "validation", names: tuple[str, ...] = NAMES) -> int:
    ids = [f"0000001001-23-{number:06d}" for number in range(1, len(FILINGS) + 1)]
    corpus = pl.DataFrame(
        [
            {
                "accession": accession,
                "cik": 1001,
                "company": "Example Company",
                "acceptance_ts": datetime(2023, 5, 1, tzinfo=UTC),
                "text": text,
                "labels": labels,
                "split": split,
                "heldout_company": False,
            }
            for accession, (text, labels, _) in zip(ids, FILINGS, strict=True)
        ]
    )
    schemas.write_corpus(corpus, folder / "corpus.parquet")
    for position, name in enumerate(NAMES):
        rows = [
            {
                "accession": accession,
                "model": name,
                "model_version": f"{name}-1",
                "split": split,
                "abstained": False,
                **{f"prob_{key}": answers[position].get(key, 0.0) for key in KEYS},
            }
            for accession, (_, _, answers) in zip(ids, FILINGS, strict=True)
        ]
        path = folder / "preds" / f"{name}.parquet"
        schemas.write_predictions(pl.DataFrame(rows), path)
        schemas.write_thresholds(dict.fromkeys(KEYS, 0.5), schemas.thresholds_path(path))
    return main(
        [
            *("--corpus", str(folder / "corpus.parquet"), "--preds", str(folder / "preds")),
            *("--model-folder", str(folder / "model"), "--out", str(folder / "out")),
            *("--models", ",".join(names), "--split", split),
        ]
    )


def test_counts_worked_out_by_hand(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(folder) == 0
    report = json.loads((folder / "out" / "long-filings-validation.json").read_text())
    # The copy drops B from the last filing. The third version gives both long ones another label.
    assert report["against"]["filings_with_other_labels"] == {"ft-onnx": 1, "ft-chunk": 2}
    # Only the copy moves a probability of a short filing, 0.9 to 0.8.
    assert report["against"]["short_filings_with_other_probabilities"] == {
        "ft-onnx": 1,
        "ft-chunk": 0,
    }
    counts = {
        group: {
            name: (model["missed"], model["added"])
            for name, model in report[group]["models"].items()
        }
        for group in ("long", "short")
    }
    assert (report["long"]["filings"], report["short"]["filings"]) == (2, 2)
    assert counts["long"] == {"ft": (1, 1), "ft-onnx": (1, 0), "ft-chunk": (0, 2)}
    assert counts["short"] == {"ft": (1, 0), "ft-onnx": (1, 0), "ft-chunk": (1, 0)}
    assert report["long"]["models"]["ft-chunk"]["added_per_label"][OTHER_EVENTS] == 1
    # ft: 2 right, 1 missed, 1 added. ft-chunk: 3 right, none missed, 2 added.
    assert report["long"]["models"]["ft"]["micro_f1"] == pytest.approx(4 / 6)
    assert report["long"]["models"]["ft-chunk"]["micro_f1"] == pytest.approx(6 / 8)
    printed = capsys.readouterr().out
    assert "ft-chunk: 2 of 4 filings get other labels" in printed
    assert "| Wrong labels added | 1 | 0 | 2 |" in printed


def test_test_filings_need_an_earlier_run_and_get_no_new_one(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(folder, "test") == 1
    assert "has not been scored yet" in capsys.readouterr().err
    assert not (folder / "out").exists()
    corpus_hash = schemas.file_sha256(folder / "corpus.parquet")
    ledger.record([(name, f"{name}-1") for name in NAMES], corpus_hash, len(FILINGS))
    before = ledger.LEDGER_PATH.read_bytes()
    assert _run(folder, "test") == 0
    assert ledger.LEDGER_PATH.read_bytes() == before

    # A later run on validation leaves the file about the test split alone.
    saved = (folder / "out" / "long-filings.json").read_bytes()
    assert _run(folder, "validation") == 0
    assert (folder / "out" / "long-filings.json").read_bytes() == saved
    assert {path.name for path in (folder / "out").iterdir()} == {
        "long-filings.json",
        "long-filings-validation.json",
    }


def test_a_model_without_predictions_is_not_left_out_quietly(folder: Path) -> None:
    assert _run(folder, names=("ft", "ft-other")) == 1
    assert not (folder / "out").exists()


def _number(text: str) -> int:
    return int(text.replace(",", ""))


def _found(pattern: str, text: str) -> tuple[str, ...]:
    match = re.search(pattern, text)
    assert match, f"the page no longer says: {pattern}"
    return match.groups()


def test_the_page_quotes_the_saved_counts() -> None:
    page = (VARIANTS / "README.md").read_text(encoding="utf-8")
    saved: dict[str, Any] = json.loads((VARIANTS / "long-filings.json").read_text())
    main_model, whole = (saved["long"]["models"][name] for name in ("ft", "ft-chunk"))
    for row, key in (("Labels missed", "missed"), ("Wrong labels added", "added")):
        assert f"| {row} | {main_model[key]} | {whole[key]} |" in page
    for row, key in (("Micro F1", "micro_f1"), ("Macro F1", "macro_f1")):
        assert f"| {row} | {main_model[key]:.3f} | {whole[key]:.3f} |" in page

    changed, of = _found(r"([\d,]+) of the ([\d,]+) test filings get a different set", page)
    assert _number(changed) == saved["against"]["filings_with_other_labels"]["ft-onnx"]
    assert _number(of) == saved["filings"]
    long, short = _found(r"([\d,]+) test filings are too long .* The other ([\d,]+) get", page)
    assert (_number(long), _number(short)) == (
        saved["long"]["filings"],
        saved["short"]["filings"],
    )
    assert saved["against"]["short_filings_with_other_probabilities"]["ft-chunk"] == 0
    assert _number(_found(r"The price is ([\d,]+) more wrong labels", page)[0]) == (
        whole["added"] - main_model["added"]
    )
    assert _number(_found(r'Half of them \(([\d,]+)\) are "Other events"', page)[0]) == (
        whole["added_per_label"][OTHER_EVENTS] - main_model["added_per_label"][OTHER_EVENTS]
    )


@pytest.mark.parametrize("page", ["comparison.md", "comparison-validation.md"])
def test_the_pages_carry_the_notes_as_they_are_now(page: str) -> None:
    text = (VARIANTS / page).read_text(encoding="utf-8")
    parts = re.findall(r"## How `([\w-]+)` was run\n\n(.*?)\n\n(?=## )", text, flags=re.S)
    assert {"ft-onnx", "ft-chunk"} <= {name for name, _ in parts}
    for name, note in parts:
        assert note == (VARIANTS / f"about-{name}.md").read_text(encoding="utf-8").strip()

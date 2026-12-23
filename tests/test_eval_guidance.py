"""`eval --task guidance`: agreement with the labels given by hand."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import cohen_kappa_score, f1_score
from test_labeling import press_releases

from filing_nlp.cli import main
from filing_nlp.eval import ledger
from filing_nlp.eval.agreement import NO_ANSWER, agreement
from filing_nlp.labeling import release_list
from filing_nlp.labeling.guidance import LABELS

KEYS = tuple(LABELS)


def test_the_scores_match_an_example_worked_by_hand() -> None:
    """Ten releases, three labels.

              up  down  none  no answer | by hand
        up     3     1     0          0 |       4
        down   0     2     0          1 |       3
        none   1     0     2          0 |       3
        model  4     3     2          1 |      10

    Same label: (3 + 2 + 2) / 10 = 0.7.
    By chance: (4 x 4 + 3 x 3 + 3 x 2) / 100 = 0.31.
    Kappa: (0.7 - 0.31) / (1 - 0.31) = 0.39 / 0.69 = 0.565217...
    F1: up 6 / (4 + 4) = 0.75, down 4 / (3 + 3) = 2/3, none 4 / (3 + 2) = 0.8.
    Macro F1: (0.75 + 0.666667 + 0.8) / 3 = 0.738889
    """
    by_hand = ["up"] * 4 + ["down"] * 3 + ["none"] * 3
    model = ["up", "up", "up", "down", "down", "down", None, "up", "none", "none"]
    found = agreement(by_hand, model, ("up", "down", "none"))
    assert found.accuracy.value == pytest.approx(0.7)
    assert found.kappa is not None
    assert found.kappa.value == pytest.approx(39 / 69)
    assert found.macro_f1.value == pytest.approx((3 / 4 + 2 / 3 + 4 / 5) / 3)
    assert found.table["down"] == {"up": 0, "down": 2, "none": 0, NO_ANSWER: 1}
    down = found.per_label["down"]
    assert (down.precision, down.recall) == (pytest.approx(2 / 3), pytest.approx(2 / 3))
    assert found.kappa.low < found.kappa.value < found.kappa.high


@pytest.mark.parametrize("seed", range(20))
def test_scores_match_the_reference(seed: int) -> None:
    rng = np.random.default_rng(seed)
    size = int(rng.integers(5, 60))
    by_hand = rng.choice(KEYS[: rng.integers(2, 6)], size).tolist()
    model = [None if rng.random() < 0.1 else str(rng.choice(KEYS)) for _ in range(size)]
    found = agreement(by_hand, model, KEYS, samples=5)
    written = [label or NO_ANSWER for label in model]
    assert found.kappa is not None
    assert found.kappa.value == pytest.approx(cohen_kappa_score(by_hand, written))
    reference = f1_score(by_hand, written, labels=KEYS, average="macro", zero_division=0)
    assert found.macro_f1.value == pytest.approx(reference)


def test_kappa_without_any_variety_is_not_defined() -> None:
    assert agreement(["none"] * 5, ["none"] * 5, KEYS).kappa is None
    always_none = agreement(["none"] * 4 + ["raised"], ["none"] * 5, KEYS)
    assert always_none.kappa is not None
    assert always_none.kappa.value == pytest.approx(0)  # 80% the same, but none beyond chance


def test_the_interval_is_the_same_each_time() -> None:
    by_hand, model = ["raised", "none"] * 20, ["raised", "none", "none", "none"] * 10
    assert agreement(by_hand, model, KEYS) == agreement(by_hand, model, KEYS)


# --- the command ----------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def ledger_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "ledger" / "test-evaluations.jsonl"
    monkeypatch.setattr(ledger, "LEDGER_PATH", path)
    return path


def answered(folder: Path, labels: list[str], drawn: int = 6) -> tuple[Path, release_list.Sample]:
    path = folder / "labels.jsonl"
    sample = release_list.draw(press_releases(), drawn, seed=1)
    release_list.write_sample(sample, release_list.sample_path(path))
    answers = {
        accession: release_list.Answer(accession, label, "2026-01-01T00:00:00+00:00")
        for accession, label in zip(sample.accessions, labels, strict=False)
    }
    release_list.write_answers(answers, sample, path)
    return path, sample


HAND = ["raised", "raised", "lowered", "none", "none", "maintained"]


def predictions(
    folder: Path, accessions: list[str], labels: list[str | None], name: str = "ft-guidance"
) -> None:
    folder.mkdir(exist_ok=True)
    pl.DataFrame(
        {
            "accession": accessions,
            "model": name,
            "model_version": f"{name}-1",
            "split": "test",
            "label": labels,
        },
        schema_overrides={"label": pl.String},
    ).write_parquet(folder / f"{name}.parquet")


def evaluate(tmp_path: Path, models: str = "ft-guidance", *more: str) -> int:
    paths = ["--gold", str(tmp_path / "labels.jsonl"), "--preds", str(tmp_path / "preds")]
    paths += ["--out", str(tmp_path / "out")]
    return main(["eval", "--task", "guidance", "--models", models, *paths, *more])


def report(tmp_path: Path, name: str = "ft-guidance") -> Any:
    return json.loads((tmp_path / "out" / f"eval-guidance-{name}.json").read_text())


def test_models_are_matched_to_the_answers_by_accession(tmp_path: Path, ledger_path: Path) -> None:
    _, sample = answered(tmp_path, HAND)
    said: list[str | None] = ["raised", None, "lowered", "none", "raised", "maintained"]
    # Another order, and a release that isn't in the sample.
    predictions(
        tmp_path / "preds", [*reversed(sample.accessions), "other"], [*reversed(said), "none"]
    )
    assert evaluate(tmp_path, "llm-silver,ft-guidance") == 0
    found = report(tmp_path)
    assert (found["releases"], found["abstained"]) == (6, 1)
    assert found["accuracy"]["value"] == pytest.approx(4 / 6)
    assert found["table"]["raised"]["no answer"] == 1
    page = (tmp_path / "out" / "comparison-guidance.md").read_text()
    assert "| llm-silver | pending |" in page
    assert str(tmp_path) not in page
    (line,) = ledger_path.read_text().splitlines()
    entry = json.loads(line)
    assert (entry["model"], entry["filings"]) == ("ft-guidance", 6)
    assert entry["corpus_sha256"] == found["gold_sha256"]


def test_an_unfinished_set_says_so(tmp_path: Path) -> None:
    _, sample = answered(tmp_path, HAND[:4])
    predictions(tmp_path / "preds", sample.accessions, [*HAND])
    assert evaluate(tmp_path) == 0
    page = (tmp_path / "out" / "comparison-guidance-first-4.md").read_text()
    assert "**Not a full run.** 4 of the 6 releases" in page
    assert evaluate(tmp_path, "ft-guidance", "--limit", "2") == 0
    assert (tmp_path / "out" / "eval-guidance-ft-guidance-first-2.json").exists()


def test_practice_releases_leave_no_line(
    tmp_path: Path, ledger_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, sample = answered(tmp_path, HAND)
    listed = tmp_path / "accessions.txt"
    listed.write_text("".join(f"1001 {accession}\n" for accession in sample.accessions))
    monkeypatch.setattr(ledger, "PRACTICE_LIST", listed)
    predictions(tmp_path / "preds", sample.accessions, [*HAND])
    assert evaluate(tmp_path) == 0
    assert not ledger_path.exists()
    assert "Practice run" in (tmp_path / "out" / "comparison-guidance-practice.md").read_text()


def test_predictions_that_do_not_fit_are_refused(
    tmp_path: Path, ledger_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, sample = answered(tmp_path, HAND)
    names, folder = sample.accessions, tmp_path / "preds"
    cases: list[tuple[list[str], list[str | None], str, str]] = [
        (names[1:], [*HAND[1:]], "ft-guidance", "1 releases have no row"),
        (names, ["up", *HAND[1:]], "ft-guidance", "unknown labels"),
        ([*names, names[0]], [*HAND, "none"], "ft-guidance", "listed more than once"),
        (names, [*HAND], "another", "does not hold predictions of"),
    ]
    for accessions, labels, model, problem in cases:
        predictions(folder, accessions, labels, model)
        (folder / f"{model}.parquet").rename(folder / "ft-guidance.parquet")
        assert evaluate(tmp_path) == 1
        assert problem in capsys.readouterr().err
    assert not ledger_path.exists() and not (tmp_path / "out").exists()


def test_wrong_usage(tmp_path: Path) -> None:
    answered(tmp_path, HAND)
    assert evaluate(tmp_path) == 1  # no model has a file
    assert evaluate(tmp_path, "ft-guidance", "--split", "validation") == 2
    assert evaluate(tmp_path, "ft-guidance", "--sample-from", "ft-guidance") == 2
    assert evaluate(tmp_path, "../ft") == 2
    assert main(["eval", "--task", "guidance", "--models", "ft-guidance"]) == 2


def test_labels_with_a_gap_or_none_at_all_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, sample = answered(tmp_path, HAND)
    predictions(tmp_path / "preds", sample.accessions, [*HAND])
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[1:]))
    assert evaluate(tmp_path) == 1
    assert "has a gap" in capsys.readouterr().err
    path.write_text("")
    assert evaluate(tmp_path) == 1
    assert "no answers yet" in capsys.readouterr().err

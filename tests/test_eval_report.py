"""The `eval` command: what it scores, what it refuses, what it writes down."""

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from filing_nlp import schemas
from filing_nlp.cli import main
from filing_nlp.eval import ledger
from filing_nlp.eval.metrics import score
from filing_nlp.eval.report import quantization_check
from filing_nlp.eval.rows import scored_rows
from filing_nlp.models import tfidf

IS_TEST = pl.col("split") == "test"


@pytest.fixture(autouse=True)
def ledger_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Never the real ledger. The made-up corpus counts as real unless a test says otherwise."""
    path = tmp_path / "ledger" / "test-evaluations.jsonl"
    monkeypatch.setattr(ledger, "LEDGER_PATH", path)
    return path


@pytest.fixture
def preds(predictions_df: pl.DataFrame, tmp_path: Path) -> Path:
    """`ft` with probabilities and thresholds, and `llm` with yes or no and one abstention."""
    folder = tmp_path / "preds"
    probs = schemas.prob_columns()
    fine_tuned = predictions_df.with_columns(
        pl.lit("ft").alias("model"), pl.lit("ft-abc").alias("model_version"), abstained=False
    )
    schemas.write_predictions(fine_tuned, folder / "ft.parquet")
    schemas.write_thresholds(
        dict.fromkeys(schemas.label_keys(), 0.5), folder / "ft.thresholds.json"
    )
    # The second test filing, because the first is already answered wrong.
    abstains = pl.col("accession") == predictions_df.filter(IS_TEST)["accession"][1]
    yes_or_no = predictions_df.with_columns(
        pl.lit("llm").alias("model"),
        pl.lit("llm-1").alias("model_version"),
        abstains.alias("abstained"),
        *(
            pl.when(abstains).then(0.0).otherwise((pl.col(p) >= 0.5).cast(pl.Float64)).alias(p)
            for p in probs
        ),
    )
    schemas.write_predictions(yes_or_no, folder / "llm.parquet")
    return folder


def _eval(corpus: Path, preds: Path, out: Path, models: str, *more: str) -> int:
    paths = ["--corpus", str(corpus), "--preds", str(preds), "--out", str(out)]
    return main(["eval", *paths, "--models", models, *more])


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _ledger(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_eval_writes_a_report_per_model_and_a_comparison(
    corpus_path: Path, preds: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "reports"
    assert _eval(corpus_path, preds, out, "tfidf,llm,ft") == 0
    names = ["comparison.md", "eval-ft.json", "eval-llm.json", "eval-tfidf.json"]
    assert sorted(path.name for path in out.iterdir()) == names
    printed = capsys.readouterr().out
    assert all(name in printed for name in names)

    table = (out / "comparison.md").read_text(encoding="utf-8")
    assert "## All companies" in table and "## Unseen companies" in table
    assert "pending" not in table
    assert str(tmp_path) not in table  # results are published; local folders are not


def test_the_report_holds_the_scores_of_all_and_of_unseen_companies(
    corpus_df: pl.DataFrame, corpus_path: Path, preds: Path, tmp_path: Path
) -> None:
    assert _eval(corpus_path, preds, tmp_path / "r", "ft") == 0
    report = _json(tmp_path / "r" / "eval-ft.json")
    rows = scored_rows(corpus_df, schemas.read_predictions(preds / "ft.parquet"), "test")
    for group, chosen in (
        ("all_companies", np.ones(len(rows.truth), dtype=bool)),
        ("unseen_companies", rows.heldout_company),
    ):
        expected = score(rows.truth[chosen], rows.probs[chosen] >= 0.5, schemas.label_keys())
        got = report[group]
        assert got["filings"] == expected.filings == chosen.sum()
        assert got["macro_f1"]["value"] == pytest.approx(expected.macro_f1)
        assert got["macro_f1"]["low"] <= got["macro_f1"]["value"] <= got["macro_f1"]["high"]
        assert got["micro_f1"]["value"] == pytest.approx(expected.micro_f1)
        assert got["subset_accuracy"]["value"] == pytest.approx(expected.subset_accuracy)
        for key, label in expected.per_label.items():
            assert got["per_label"][key]["f1"] == pytest.approx(label.f1)
            assert got["per_label"][key]["support"] == label.support
    assert report["unseen_companies"]["filings"] < report["all_companies"]["filings"]
    assert report["model_version"] == "ft-abc"
    assert report["split"] == "test"
    assert report["corpus_sha256"] == schemas.file_sha256(corpus_path)
    assert report["bootstrap"] == {"samples": 1000, "seed": 13, "level": 0.95}


def test_calibration_is_not_applicable_to_yes_or_no_answers(
    corpus_path: Path, preds: Path, tmp_path: Path
) -> None:
    assert _eval(corpus_path, preds, tmp_path / "r", "llm,ft") == 0
    llm, ft = _json(tmp_path / "r" / "eval-llm.json"), _json(tmp_path / "r" / "eval-ft.json")
    assert llm["all_companies"]["calibration_error"] == "not applicable"
    # Every probability is 0.9 or 0.1, so the error is a real number above zero.
    assert 0 < ft["all_companies"]["calibration_error"]["mean"] < 1
    table = (tmp_path / "r" / "comparison.md").read_text()
    assert next(line for line in table.splitlines() if line.startswith("| llm")).count(
        "not applicable"
    )


def test_abstentions_are_counted_and_cost_recall(
    corpus_path: Path, preds: Path, tmp_path: Path
) -> None:
    assert _eval(corpus_path, preds, tmp_path / "r", "llm,ft") == 0
    llm, ft = _json(tmp_path / "r" / "eval-llm.json"), _json(tmp_path / "r" / "eval-ft.json")
    assert llm["all_companies"]["abstained"] == 1
    assert ft["all_companies"]["abstained"] == 0
    assert llm["all_companies"]["filings"] == ft["all_companies"]["filings"]
    # They answer alike everywhere else.
    assert llm["all_companies"]["micro_recall"] < ft["all_companies"]["micro_recall"]


def test_a_missing_model_is_pending(
    corpus_path: Path, preds: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (preds / "llm.parquet").unlink()
    (preds / "ft.parquet").unlink()
    assert _eval(corpus_path, preds, tmp_path / "r", "tfidf,llm,ft") == 0
    lines = (tmp_path / "r" / "comparison.md").read_text().splitlines()
    assert [line for line in lines if line.startswith("| llm | pending |")]
    assert [line for line in lines if line.startswith("| ft | pending |")]
    assert not (tmp_path / "r" / "eval-ft.json").exists()
    assert "ft.parquet" in capsys.readouterr().err


def test_only_missing_models_is_a_failure(corpus_path: Path, preds: Path, tmp_path: Path) -> None:
    assert _eval(corpus_path, preds, tmp_path / "r", "nothing,here") == 1
    assert not (tmp_path / "r").exists()


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_missing_or_extra_rows_are_refused_and_nothing_is_written(
    change: str,
    corpus_path: Path,
    preds: Path,
    tmp_path: Path,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = preds / "ft.parquet"
    whole = schemas.read_predictions(path)
    test_rows = whole.filter(IS_TEST)
    if change == "missing":
        changed = whole.filter(pl.col("accession") != test_rows["accession"][0])
    else:
        extra = test_rows.head(1).with_columns(pl.lit("0000009999-24-000001").alias("accession"))
        changed = pl.concat([whole, extra])
    schemas.write_predictions(changed, path)

    assert _eval(corpus_path, preds, tmp_path / "r", "llm,ft") == 1
    assert "ft" in capsys.readouterr().err
    assert not (tmp_path / "r").exists()
    assert _ledger(ledger_path) == []


def test_probabilities_without_thresholds_are_refused(
    corpus_path: Path, preds: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (preds / "ft.thresholds.json").unlink()
    assert _eval(corpus_path, preds, tmp_path / "r", "ft") == 1
    assert "ft.thresholds.json" in capsys.readouterr().err


def test_a_file_of_another_model_is_refused(
    corpus_path: Path,
    preds: Path,
    tmp_path: Path,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (preds / "ft.parquet").write_bytes((preds / "llm.parquet").read_bytes())
    assert _eval(corpus_path, preds, tmp_path / "r", "ft") == 1
    message = capsys.readouterr().err
    assert "ft.parquet" in message and "'llm'" in message
    assert not (tmp_path / "r").exists()
    assert _ledger(ledger_path) == []


def test_a_limited_run_says_so(corpus_path: Path, preds: Path, tmp_path: Path) -> None:
    assert _eval(corpus_path, preds, tmp_path / "r", "ft", "--limit", "1") == 0
    page = (tmp_path / "r" / "comparison-first-1.md").read_text()
    assert page.startswith("# Model comparison on the first 1 filing of the test split")
    assert "None among these filings." in page  # the first one is from a company in train
    assert "None in this split" not in page
    assert _json(tmp_path / "r" / "eval-ft-first-1.json")["limit"] == 1

    # A limit that leaves nothing out is a full run.
    assert _eval(corpus_path, preds, tmp_path / "full", "ft", "--limit", "14") == 0
    assert (
        (tmp_path / "full" / "comparison.md")
        .read_text()
        .startswith("# Model comparison on the test split")
    )
    assert _json(tmp_path / "full" / "eval-ft.json")["limit"] is None


# The ledger


def test_every_scoring_of_the_test_split_is_recorded(
    corpus_path: Path, preds: Path, tmp_path: Path, ledger_path: Path
) -> None:
    assert _eval(corpus_path, preds, tmp_path / "r", "llm,ft") == 0
    first = _ledger(ledger_path)
    assert [entry["model"] for entry in first] == ["llm", "ft"]
    assert [entry["model_version"] for entry in first] == ["llm-1", "ft-abc"]
    for entry in first:
        assert entry["corpus_sha256"] == schemas.file_sha256(corpus_path)
        assert entry["filings"] == 14
        assert entry["time"].endswith("+00:00")
        assert set(entry) >= {"commit", "uncommitted_changes"}

    # Another folder for the reports does not hide a run.
    assert _eval(corpus_path, preds, tmp_path / "elsewhere", "ft") == 0
    assert _ledger(ledger_path)[:2] == first
    assert len(_ledger(ledger_path)) == 3
    table = (tmp_path / "elsewhere" / "comparison.md").read_text()
    assert "ft: 2 runs, 1 version" in table
    assert _json(tmp_path / "elsewhere" / "eval-ft.json")["test_runs"] == 2


def test_other_splits_are_not_recorded(
    corpus_path: Path, preds: Path, tmp_path: Path, ledger_path: Path
) -> None:
    out = tmp_path / "r"
    assert _eval(corpus_path, preds, out, "tfidf,ft", "--split", "validation") == 0
    assert _ledger(ledger_path) == []
    names = sorted(path.name for path in out.iterdir())
    assert names == [
        "comparison-validation.md",
        "eval-ft-validation.json",
        "eval-tfidf-validation.json",
    ]
    assert "tuned on these filings" in (out / "comparison-validation.md").read_text()


def test_the_committed_test_filings_are_practice(
    corpus_df: pl.DataFrame,
    corpus_path: Path,
    preds: Path,
    tmp_path: Path,
    ledger_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    practice = tmp_path / "accessions.txt"
    monkeypatch.setattr(ledger, "PRACTICE_LIST", practice)
    known = corpus_df.filter(IS_TEST).select("cik", "accession").rows()
    practice.write_text("".join(f"{cik} {accession}\n" for cik, accession in known))
    assert _eval(corpus_path, preds, tmp_path / "r", "ft") == 0
    assert _ledger(ledger_path) == []
    assert _json(tmp_path / "r" / "eval-ft-practice.json")["practice"] is True
    assert "Practice run" in (tmp_path / "r" / "comparison-practice.md").read_text()

    # One filing from outside that list makes it a real run.
    practice.write_text("".join(f"{cik} {accession}\n" for cik, accession in known[1:]))
    assert _eval(corpus_path, preds, tmp_path / "r", "ft", "--limit", "3") == 0
    assert [entry["filings"] for entry in _ledger(ledger_path)] == [3]
    assert (tmp_path / "r" / "eval-ft-first-3.json").exists()


def test_the_real_practice_list_is_the_committed_filings() -> None:
    listed = ledger.practice_accessions()
    assert len(listed) == 50
    assert ledger.is_practice(sorted(listed)[:10])
    assert not ledger.is_practice([*sorted(listed)[:10], "0000009999-24-000001"])


def test_an_unreadable_practice_list_means_real(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ledger, "PRACTICE_LIST", tmp_path / "gone.txt")
    assert not ledger.is_practice(["0000009999-24-000001"])


def test_a_run_says_whether_the_code_was_committed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert ledger.current_commit() == (None, None)  # not a repository

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "comparison.md").write_text("results")
    assert ledger.current_commit()[1] is False
    (tmp_path / "new_module.py").write_text("x = 1")
    assert ledger.current_commit()[1] is True


# Differences


def _row(table: str, start: str) -> str:
    return next(line for line in table.splitlines() if line.startswith(start))


def test_a_model_against_a_copy_of_itself_is_no_clear_difference(
    corpus_path: Path, preds: Path, tmp_path: Path
) -> None:
    copy = schemas.read_predictions(preds / "ft.parquet").with_columns(model=pl.lit("copy"))
    schemas.write_predictions(copy, preds / "copy.parquet")
    (preds / "copy.thresholds.json").write_bytes((preds / "ft.thresholds.json").read_bytes())
    assert _eval(corpus_path, preds, tmp_path / "r", "ft,copy") == 0
    table = (tmp_path / "r" / "comparison.md").read_text()
    assert "0.000 (0.000 to 0.000)" in _row(table, "| copy minus ft |")
    assert "no clear difference" in _row(table, "| copy minus ft |")


def test_a_clear_gap_names_the_better_model(
    corpus_df: pl.DataFrame, corpus_path: Path, preds: Path, tmp_path: Path
) -> None:
    ft = schemas.read_predictions(preds / "ft.parquet")
    truth = dict(corpus_df.select("accession", "labels").iter_rows())
    for name, right in (("good", 1.0), ("bad", 0.0)):
        columns = [
            pl.Series(
                f"prob_{key}",
                [right if key in truth[a] else 1 - right for a in ft["accession"]],
            )
            for key in schemas.label_keys()
        ]
        table = ft.with_columns(pl.lit(name).alias("model"), *columns)
        schemas.write_predictions(table, preds / f"{name}.parquet")
    assert _eval(corpus_path, preds, tmp_path / "r", "bad,good") == 0
    assert "good scores higher" in _row(
        (tmp_path / "r" / "comparison.md").read_text(), "| good minus bad |"
    )
    assert _eval(corpus_path, preds, tmp_path / "r", "good,bad") == 0
    assert "good scores higher" in _row(
        (tmp_path / "r" / "comparison.md").read_text(), "| bad minus good |"
    )


# Wrong usage


@pytest.mark.parametrize("models", ["../ft", "ft,ft", "FT"])
def test_model_names_must_be_plain_and_listed_once(
    models: str, corpus_path: Path, preds: Path, tmp_path: Path
) -> None:
    assert _eval(corpus_path, preds, tmp_path / "r", models) == 2


def test_the_guidance_task_scores_the_listed_test_releases_only(
    corpus_path: Path, preds: Path, tmp_path: Path
) -> None:
    more = ["--task", "guidance", "--split", "validation"]
    assert _eval(corpus_path, preds, tmp_path / "r", "ft", *more) == 2


def test_a_missing_corpus_is_a_plain_message(
    preds: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _eval(tmp_path / "none.parquet", preds, tmp_path / "r", "ft") == 1
    assert "none.parquet" in capsys.readouterr().err


# The baseline on the start of each text


def test_the_baseline_can_be_scored_on_the_first_characters_only(
    corpus_df: pl.DataFrame, corpus_path: Path, preds: Path, tmp_path: Path
) -> None:
    out = tmp_path / "r"
    assert _eval(corpus_path, preds, out, "tfidf,tfidf-first-30") == 0
    report = _json(out / "eval-tfidf-first-30.json")
    # Every made-up filing starts with a name and a date, so the start says nothing.
    whole = _json(out / "eval-tfidf.json")["all_companies"]["macro_f1"]["value"]
    assert report["all_companies"]["macro_f1"]["value"] < whole
    written = schemas.read_predictions(preds / "tfidf-first-30.parquet")
    assert written["model"].unique().to_list() == ["tfidf-first-30"]
    expected = tfidf.fit(corpus_df, first_chars=30)
    assert report["model_version"] == expected.version
    assert report["thresholds"] == expected.thresholds

    page = (out / "comparison.md").read_text()
    assert "`tfidf-first-30` reads only the first 30 characters" in page
    assert _eval(corpus_path, preds, out, "tfidf") == 0
    assert "reads only the first" not in (out / "comparison.md").read_text()


def test_the_baseline_needs_at_least_one_character(
    corpus_path: Path, preds: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _eval(corpus_path, preds, tmp_path / "r", "tfidf-first-0") == 1
    assert "first_chars must be positive" in capsys.readouterr().err


# A sample of the split


def _keep(path: Path, accessions: list[str]) -> None:
    kept = schemas.read_predictions(path).filter(pl.col("accession").is_in(accessions))
    schemas.write_predictions(kept, path)


def test_every_model_is_scored_on_exactly_the_sampled_filings(
    corpus_df: pl.DataFrame,
    corpus_path: Path,
    preds: Path,
    tmp_path: Path,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Scattered through the split and out of order in the file.
    test = corpus_df.filter(IS_TEST)
    chosen = [test["accession"][i] for i in (12, 1, 6, 9, 4)]
    _keep(preds / "llm.parquet", chosen)
    whole_ft = schemas.read_predictions(preds / "ft.parquet")

    assert _eval(corpus_path, preds, tmp_path / "r", "tfidf,ft,llm", "--sample-from", "llm") == 0
    assert "5 of 14 test filings" in capsys.readouterr().out
    names = sorted(path.name for path in (tmp_path / "r").iterdir())
    assert names == [
        "comparison-sample-5.md",
        "eval-ft-sample-5.json",
        "eval-llm-sample-5.json",
        "eval-tfidf-sample-5.json",
    ]
    # Scored by hand on those filings alone.
    only = corpus_df.filter(pl.col("accession").is_in(chosen))
    rows = scored_rows(only, whole_ft.filter(pl.col("accession").is_in(chosen)), "test")
    expected = score(rows.truth, rows.probs >= 0.5, schemas.label_keys())
    ft = _json(tmp_path / "r" / "eval-ft-sample-5.json")
    assert ft["sample"] == {"chosen_by": "llm", "filings": 5, "of": 14}
    assert ft["all_companies"]["filings"] == 5
    assert ft["all_companies"]["macro_f1"]["value"] == pytest.approx(expected.macro_f1)
    for name in ("tfidf", "llm"):
        other = _json(tmp_path / "r" / f"eval-{name}-sample-5.json")["all_companies"]
        for key, label in other["per_label"].items():
            assert label["support"] == expected.per_label[key].support

    page = (tmp_path / "r" / "comparison-sample-5.md").read_text()
    assert page.startswith("# Model comparison on a sample of 5 filings of the test split")
    assert "the 5 of 14 filings that `llm` has answers for" in page
    assert "| llm minus ft |" in page
    assert [entry["filings"] for entry in _ledger(ledger_path)] == [5, 5, 5]


def test_a_partial_file_is_still_refused_without_the_option(
    corpus_df: pl.DataFrame, corpus_path: Path, preds: Path, tmp_path: Path, ledger_path: Path
) -> None:
    chosen = corpus_df.filter(IS_TEST)["accession"].to_list()[:5]
    _keep(preds / "llm.parquet", chosen)
    assert _eval(corpus_path, preds, tmp_path / "r", "ft,llm") == 1
    assert _ledger(ledger_path) == []
    # Only the model that chose the sample may leave filings out.
    _keep(preds / "ft.parquet", chosen)
    assert _eval(corpus_path, preds, tmp_path / "r", "tfidf,ft,llm", "--sample-from", "llm") == 1
    assert _ledger(ledger_path) == []


def test_a_sample_with_a_filing_from_elsewhere_is_refused(
    corpus_path: Path, preds: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    llm = schemas.read_predictions(preds / "llm.parquet").filter(IS_TEST).head(3)
    stranger = llm.head(1).with_columns(accession=pl.lit("0000009999-24-000001"))
    schemas.write_predictions(pl.concat([llm, stranger]), preds / "llm.parquet")
    assert _eval(corpus_path, preds, tmp_path / "r", "tfidf,ft,llm", "--sample-from", "llm") == 1
    assert "0000009999-24-000001" in capsys.readouterr().err


def test_a_sample_that_leaves_nothing_out_is_a_full_run(
    corpus_path: Path, preds: Path, tmp_path: Path
) -> None:
    assert _eval(corpus_path, preds, tmp_path / "r", "tfidf,ft,llm", "--sample-from", "llm") == 0
    assert _json(tmp_path / "r" / "eval-llm.json")["sample"] is None
    assert "sample" not in (tmp_path / "r" / "comparison.md").read_text().splitlines()[0]


def test_the_sample_needs_a_listed_model_with_answers(
    corpus_path: Path, preds: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _eval(corpus_path, preds, tmp_path / "r", "tfidf,ft,llm", "--sample-from", "other") == 2
    assert (
        _eval(
            corpus_path,
            preds,
            tmp_path / "r",
            "tfidf,ft,llm",
            "--sample-from",
            "llm",
            "--limit",
            "3",
        )
        == 2
    )
    _keep(
        preds / "llm.parquet",
        schemas.read_predictions(preds / "llm.parquet").filter(~IS_TEST)["accession"].to_list(),
    )
    assert _eval(corpus_path, preds, tmp_path / "r", "tfidf,ft,llm", "--sample-from", "llm") == 1
    assert "llm has no predictions for test filings" in capsys.readouterr().err
    (preds / "llm.parquet").unlink()
    assert _eval(corpus_path, preds, tmp_path / "r", "tfidf,ft,llm", "--sample-from", "llm") == 1
    assert not (tmp_path / "r").exists()


# --- how a model was run --------------------------------------------------------------------


def test_the_page_says_how_a_model_was_run(corpus_path: Path, preds: Path, tmp_path: Path) -> None:
    out = tmp_path / "r"
    out.mkdir()
    (out / "about-llm.md").write_text("Version `llm-1`, asked through a command-line client.\n")
    assert _eval(corpus_path, preds, out, "llm,ft") == 0
    page = (out / "comparison.md").read_text(encoding="utf-8")
    assert "## How `llm` was run\n\nVersion `llm-1`, asked through" in page
    assert "How `ft` was run" not in page


def test_notes_on_another_version_are_left_out(
    corpus_path: Path, preds: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "r"
    out.mkdir()
    (out / "about-llm.md").write_text("Version `llm-0`, asked in another way.\n")
    assert _eval(corpus_path, preds, out, "llm") == 0
    assert "asked in another way" not in (out / "comparison.md").read_text(encoding="utf-8")
    assert "is not about llm-1" in capsys.readouterr().err


def _quantized(preds: Path, predictions_df: pl.DataFrame, wrong: int) -> None:
    """`ft-onnx`, the same answers as `ft` except for one label in this many test filings."""
    test = predictions_df.filter(IS_TEST)["accession"].to_list()
    column = schemas.prob_columns()[0]
    changed = pl.col("accession").is_in(test[:wrong])
    schemas.write_predictions(
        predictions_df.with_columns(
            pl.lit("ft-onnx").alias("model"),
            pl.lit("ft-onnx-abc").alias("model_version"),
            pl.when(changed).then(1 - pl.col(column)).otherwise(pl.col(column)).alias(column),
            abstained=False,
        ),
        preds / "ft-onnx.parquet",
    )
    thresholds = (preds / "ft.thresholds.json").read_text()
    (preds / "ft-onnx.thresholds.json").write_text(thresholds)


def test_a_smaller_model_that_loses_nothing_passes(
    corpus_path: Path,
    preds: Path,
    predictions_df: pl.DataFrame,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _quantized(preds, predictions_df, wrong=0)
    assert _eval(corpus_path, preds, tmp_path / "r", "ft,ft-onnx") == 0
    assert "ft-onnx against ft: macro F1 0.00 points, passes" in capsys.readouterr().out


def test_a_smaller_model_that_loses_a_point_fails_after_writing_the_reports(
    corpus_path: Path,
    preds: Path,
    predictions_df: pl.DataFrame,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _quantized(preds, predictions_df, wrong=100)
    assert _eval(corpus_path, preds, tmp_path / "r", "ft-onnx,ft") == 1
    found = {
        name: _json(tmp_path / "r" / f"eval-{name}.json")["all_companies"]["macro_f1"]["value"]
        for name in ("ft", "ft-onnx")
    }
    assert found["ft"] - found["ft-onnx"] >= 0.01
    points = 100 * (found["ft-onnx"] - found["ft"])
    assert f"ft-onnx against ft: macro F1 {points:+.2f} points, fails" in capsys.readouterr().out


@pytest.mark.parametrize(("loss", "passes"), [(0.0099, True), (0.01, False), (-0.05, True)])
def test_the_limit_is_one_point(loss: float, passes: bool) -> None:
    assert quantization_check({"ft": 0.85, "ft-onnx": 0.85 - loss})[0][1] is passes


def test_each_smaller_model_is_compared_with_its_own_original() -> None:
    values = {"ft": 0.9, "ft-chunk": 0.8, "ft-onnx-chunk": 0.795, "llm-onnx": 0.1}
    [(line, passes)] = quantization_check(values)
    assert passes and line.startswith("ft-onnx-chunk against ft-chunk: macro F1 -0.50 points")

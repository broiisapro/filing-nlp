"""`eval --task guidance`: agreement with a language model's labels, or with a person's."""

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import cohen_kappa_score, f1_score
from test_labeling import press_releases

from filing_nlp.cli import main
from filing_nlp.corpus import guidance as releases_file
from filing_nlp.eval import guidance, keyword_rule, ledger
from filing_nlp.eval.agreement import NO_ANSWER, agreement
from filing_nlp.eval.metrics import BOOTSTRAP_SEED
from filing_nlp.labeling import release_list
from filing_nlp.labeling.guidance import LABELS
from filing_nlp.labeling.model_labels import FILE_NAME, read_model_labels
from filing_nlp.llm import silver

KEYS = tuple(LABELS)


def test_the_scores_match_a_worked_example() -> None:
    """Ten releases, three labels.

              up  down  none  no answer | given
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
    given = ["up"] * 4 + ["down"] * 3 + ["none"] * 3
    model = ["up", "up", "up", "down", "down", "down", None, "up", "none", "none"]
    found = agreement(given, model, ("up", "down", "none"))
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
    given = rng.choice(KEYS[: rng.integers(2, 6)], size).tolist()
    model = [None if rng.random() < 0.1 else str(rng.choice(KEYS)) for _ in range(size)]
    found = agreement(given, model, KEYS, samples=5)
    written = [label or NO_ANSWER for label in model]
    assert found.kappa is not None
    assert found.kappa.value == pytest.approx(cohen_kappa_score(given, written))
    reference = f1_score(given, written, labels=KEYS, average="macro", zero_division=0)
    assert found.macro_f1.value == pytest.approx(reference)


def test_kappa_without_any_variety_is_not_defined() -> None:
    assert agreement(["none"] * 5, ["none"] * 5, KEYS).kappa is None
    always_none = agreement(["none"] * 4 + ["raised"], ["none"] * 5, KEYS)
    assert always_none.kappa is not None
    assert always_none.kappa.value == pytest.approx(0)  # 80% the same, but none beyond chance


def test_the_interval_is_the_same_each_time() -> None:
    given, model = ["raised", "none"] * 20, ["raised", "none", "none", "none"] * 10
    assert agreement(given, model, KEYS) == agreement(given, model, KEYS)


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


GIVEN = ["raised", "raised", "lowered", "none", "none", "maintained"]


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
    paths = ["--labels", str(tmp_path / "labels.jsonl"), "--preds", str(tmp_path / "preds")]
    paths += ["--out", str(tmp_path / "out")]
    return main(["eval", "--task", "guidance", "--models", models, *paths, *more])


def report(tmp_path: Path, name: str = "ft-guidance") -> Any:
    return json.loads((tmp_path / "out" / f"eval-guidance-{name}.json").read_text())


def test_models_are_matched_to_the_answers_by_accession(tmp_path: Path, ledger_path: Path) -> None:
    _, sample = answered(tmp_path, GIVEN)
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
    assert entry["corpus_sha256"] == found["labels_sha256"]


def test_an_unfinished_set_says_so(tmp_path: Path) -> None:
    _, sample = answered(tmp_path, GIVEN[:4])
    predictions(tmp_path / "preds", sample.accessions, [*GIVEN])
    assert evaluate(tmp_path) == 0
    page = (tmp_path / "out" / "comparison-guidance-first-4.md").read_text()
    assert "**Not a full run.** 4 of the 6 releases" in page
    assert evaluate(tmp_path, "ft-guidance", "--limit", "2") == 0
    assert (tmp_path / "out" / "eval-guidance-ft-guidance-first-2.json").exists()


def test_practice_releases_leave_no_line(
    tmp_path: Path, ledger_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, sample = answered(tmp_path, GIVEN)
    listed = tmp_path / "accessions.txt"
    listed.write_text("".join(f"1001 {accession}\n" for accession in sample.accessions))
    monkeypatch.setattr(ledger, "PRACTICE_LIST", listed)
    predictions(tmp_path / "preds", sample.accessions, [*GIVEN])
    assert evaluate(tmp_path) == 0
    assert not ledger_path.exists()
    assert "Practice run" in (tmp_path / "out" / "comparison-guidance-practice.md").read_text()


def test_predictions_that_do_not_fit_are_refused(
    tmp_path: Path, ledger_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, sample = answered(tmp_path, GIVEN)
    names, folder = sample.accessions, tmp_path / "preds"
    cases: list[tuple[list[str], list[str | None], str, str]] = [
        (names[1:], [*GIVEN[1:]], "ft-guidance", "1 releases have no row"),
        (names, ["up", *GIVEN[1:]], "ft-guidance", "unknown labels"),
        ([*names, names[0]], [*GIVEN, "none"], "ft-guidance", "listed more than once"),
        (names, [*GIVEN], "another", "does not hold predictions of"),
    ]
    for accessions, labels, model, problem in cases:
        predictions(folder, accessions, labels, model)
        (folder / f"{model}.parquet").rename(folder / "ft-guidance.parquet")
        assert evaluate(tmp_path) == 1
        assert problem in capsys.readouterr().err
    assert not ledger_path.exists() and not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("model", "version"),
    [
        ("llm-silver", "llm-mock-0123456789ab"),
        ("llm-silver", "llm-made-up-0123456789ab"),
        ("ft-guidance-made-up", "ft-0123456789ab"),
    ],
)
def test_made_up_answers_are_not_scored(
    tmp_path: Path,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
    model: str,
    version: str,
) -> None:
    _, sample = answered(tmp_path, GIVEN)
    predictions(tmp_path / "preds", sample.accessions, [*GIVEN], model)
    path = tmp_path / "preds" / f"{model}.parquet"
    pl.read_parquet(path).with_columns(model_version=pl.lit(version)).write_parquet(path)

    # The baseline asked for beside it is not scored either: nothing is half done.
    assert evaluate(tmp_path, f"most-common,{model}") == 1

    assert f"the answers of {model} are made up" in capsys.readouterr().err
    assert not ledger_path.exists() and not (tmp_path / "out").exists()


def test_the_file_of_a_mock_run_is_not_scored(
    tmp_path: Path,
    ledger_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path, _ = answered(tmp_path, GIVEN)
    releases_file.write_releases(press_releases(), tmp_path / "guidance.parquet")
    monkeypatch.setattr(silver, "LIST_PATH", release_list.sample_path(path))
    command = ["predict-llm", "--task", "guidance", "--split", "test", "--mode", "mock"]
    command += ["--corpus", str(tmp_path / "guidance.parquet")]
    assert main([*command, "--out", str(tmp_path / "preds" / "llm-silver.parquet")]) == 0

    assert evaluate(tmp_path, "llm-silver") == 1

    assert "the answers of llm-silver are made up" in capsys.readouterr().err
    assert not ledger_path.exists() and not (tmp_path / "out").exists()


def test_the_answers_of_a_model_are_scored(tmp_path: Path, ledger_path: Path) -> None:
    _, sample = answered(tmp_path, GIVEN)
    predictions(tmp_path / "preds", sample.accessions, [*GIVEN], "llm-silver")
    path = tmp_path / "preds" / "llm-silver.parquet"
    given = pl.read_parquet(path).with_columns(model_version=pl.lit("llm-0123456789ab"))
    given.write_parquet(path)

    assert evaluate(tmp_path, "llm-silver") == 0

    assert len(ledger_path.read_text().splitlines()) == 1


def test_wrong_usage(tmp_path: Path) -> None:
    answered(tmp_path, GIVEN)
    assert evaluate(tmp_path) == 1  # no model has a file
    assert evaluate(tmp_path, "ft-guidance", "--split", "validation") == 2
    assert evaluate(tmp_path, "ft-guidance", "--sample-from", "ft-guidance") == 2
    assert evaluate(tmp_path, "../ft") == 2


def test_labels_with_a_gap_or_none_at_all_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, sample = answered(tmp_path, GIVEN)
    predictions(tmp_path / "preds", sample.accessions, [*GIVEN])
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[1:]))
    assert evaluate(tmp_path) == 1
    assert "has a gap" in capsys.readouterr().err
    path.write_text("")
    assert evaluate(tmp_path) == 1
    assert "no answers yet" in capsys.readouterr().err


# --- labels made by a language model --------------------------------------------------------

# For each release: the label, what the first pass said, what the second said.
MADE: list[tuple[str, str | None, str | None]] = [
    ("raised", "raised", "raised"),
    ("raised", "raised", "maintained"),
    ("lowered", "lowered", "lowered"),
    ("none", "initiated", "none"),
    ("none", None, "initiated"),
    ("maintained", "maintained", "maintained"),
    ("maintained", "none", "maintained"),
]


def made_labels(folder: Path, **changes: Any) -> tuple[Path, release_list.Sample]:
    """The labels in `MADE`. `changes` go into the first line."""
    path = folder / FILE_NAME
    sample = release_list.draw(press_releases(), len(MADE), seed=1)
    release_list.write_sample(sample, release_list.sample_path(path))
    lines = [
        {
            "accession": accession,
            "label": label,
            "labelled_by": "language model",
            "settled": first is None or first != second,
            "reason": "It says so.",
            "first_label": first,
            "first_reason": first and "It says so.",
            "second_label": second,
            "second_reason": second and "It says so.",
        }
        for accession, (label, first, second) in zip(sample.accessions, MADE, strict=True)
    ]
    lines[0] |= changes
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path, sample


def rule_answers(
    folder: Path, accessions: list[str], labels: list[str], rule: str = keyword_rule.RULE
) -> Path:
    path = folder / "rule.jsonl"
    rows = zip(accessions, labels, strict=True)
    path.write_text(
        "".join(json.dumps({"accession": a, "label": x, "rule": rule}) + "\n" for a, x in rows)
    )
    return path


def evaluate_made(tmp_path: Path, models: str, *more: str) -> int:
    paths = ["--labels", str(tmp_path / FILE_NAME), "--preds", str(tmp_path / "preds")]
    paths += ["--out", str(tmp_path / "out")]
    return main(["eval", "--task", "guidance", "--models", models, *paths, *more])


def test_baselines_are_scored_without_a_predictions_file(
    tmp_path: Path,
    ledger_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Given: 2 raised, 1 lowered, 2 none, 2 maintained. Of the equally common ones the first in
    the list of labels is taken, so always `raised` is right for 2 of 7. The rule is wrong for
    the second and fifth release only: 5 of 7."""
    _, sample = made_labels(tmp_path)
    said = ["raised", "none", "lowered", "none", "raised", "maintained", "maintained"]
    answers = rule_answers(tmp_path, sample.accessions, said)
    monkeypatch.setattr(keyword_rule, "ANSWERS", answers)

    assert evaluate_made(tmp_path, "most-common,keyword-rule") == 0

    common, rule = report(tmp_path, "most-common"), report(tmp_path, "keyword-rule")
    assert common["model_version"] == "always-raised"
    assert common["accuracy"]["value"] == pytest.approx(2 / 7)
    assert common["kappa"] == {"value": 0, "low": 0, "high": 0}
    assert rule["accuracy"]["value"] == pytest.approx(5 / 7)
    assert rule["model_version"] == f"rule-{keyword_rule.RULE}"
    assert {common["labelled_by"], rule["labelled_by"]} == {"language model"}
    assert len(ledger_path.read_text().splitlines()) == 2
    assert capsys.readouterr().out.count("against a language model's labels") == 2


def test_the_page_says_that_a_language_model_made_the_labels(tmp_path: Path) -> None:
    made_labels(tmp_path)
    assert evaluate_made(tmp_path, "most-common") == 0
    page = (tmp_path / "out" / "comparison-guidance.md").read_text()
    top = page[: page.index("| Model |")]
    assert "A language model made these labels, not a person." in top
    assert "Same label as a language model" in page
    assert "No person has checked them." in page
    for wrong in ("gold", "human", "by hand", "one person's reading"):
        assert wrong not in page.lower()


def test_agreement_of_the_two_passes(tmp_path: Path) -> None:
    """Three of seven the same. First pass: 2 raised, 1 each of the other labels, 1 not
    readable. Second: 1 raised, 1 lowered, 3 maintained, 1 initiated, 1 none.
    By chance: (2 x 1 + 1 x 1 + 1 x 3 + 1 x 1 + 1 x 1) / 49 = 8 / 49.
    Kappa: (3/7 - 8/49) / (1 - 8/49) = (13/49) / (41/49) = 13 / 41."""
    path, sample = made_labels(tmp_path)
    assert evaluate_made(tmp_path, "most-common") == 0
    found = json.loads((tmp_path / "out" / "guidance-labels.json").read_text())
    assert (found["releases"], found["settled"]) == (7, 4)
    assert found["same_label"]["value"] == pytest.approx(3 / 7)
    assert found["kappa"]["value"] == pytest.approx(13 / 41)
    assert found["unreadable"] == {"first": 1, "second": 0}
    assert found["settled_as"] == {"first": 1, "second": 2, "neither": 1}
    assert found["table"]["raised"]["maintained"] == 1
    first, second = (
        [getattr(entry, name) or "unreadable" for entry in read_model_labels(sample, path)]
        for name in ("first_label", "second_label")
    )
    assert found["kappa"]["value"] == pytest.approx(cohen_kappa_score(first, second))
    page = (tmp_path / "out" / "comparison-guidance.md").read_text()
    assert "the same label for 3 of 7 releases (42.9%)" in page
    assert "4 releases were settled: 1 as the first pass had it, 2 as the second" in page
    assert "it was judging its own answers" in page
    assert "Both models come from the same maker" in page
    assert "`lowered` has only 1 of the 7 releases" in page


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"labelled_by": "someone"}, "does not|given by a person|not an answer"),
        ({"label": "up"}, "unknown label 'up'"),
        ({"label": ["raised"]}, "not a label"),
        ({"reason": ""}, "no reason"),
        ({"settled": True}, "settled must be true"),
        ({"first_label": None}, "settled must be true"),
        ({"label": "none"}, "both passes gave another label"),
        ({"accession": "0000000000-24-000000"}, "listed releases"),
        ({"extra": 1}, "not a label"),
    ],
)
def test_labels_that_do_not_fit_are_refused(
    tmp_path: Path,
    ledger_path: Path,
    capsys: pytest.CaptureFixture[str],
    changes: Any,
    problem: str,
) -> None:
    made_labels(tmp_path, **changes)
    assert evaluate_made(tmp_path, "most-common") == 1
    assert re.search(problem, capsys.readouterr().err)
    assert not ledger_path.exists() and not (tmp_path / "out").exists()


def test_a_label_for_every_listed_release_is_needed(tmp_path: Path) -> None:
    path, sample = made_labels(tmp_path)
    lines = path.read_text().splitlines(keepends=True)
    for wrong in (lines[:-1], [lines[1], lines[0], *lines[2:]], [*lines, lines[0]]):
        path.write_text("".join(wrong))
        with pytest.raises(release_list.SampleError, match="each once and in order"):
            read_model_labels(sample, path)


def test_rule_answers_of_another_version_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _, sample = made_labels(tmp_path)
    labels = [label for label, _, _ in MADE]
    old = rule_answers(tmp_path, sample.accessions, labels, rule="0" * 12)
    monkeypatch.setattr(keyword_rule, "ANSWERS", old)
    assert evaluate_made(tmp_path, "keyword-rule") == 1
    assert "another version of the rule" in capsys.readouterr().err
    monkeypatch.setattr(
        keyword_rule, "ANSWERS", rule_answers(tmp_path, sample.accessions[1:], labels[1:])
    )
    assert evaluate_made(tmp_path, "keyword-rule") == 1
    assert "1 releases have no row" in capsys.readouterr().err


def test_a_persons_labels_are_called_that(tmp_path: Path) -> None:
    answered(tmp_path, GIVEN)
    assert evaluate(tmp_path, "most-common") == 0
    page = (tmp_path / "out" / "comparison-guidance.md").read_text()
    assert "models against a person's labels" in page
    assert "language model" not in page
    assert not (tmp_path / "out" / "guidance-labels.json").exists()


def test_the_committed_labels_are_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made_labels(tmp_path)
    monkeypatch.setattr(keyword_rule, "FOLDER", tmp_path)
    command = ["eval", "--task", "guidance", "--models", "most-common", "--out"]
    assert main([*command, str(tmp_path / "out")]) == 0
    assert report(tmp_path, "most-common")["labelled_by"] == "language model"


def rounded(scores: Any) -> Any:
    """The last digits may differ from one computer to another."""
    return json.loads(json.dumps(scores), parse_float=lambda digits: round(float(digits), 9))


def test_the_committed_report_comes_from_the_committed_files() -> None:
    """The scores are worked out again from the labels, and the page from the scores."""
    reports = Path(__file__).resolve().parents[1] / "reports"
    given = guidance.read_given(keyword_rule.FOLDER / FILE_NAME, None)
    lines = (keyword_rule.FOLDER / "guidance_ft_answers.jsonl").read_text().splitlines()
    trained = [json.loads(line) for line in lines]
    assert [line["accession"] for line in trained] == given.accessions
    answers = [line["label"] for line in trained]
    models = [
        guidance.most_common(given),
        guidance.by_keywords(given.accessions),
        guidance.Labels("ft-guidance", trained[0]["version"], answers),
    ]
    written = {}
    for model in models:
        path = reports / f"eval-guidance-{model.name}.json"
        written[model.name] = saved = json.loads(path.read_text())
        assert (saved["model_version"], saved["labels_sha256"]) == (model.version, given.sha256)
        scores = asdict(agreement(given.labels, model.answers, KEYS))
        assert rounded({name: saved[name] for name in scores}) == rounded(scores)
    made = json.loads((reports / "guidance-labels.json").read_text())
    again = guidance.passes(given.made, BOOTSTRAP_SEED)
    assert rounded({name: made[name] for name in again}) == rounded(again)
    page = (reports / "comparison-guidance.md").read_text()
    assert page == guidance.render(written, made)

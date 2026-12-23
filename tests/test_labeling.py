"""The labelling tool: the sample stays as drawn, and no answer is ever lost."""

import json
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest
import yaml

from filing_nlp.cli import main
from filing_nlp.corpus import guidance
from filing_nlp.labeling import release_list, tool
from filing_nlp.labeling.model_labels import FILE_NAME, read_model_labels

ROOT = Path(__file__).resolve().parents[1]

Typed = Callable[..., None]


def press_releases() -> pl.DataFrame:
    """Two releases before 2024 and ten from the test years."""
    rows = []
    for n, year in enumerate([2022, 2023, *[2024, 2025] * 5]):
        rows.append(
            {
                "accession": f"0000001001-{year % 100:02d}-{n:06d}",
                "cik": 1001,
                "company": f"Example Company {n}",
                "acceptance_ts": datetime(year, 3, 1 + n, tzinfo=UTC),
                "url": f"https://www.sec.gov/Archives/release-{n}.htm",
                "text": f"Release number {n}. " * 20 + "\nWe raise our outlook for the year.",
                "split": {2022: "train", 2023: "validation"}.get(year, "test"),
                "heldout_company": False,
            }
        )
    return pl.DataFrame(rows, schema=guidance.COLUMNS)


@pytest.fixture
def data(tmp_path: Path) -> Path:
    guidance.write_releases(press_releases(), tmp_path / "data" / guidance.GUIDANCE_NAME)
    return tmp_path / "data"


@pytest.fixture
def out(tmp_path: Path) -> Path:
    return tmp_path / "labels" / "labels.jsonl"


@pytest.fixture
def typed(monkeypatch: pytest.MonkeyPatch) -> Typed:
    """Answers in the order they are typed. An exception is raised where it stands."""

    def set_up(*replies: str | type[BaseException]) -> None:
        waiting: Iterator[str | type[BaseException]] = iter(replies)

        def reply(prompt: str = "") -> str:
            given = next(waiting)
            if isinstance(given, str):
                return given
            raise given

        monkeypatch.setattr("builtins.input", reply)

    return set_up


def label(data: Path, out: Path, *more: str, sample: int = 4) -> int:
    paths = ["--data", str(data), "--out", str(out)]
    return main(["label-tool", "--sample", str(sample), *paths, *more])


def given(out: Path) -> list[str]:
    return [json.loads(line)["label"] for line in out.read_text().splitlines()]


# --- the sample -----------------------------------------------------------------------------


def test_only_test_releases_of_2024_and_2025_are_drawn() -> None:
    releases = press_releases()
    drawn = release_list.draw(releases, 10, seed=1).accessions
    allowed = releases.filter(pl.col("split") == "test")["accession"]
    assert sorted(drawn) == sorted(allowed)
    # Neither the split nor the year is enough alone.
    wrong_split = releases.with_columns(split=pl.lit("train"))
    with pytest.raises(release_list.SampleError, match="only 0"):
        release_list.draw(wrong_split, 1, seed=1)
    with pytest.raises(release_list.SampleError, match="only 10"):
        release_list.draw(releases.with_columns(split=pl.lit("test")), 11, seed=1)


def test_the_year_is_the_one_in_new_york() -> None:
    late = datetime(2026, 1, 1, 2, tzinfo=UTC)  # still the evening of 31 December 2025
    early = datetime(2024, 1, 1, 2, tzinfo=UTC)
    row = press_releases().tail(1)
    assert release_list.draw(
        row.with_columns(acceptance_ts=pl.lit(late, pl.Datetime("us", "UTC"))), 1, 1
    )
    with pytest.raises(release_list.SampleError):
        release_list.draw(
            row.with_columns(acceptance_ts=pl.lit(early, pl.Datetime("us", "UTC"))), 1, 1
        )


def test_the_draw_depends_on_the_seed_and_not_on_the_order_of_rows() -> None:
    releases = press_releases()
    drawn = release_list.draw(releases, 4, seed=1)
    assert release_list.draw(releases.reverse(), 4, seed=1) == drawn
    assert release_list.draw(releases, 4, seed=2).accessions != drawn.accessions
    # The first releases are a sample of their own.
    assert release_list.draw(releases, 2, seed=1).accessions == drawn.accessions[:2]


def test_the_committed_list_is_the_one_first_drawn() -> None:
    """It has a second name for code that has not changed over to the new one."""
    folder = ROOT / "data" / "labels"
    listed = folder / release_list.LIST_NAME
    assert listed.read_bytes() == (folder / "guidance_gold.sample.json").read_bytes()
    drawn = release_list.read_sample(listed)
    assert (len(drawn.releases), drawn.seed) == (release_list.SIZE, release_list.SEED)
    assert drawn.fingerprint == "92e2dcd093fd"


def test_training_leaves_out_exactly_the_listed_releases() -> None:
    """The list that training is told to leave out is the list that gets labels to score by."""
    config = yaml.safe_load((ROOT / "configs" / "train-guidance.yaml").read_text())
    left_out = ROOT / (config.get("test_releases") or config["gold"])
    listed = release_list.read_sample(ROOT / "data" / "labels" / release_list.LIST_NAME)
    assert release_list.read_sample(left_out) == listed
    labels = ROOT / "data" / "labels" / FILE_NAME
    if labels.exists():
        assert len(read_model_labels(listed, labels)) == 300


def test_every_answer_says_that_a_person_gave_it(data: Path, out: Path, typed: Typed) -> None:
    typed("r", "q")
    assert label(data, out) == 0
    (answer,) = [json.loads(line) for line in out.read_text().splitlines()]
    assert answer["labelled_by"] == "person"
    out.write_text(json.dumps({**answer, "labelled_by": "language model"}) + "\n")
    with pytest.raises(release_list.SampleError, match="given by a person"):
        release_list.load(out)


def test_the_sample_is_fixed_once_drawn(
    data: Path, out: Path, typed: Typed, capsys: pytest.CaptureFixture[str]
) -> None:
    typed("q")
    assert label(data, out) == 0
    before = release_list.sample_path(out).read_bytes()
    for change in ({"sample": 5}, {"seed": 99}):
        more = ["--seed", "99"] if "seed" in change else []
        assert label(data, out, *more, sample=change.get("sample", 4)) == 1
        assert "stays that way" in capsys.readouterr().err
    # More releases to choose from make no difference either.
    more_releases = press_releases()
    extra = more_releases.tail(1).with_columns(accession=pl.lit("0000009999-25-000001"))
    guidance.write_releases(pl.concat([more_releases, extra]), data / guidance.GUIDANCE_NAME)
    typed("q")
    assert label(data, out) == 0
    assert release_list.sample_path(out).read_bytes() == before


def test_a_sample_changed_by_hand_is_refused_once_there_are_answers(
    data: Path, out: Path, typed: Typed, capsys: pytest.CaptureFixture[str]
) -> None:
    typed("r", "q")
    assert label(data, out) == 0
    path = release_list.sample_path(out)
    drawn = json.loads(path.read_text())
    drawn["releases"].reverse()
    path.write_text(json.dumps(drawn))
    assert label(data, out) == 1
    assert "another sample" in capsys.readouterr().err
    path.unlink()  # and a new one isn't drawn over the answers
    assert label(data, out) == 1
    assert "is missing" in capsys.readouterr().err
    assert given(out) == ["raised"]


def test_a_changed_text_is_refused(
    data: Path, out: Path, typed: Typed, capsys: pytest.CaptureFixture[str]
) -> None:
    typed("q")
    assert label(data, out) == 0
    changed = press_releases().with_columns(text=pl.col("text") + " More.")
    guidance.write_releases(changed, data / guidance.GUIDANCE_NAME)
    assert label(data, out) == 1
    assert "changed since the sample was drawn" in capsys.readouterr().err


# --- labelling ------------------------------------------------------------------------------


@pytest.mark.parametrize("end", ["q", EOFError, KeyboardInterrupt])
def test_closing_it_halfway_loses_nothing(
    data: Path, out: Path, typed: Typed, end: str | type[BaseException]
) -> None:
    typed("r", "l", end)
    assert label(data, out) == 0
    assert given(out) == ["raised", "lowered"]
    typed("m", "none", "q")  # goes on with the third
    assert label(data, out) == 0
    assert given(out) == ["raised", "lowered", "maintained", "none"]
    sample, answers = release_list.load(out)
    assert list(answers) == sample.accessions


def test_each_answer_is_saved_before_the_next_question(
    data: Path, out: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = []

    def reply(prompt: str = "") -> str:
        saved.append(len(given(out)) if out.exists() else 0)
        return "i" if len(saved) < 4 else "q"

    monkeypatch.setattr("builtins.input", reply)
    assert label(data, out) == 0
    assert saved == [0, 1, 2, 3]


def test_going_back_changes_an_answer(
    data: Path, out: Path, typed: Typed, capsys: pytest.CaptureFixture[str]
) -> None:
    typed("r", "r", "b", "b", "b", "l", "m", "q")
    assert label(data, out) == 0
    printed = capsys.readouterr().out
    assert "Your answer: raised" in printed and "This is the first one" in printed
    # The first was changed, and then the third was asked, not the second again.
    assert given(out) == ["lowered", "raised", "maintained"]


def test_enter_keeps_an_answer_but_is_no_answer(data: Path, out: Path, typed: Typed) -> None:
    typed("", "r", "b", "", "x", "l", "q")
    assert label(data, out) == 0
    assert given(out) == ["raised", "lowered"]


def test_when_all_are_answered_one_can_still_go_back(
    data: Path, out: Path, typed: Typed, capsys: pytest.CaptureFixture[str]
) -> None:
    typed("r", "r", "r", "r", "r", "b", "n", "q")
    assert label(data, out) == 0
    assert "All 4 are answered" in capsys.readouterr().out
    assert given(out) == ["raised", "raised", "raised", "none"]


def test_a_sitting_can_be_limited(data: Path, out: Path, typed: Typed) -> None:
    typed("r", "l")
    assert label(data, out, "--limit", "2") == 0
    assert len(given(out)) == 2


def test_a_second_window_is_refused(
    data: Path, out: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    codes = []

    def reply(prompt: str = "") -> str:
        if not codes:
            codes.append(label(data, out))
        return "q"

    monkeypatch.setattr("builtins.input", reply)
    assert label(data, out) == 0
    assert codes == [1]
    assert "already open" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ("{", "not an answer"),
        ('{"accession": "a", "label": "raised", "time": "t", "sample": "x"}', "another sample"),
    ],
)
def test_answers_that_cannot_be_read_are_never_overwritten(
    data: Path,
    out: Path,
    typed: Typed,
    capsys: pytest.CaptureFixture[str],
    line: str,
    problem: str,
) -> None:
    typed("q")
    assert label(data, out) == 0
    out.write_text(line + "\n")
    assert label(data, out) == 1
    assert problem in capsys.readouterr().err
    assert out.read_text() == line + "\n"


def test_other_uses_are_refused(data: Path, out: Path, tmp_path: Path) -> None:
    assert label(data, out, "--task", "events") == 2
    assert label(data, tmp_path / "labels.csv") == 1
    assert label(tmp_path / "nowhere", out) == 1
    assert label(data, out, sample=11) == 1
    assert not out.parent.exists()


# --- what is shown --------------------------------------------------------------------------


def test_the_places_about_the_forecast_are_shown_in_order() -> None:
    lines = [f"Row {n}" for n in range(30)]
    lines[10] = "Outlook"
    lines[20] = "We expect sales of $5 billion."
    parts, more = tool.passages("\n".join(lines))
    # What follows a heading is shown with it.
    assert parts == ["Outlook\nRow 11\nRow 12\nRow 13", "We expect sales of $5 billion."]
    assert more == 0


def test_legal_notices_give_way_to_the_company_s_own_words() -> None:
    legal = ["These forward-looking statements include our outlook."] * tool.PASSAGES
    text = "\n".join([*legal, "Costs rose.", "We expect higher sales."])
    parts, more = tool.passages(text)
    assert "We expect higher sales." in parts[-1]
    assert more == 1


def test_a_long_paragraph_is_cut_around_the_word_that_was_found() -> None:
    text = "word " * 1000 + "We raise our outlook. " + "word " * 1000
    ((shown,), _) = tool.passages(text)
    assert "raise our outlook" in shown
    assert len(shown) < tool.WIDTH + 10


def test_a_text_cannot_control_the_terminal() -> None:
    release = press_releases().row(5, named=True)
    shown = tool.describe({**release, "text": "\x1b[2JResults\r\noutlook"}, 1, 4, 0)
    assert "\x1b" not in shown and "\r" not in shown

"""The keyword rule for the guidance task: what it answers, and that it stays as it was fixed."""

import json
from pathlib import Path

import pytest
from test_labeling import press_releases

from filing_nlp.corpus import guidance
from filing_nlp.eval import keyword_rule
from filing_nlp.labeling import release_list
from filing_nlp.labeling.guidance import LABELS


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("Example Raises Full-Year 2023 Adjusted EPS Guidance", "raised"),
        ("Fiscal 2023 outlook raised to $4.10", "raised"),
        ("The company is lowering its revenue outlook to $2 billion.", "lowered"),
        ("Example reaffirms 2021 adjusted EPS guidance of $5.00 to $5.30.", "maintained"),
        ("Our financial outlook for 2022 remains unchanged.", "maintained"),
        ("Example provides first quarter guidance.", "initiated"),
        ("Outlook\nWe expect fourth quarter sales of $1.9 billion to $2.0 billion.", "initiated"),
        ("Revenue rose 7% to $7.9 billion.", "none"),
        ("We are not providing guidance at this time.", "none"),
        ("Revenue of $7.9 billion was above our guidance.", "none"),
        ("Forward-looking statements include our outlook for 2023 sales of $1 billion.", "none"),
        ("", "none"),
    ],
)
def test_one_sentence(text: str, label: str) -> None:
    assert keyword_rule.label(text) == label


def test_a_change_beats_a_confirmation_and_the_first_change_decides() -> None:
    confirmed = "We reaffirm our capital spending guidance."
    raised, lowered = "We raised our sales outlook.", "We lowered our margin outlook."
    assert keyword_rule.label(f"{confirmed} {raised} {lowered}") == "raised"
    assert keyword_rule.label(f"{confirmed}\n{lowered}\n{raised}") == "lowered"
    assert keyword_rule.label(f"We expect 2024 sales of $3 billion. {confirmed}") == "maintained"


def test_a_verb_in_another_sentence_does_not_count() -> None:
    assert keyword_rule.label("We raised prices. Our outlook is good.") == "none"


def test_the_committed_answers_come_from_this_rule() -> None:
    """Changing the rule after the labels are known would make it a different baseline."""
    lines = [json.loads(line) for line in keyword_rule.ANSWERS.read_text().splitlines()]
    listed = release_list.read_sample(keyword_rule.FOLDER / release_list.LIST_NAME)
    assert [line["accession"] for line in lines] == listed.accessions
    assert {line["rule"] for line in lines} == {keyword_rule.RULE}
    assert {line["label"] for line in lines} <= set(LABELS)


def test_the_command_labels_the_listed_releases_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    releases = press_releases()
    corpus, out = tmp_path / guidance.GUIDANCE_NAME, tmp_path / "rule.jsonl"
    guidance.write_releases(releases, corpus)
    monkeypatch.setattr(keyword_rule, "FOLDER", tmp_path)
    listed = release_list.draw(releases, 4, seed=1)
    release_list.write_sample(listed, tmp_path / release_list.LIST_NAME)
    command = ["--corpus", str(corpus), "--out", str(out)]

    assert keyword_rule.main(command) == 0

    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert [line["accession"] for line in lines] == listed.accessions
    assert {line["label"] for line in lines} == {"raised"}

    out.unlink()
    guidance.write_releases(releases.head(3), corpus)
    assert keyword_rule.main(command) == 1
    assert "not in the press releases" in capsys.readouterr().err
    assert not out.exists()

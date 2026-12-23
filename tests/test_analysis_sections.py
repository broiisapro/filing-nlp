"""Labels compared with the headings printed in the filing."""

import json
import shutil
from pathlib import Path

import polars as pl
import pytest
from transformers import AutoTokenizer

from filing_nlp import schemas
from filing_nlp.analysis import sections as command
from filing_nlp.analysis.sections import (
    MISSING,
    NOT_READ,
    READ,
    REFERENCE,
    place,
    sections,
    unread_parts,
)
from filing_nlp.cli import main
from filing_nlp.corpus.clean import clean_text, decode_html, html_to_text
from filing_nlp.corpus.labels import labels_for
from filing_nlp.eval import ledger
from filing_nlp.sec.client import SecClient

FIXTURES = Path(__file__).parent / "fixtures"
PAGE = """
<p>FORM 8-K</p>
<p>Item 1.01 Entry into a Material Definitive Agreement.</p>
<p>On May 1 the Company signed a credit agreement with a bank.</p>
<p>Item 2.03</p>
<p>Creation of a Direct Financial Obligation.</p>
<p>The information set forth under Item 1.01 is incorporated by reference into this Item 2.03.</p>
<p>Items 7.01 and 8.01. Regulation FD Disclosure; Other Events.</p>
<p>A press release is attached.</p>
<p>Pursuant to the requirements of the Securities Exchange Act of 1934, this report was signed.</p>
<p>Jane Doe</p>
"""


def test_sections_are_split_at_the_headings_and_end_at_the_signature() -> None:
    found = sections(PAGE)
    assert list(found) == ["1.01", "2.03", "7.01", "8.01"]
    assert found["1.01"] == "On May 1 the Company signed a credit agreement with a bank."
    assert found["2.03"].startswith("The information set forth")
    assert found["7.01"].endswith("A press release is attached.")
    assert "Jane Doe" not in found["8.01"]


def test_where_the_evidence_for_a_label_is() -> None:
    found = sections(PAGE)
    text = clean_text(html_to_text(PAGE))
    assert place("item_1_01", found, text, None) == READ
    assert place("item_2_03", found, text, None) == REFERENCE
    assert place("item_5_02", found, text, None) == MISSING


def test_a_section_that_names_its_own_item_is_not_a_reference() -> None:
    body = "A press release is furnished. The information in this Item 7.01 is not filed."
    assert place("item_7_01", {"7.01": body}, body, None) == READ


def test_a_section_is_not_read_only_if_all_of_it_is_skipped() -> None:
    body = "The board appointed a new director on Monday."
    text = f"First part.\n{body}\nLast part."
    start, end = text.index(body), text.index(body) + len(body)
    assert place("item_5_02", {"5.02": body}, text, (start, end)) == NOT_READ
    assert place("item_5_02", {"5.02": body}, text, (start + 1, end)) == READ
    assert place("item_5_02", {"5.02": body}, text, (start, end - 1)) == READ
    assert place("item_5_02", {"5.02": body}, "Another text.", (0, 13)) == READ


def test_unread_parts_match_what_the_model_is_given() -> None:
    tokenizer = AutoTokenizer.from_pretrained(FIXTURES / "tiny_model")
    text = " ".join(f"company {number} agreement" for number in range(60))
    short, cut = unread_parts(["company agreement", text], tokenizer, 32, 8)
    assert short is None
    assert cut is not None
    count = [
        len(tokenizer(part, add_special_tokens=False)["input_ids"]) for part in _kept(text, cut)
    ]
    assert count == [32 - tokenizer.num_special_tokens_to_add() - 8, 8]


def _kept(text: str, cut: tuple[int, int]) -> tuple[str, str]:
    return text[: cut[0]], text[cut[1] :]


def test_headings_of_the_committed_filings_match_their_labels() -> None:
    listed = [
        line.split() for line in (FIXTURES / "sec" / "accessions.txt").read_text().splitlines()
    ]
    wanted = {line[1] for line in listed if line}
    differ, checked = {}, 0
    with SecClient(FIXTURES / "sec", offline=True) as sec:
        for cik in sorted({int(line[0]) for line in listed if line}):
            for filing in sec.filings(cik):
                if filing.accession in wanted and filing.form == "8-K":
                    found = labels_for(sections(decode_html(sec.document(filing))))
                    checked += 1
                    if found != labels_for(filing.items):
                        differ[filing.accession] = (labels_for(filing.items), found)
    assert checked > 10
    # Results of operations, which the company entered on EDGAR under the wrong number.
    assert differ == {"0000101829-19-000004": (["item_2_01"], ["item_2_02"])}


def test_every_split_has_a_file_of_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ledger, "LEDGER_PATH", tmp_path / "ledger.jsonl")
    data, model, out = tmp_path / "data", tmp_path / "model", tmp_path / "out"
    shutil.copytree(FIXTURES / "tiny_model", model)
    (model / "training.json").write_text(json.dumps({"max_tokens": 32, "tail_tokens": 8}))
    build = ["build-corpus", "--offline", "--fixtures", str(FIXTURES / "sec"), "--out", str(data)]
    assert main(build) == 0
    shutil.copytree(FIXTURES / "sec", data, dirs_exist_ok=True)  # The command reads both there.
    keys = schemas.label_keys()
    answers = schemas.read_corpus(data / "corpus.parquet").select(
        "accession",
        pl.lit("ft").alias("model"),
        pl.lit("ft-1").alias("model_version"),
        "split",
        pl.lit(False).alias("abstained"),
        *(pl.lit(0.1).alias(f"prob_{key}") for key in keys),
    )
    predictions = tmp_path / "preds" / "ft.parquet"
    schemas.write_predictions(answers, predictions)
    schemas.write_thresholds(dict.fromkeys(keys, 0.5), schemas.thresholds_path(predictions))
    out.mkdir()
    (out / "label-checks.json").write_text("about the real test split")

    names = {"validation": "validation-practice", "test": "practice"}
    for split, name in names.items():
        paths = ["--corpus", str(data / "corpus.parquet"), "--preds", str(predictions.parent)]
        options = ["--model-folder", str(model), "--out", str(out), "--split", split]
        assert command.main([*paths, *options]) == 0
        report = json.loads((out / f"label-checks-{name}.json").read_text())
        assert (report["split"], report["filings"]) == (
            split,
            answers.filter(pl.col("split") == split).height,
        )
    assert (out / "label-checks.json").read_text() == "about the real test split"
    assert not ledger.LEDGER_PATH.exists()

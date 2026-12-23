"""The API and `predict` must give the same numbers for the same filings."""

from pathlib import Path

import polars as pl
import pytest
from fastapi.testclient import TestClient

from filing_nlp import cli, schemas
from filing_nlp.models import finetune
from filing_nlp.serve import api
from filing_nlp.serve.classify import MAX_TEXT_CHARS, open_classifier

FIXTURES = Path(__file__).parent / "fixtures" / "sec"
TINY_MODEL = Path(__file__).parent / "fixtures" / "tiny_model"
FILINGS = 20


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A corpus of the saved filings and a small model trained on it."""
    out = tmp_path_factory.mktemp("same")
    line = ["build-corpus", "--offline", "--fixtures", str(FIXTURES), "--out", str(out)]
    assert cli.main(line) == 0
    corpus = schemas.read_corpus(out / "corpus.parquet")
    config = finetune.TrainConfig(
        base_model=str(TINY_MODEL),
        corpus=str(out / "corpus.parquet"),
        out=str(out / "model"),
        device="cpu",
        max_steps=2,
    )
    finetune.train(config, corpus, "0" * 64, out / "model")
    return out / "corpus.parquet", out / "model"


@pytest.mark.parametrize("by", ["texts", "accessions"])
def test_the_api_gives_what_predict_gives(
    built: tuple[Path, Path], tmp_path: Path, by: str
) -> None:
    corpus_file, model = built
    out = tmp_path / "ft.parquet"
    line = ["predict", "--model", str(model), "--corpus", str(corpus_file), "--device", "cpu"]
    assert cli.main([*line, "--split", "test", "--out", str(out)]) == 0
    corpus = schemas.read_corpus(corpus_file)
    texts = dict(zip(corpus["accession"], corpus["text"], strict=True))
    predicted = pl.read_parquet(out).filter(
        pl.col("accession").is_in([a for a, t in texts.items() if len(t) <= MAX_TEXT_CHARS])
    )[:FILINGS]
    assert predicted.height >= 5
    accessions = predicted["accession"].to_list()

    body = {by: accessions if by == "accessions" else [texts[a] for a in accessions]}
    with TestClient(api.create_app(open_classifier(str(model), data=str(FIXTURES)))) as client:
        answer = client.post("/classify", json=body)

    assert answer.status_code == 200, answer.text
    for row, result in zip(predicted.iter_rows(named=True), answer.json()["results"], strict=True):
        for key in schemas.label_keys():
            assert result["probabilities"][key] == pytest.approx(row[f"prob_{key}"], abs=1e-5)

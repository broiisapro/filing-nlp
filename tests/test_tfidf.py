"""The TF-IDF baseline: what it may learn from, and the file it writes."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from filing_nlp import schemas
from filing_nlp.eval.rows import scored_rows
from filing_nlp.interfaces import Predictor
from filing_nlp.models import tfidf

IS_TRAIN = pl.col("split") == "train"


def _add_words(corpus: pl.DataFrame, split: str, words: str) -> pl.DataFrame:
    """Put the same words in every filing of one split, so rarity cannot hide them."""
    return corpus.with_columns(
        pl.when(pl.col("split") == split)
        .then(pl.col("text") + f" {words}")
        .otherwise(pl.col("text"))
        .alias("text")
    )


def test_words_found_only_outside_train_are_not_in_the_vocabulary(corpus_df: pl.DataFrame) -> None:
    corpus = _add_words(corpus_df, "test", "zebrafish quokka")
    corpus = _add_words(corpus, "validation", "narwhal")
    corpus = _add_words(corpus, "train", "ocelot marmoset")
    vocabulary = tfidf.fit(corpus).vocabulary

    assert {"ocelot", "marmoset", "ocelot marmoset"} <= vocabulary
    assert not [term for term in vocabulary if "zebrafish" in term or "quokka" in term]
    assert not [term for term in vocabulary if "narwhal" in term]


def test_test_filings_change_nothing_the_model_learned(corpus_df: pl.DataFrame) -> None:
    is_test = pl.col("split") == "test"
    changed = _add_words(corpus_df, "test", "revenue revenue bylaws zebrafish").with_columns(
        pl.when(is_test).then(pl.lit(["other"])).otherwise(pl.col("labels")).alias("labels")
    )
    texts = corpus_df["text"].to_list()
    before, after = tfidf.fit(corpus_df), tfidf.fit(changed)

    assert after.predict(texts) == before.predict(texts)
    assert after.thresholds == before.thresholds
    assert after.version == before.version


def test_every_split_is_predicted_and_the_files_can_be_read_back(
    corpus_df: pl.DataFrame, tmp_path: Path
) -> None:
    path = tmp_path / "preds" / "tfidf.parquet"
    written = tfidf.run_baseline(corpus_df, path)
    predictions = schemas.read_predictions(path)

    assert_frame_equal(predictions, written)
    assert predictions["accession"].to_list() == corpus_df["accession"].to_list()
    assert predictions["split"].to_list() == corpus_df["split"].to_list()
    assert predictions["model"].unique().to_list() == ["tfidf"]
    assert not predictions["abstained"].any()
    for split in schemas.SPLITS:
        scored_rows(corpus_df, predictions, split)
    thresholds = schemas.read_thresholds(schemas.thresholds_path(path))
    assert thresholds == tfidf.fit(corpus_df).thresholds


def test_it_learns_the_made_up_filings(corpus_df: pl.DataFrame) -> None:
    """Each label has its own sentence, so the right label should come out on top."""
    predictions = tfidf.fit(corpus_df).predict_corpus(corpus_df)
    rows = scored_rows(corpus_df, predictions, "test")
    top = rows.probs.argmax(axis=1)
    assert rows.truth[np.arange(len(top)), top].mean() > 0.9


def test_only_the_first_characters_are_used_when_asked(corpus_df: pl.DataFrame) -> None:
    model = tfidf.fit(corpus_df, first_chars=30)
    assert model.name == "tfidf-first-30"
    text = corpus_df["text"][0]
    assert model.predict([text]) == model.predict([text[:30]])
    assert model.predict([text]) == model.predict([text[:30] + " quarterly revenue"])

    cut_by_hand = corpus_df.with_columns(pl.col("text").str.slice(0, 30))
    assert model.vocabulary == tfidf.fit(cut_by_hand).vocabulary
    assert "revenue" in tfidf.fit(corpus_df).vocabulary
    assert "revenue" not in model.vocabulary


def test_a_character_limit_must_be_positive(corpus_df: pl.DataFrame) -> None:
    for wrong in (0, -5):
        with pytest.raises(ValueError, match="first_chars"):
            tfidf.fit(corpus_df, first_chars=wrong)


def test_the_same_input_gives_the_same_model_and_version(corpus_df: pl.DataFrame) -> None:
    first, second = tfidf.fit(corpus_df), tfidf.fit(corpus_df)
    assert_frame_equal(first.predict_corpus(corpus_df), second.predict_corpus(corpus_df))
    assert first.version == second.version


def test_the_version_changes_with_anything_the_model_learns_from(corpus_df: pl.DataFrame) -> None:
    versions = [
        tfidf.fit(corpus_df).version,
        tfidf.fit(corpus_df, first_chars=40).version,
        tfidf.fit(_add_words(corpus_df, "train", "ocelot")).version,
        tfidf.fit(_add_words(corpus_df, "validation", "ocelot")).version,
        tfidf.fit(
            corpus_df.with_columns(
                pl.when(IS_TRAIN)
                .then(pl.lit(["other"]))
                .otherwise(pl.col("labels"))
                .alias("labels")
            ).with_columns(
                # Keep a second label in train, or there is nothing to tell apart.
                pl.when(pl.col("accession") == corpus_df["accession"][0])
                .then(pl.lit(["item_1_01"]))
                .otherwise(pl.col("labels"))
                .alias("labels")
            )
        ).version,
    ]
    assert len(set(versions)) == len(versions)
    assert all(version.startswith("tfidf-") for version in versions)


def test_a_label_missing_from_train_is_never_predicted(corpus_df: pl.DataFrame) -> None:
    has_label = pl.col("labels").list.contains("item_5_07")
    model = tfidf.fit(corpus_df.filter(~(IS_TRAIN & has_label)))
    assert {answer["item_5_07"] for answer in model.predict(corpus_df["text"].to_list())} == {0.0}


def test_a_corpus_without_train_or_validation_is_refused(corpus_df: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="no train filings"):
        tfidf.fit(corpus_df.filter(~IS_TRAIN))
    with pytest.raises(ValueError, match="no validation filings"):
        tfidf.fit(corpus_df.filter(pl.col("split") != "validation"))


def test_it_is_a_predictor(corpus_df: pl.DataFrame) -> None:
    model = tfidf.fit(corpus_df)
    assert isinstance(model, Predictor)
    assert model.labels == schemas.label_keys()
    assert model.predict([]) == []
    answers = model.predict(["reported higher quarterly revenue", ""])
    assert [list(answer) for answer in answers] == [schemas.label_keys()] * 2
    assert all(0 <= value <= 1 for answer in answers for value in answer.values())

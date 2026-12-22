"""The committed tiny encoder that stands in for the real one in every other test."""

import json
import socket
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

TINY_MODEL = Path(__file__).parent / "fixtures" / "tiny_model"


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def test_loads_and_classifies_without_network() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TINY_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        TINY_MODEL, num_labels=3, problem_type="multi_label_classification"
    ).eval()

    batch = tokenizer(
        ["The board appointed a new chief financial officer.", "Net revenue rose 5% to $1.2bn"],
        padding=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        logits = model(**batch).logits

    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()


def test_same_architecture_as_the_real_encoder() -> None:
    config = AutoConfig.from_pretrained(TINY_MODEL)

    assert config.model_type == "modernbert"
    # Both kinds of attention layer, so a mask that breaks only one of them is noticed.
    assert set(config.layer_types) == {"full_attention", "sliding_attention"}


def test_tokenizer_marks_text_the_way_the_real_one_does() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TINY_MODEL)
    config = AutoConfig.from_pretrained(TINY_MODEL)

    text = "Café “quotes” and a non\u00a0breaking space"
    ids = tokenizer(text)["input_ids"]

    assert ids[0] == tokenizer.cls_token_id == config.cls_token_id
    assert ids[-1] == tokenizer.sep_token_id == config.sep_token_id
    assert tokenizer.pad_token_id == config.pad_token_id
    assert tokenizer.num_special_tokens_to_add() == 2
    assert tokenizer.unk_token_id not in ids
    assert tokenizer.decode(ids, skip_special_tokens=True) == text


def test_small_enough_to_commit_and_never_a_pickle() -> None:
    files = [path for path in TINY_MODEL.iterdir() if path.is_file()]

    assert sum(path.stat().st_size for path in files) < 2_000_000
    assert {path.suffix for path in files} <= {".json", ".safetensors", ".py"}
    assert json.loads((TINY_MODEL / "config.json").read_text())["dtype"] == "float32"

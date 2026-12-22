from pathlib import Path
from typing import Any

import pytest
import yaml

from filing_nlp import schemas

EXPECTED_CODES = [
    "1.01",
    "1.02",
    "2.01",
    "2.02",
    "2.03",
    "3.02",
    "5.02",
    "5.03",
    "5.07",
    "7.01",
    "8.01",
]


def test_label_set_is_the_eleven_items_and_other() -> None:
    labels = schemas.load_labels()
    assert [label.code for label in labels] == [*EXPECTED_CODES, None]
    assert schemas.label_keys() == [f"item_{c.replace('.', '_')}" for c in EXPECTED_CODES] + [
        "other"
    ]
    assert all(label.title and label.short_name for label in labels)


def test_key_order_is_alphabetical_so_sorted_labels_follow_it() -> None:
    assert schemas.label_keys() == sorted(schemas.label_keys())


def test_callers_cannot_change_the_shared_key_list() -> None:
    schemas.label_keys().append("extra")
    assert "extra" not in schemas.label_keys()


def good_entries() -> list[dict[str, Any]]:
    return [
        {"key": "item_1_01", "code": "1.01", "title": "A", "short_name": "a"},
        {"key": "item_2_02", "code": "2.02", "title": "B", "short_name": "b"},
        {"key": "other", "code": None, "title": "Other items", "short_name": "other"},
    ]


def load(tmp_path: Path, content: object) -> list[schemas.Label]:
    path = tmp_path / "labels.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    return schemas.load_labels(path)


def test_a_good_file_loads(tmp_path: Path) -> None:
    assert len(load(tmp_path, {"labels": good_entries()})) == 3


@pytest.mark.parametrize(
    ("index", "field", "value", "message"),
    [
        (0, "title", "", "title"),
        (0, "short_name", None, "short_name"),
        (0, "code", 1.01, "code"),
        (0, "key", "item_9_99", "does not match"),
        (1, "key", "item_1_01", "does not match"),
        (2, "code", "9.01", "does not match"),
    ],
)
def test_a_bad_entry_is_refused(
    tmp_path: Path, index: int, field: str, value: object, message: str
) -> None:
    entries = good_entries()
    entries[index][field] = value
    with pytest.raises(schemas.SchemaError, match=message):
        load(tmp_path, {"labels": entries})


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ({}, "labels"),
        ({"labels": []}, "labels"),
        ({"labels": ["item_1_01"]}, "mapping"),
        ({"labels": [{"key": "other"}]}, "exactly"),
        ({"labels": good_entries()[:2]}, "other"),
        ({"labels": [good_entries()[0], good_entries()[0], good_entries()[2]]}, "twice"),
        ({"labels": [good_entries()[1], good_entries()[0], good_entries()[2]]}, "order"),
    ],
)
def test_a_bad_file_is_refused(tmp_path: Path, content: object, message: str) -> None:
    with pytest.raises(schemas.SchemaError, match=message):
        load(tmp_path, content)

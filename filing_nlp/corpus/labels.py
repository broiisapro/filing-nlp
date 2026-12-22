"""Labels from the item codes that EDGAR lists for a filing."""

from collections.abc import Iterable

from filing_nlp.schemas import label_keys

# An amendment repeats most of an earlier filing, so the pair could end up on both sides of a
# split. Setting this to True and building again brings amendments back.
KEEP_AMENDMENTS = False

# Exhibits are attached to filings about anything, so this item says nothing about the topic.
IGNORED_ITEMS = frozenset({"9.01"})


def labels_for(items: Iterable[str]) -> list[str]:
    """Sorted label keys. Items without a label of their own become "other"."""
    known = set(label_keys())
    keys = {"item_" + item.replace(".", "_") for item in items if item not in IGNORED_ITEMS}
    return sorted({key if key in known else "other" for key in keys})


def drop_reason(form: str, items: Iterable[str]) -> str | None:
    """Why a filing can't be used, or None if it can."""
    items = list(items)
    if form == "8-K/A" and not KEEP_AMENDMENTS:
        return "amendment"
    if form not in {"8-K", "8-K/A"}:
        return "not an 8-K"
    if not items:
        return "no items"
    if not labels_for(items):
        return "only exhibits"
    return None

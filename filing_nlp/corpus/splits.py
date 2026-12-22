"""Train, validation and test, kept apart by time and by company.

Models learn from filings up to the end of 2022 and are tested on later ones. About a fifth of the
companies never appear in train at all, so scores on companies a model hasn't seen can be reported
on their own.
"""

import hashlib
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import yaml

from filing_nlp.schemas import SPLITS, SchemaError

SPLITS_PATH = Path(__file__).resolve().parents[2] / "configs" / "splits.yaml"
NEW_YORK = ZoneInfo("America/New_York")


class SplitLeak(Exception):
    """Something in train could give away an answer in validation or test."""


@dataclass(frozen=True)
class SplitRules:
    first_day: date
    last_day: dict[str, date]
    heldout_share: float
    seed: str


def load_split_rules(path: Path = SPLITS_PATH) -> SplitRules:
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        rules = SplitRules(
            first_day=content["first_day"],
            last_day={split: content["last_day"][split] for split in SPLITS},
            heldout_share=content["heldout"]["share"],
            seed=content["heldout"]["seed"],
        )
        days = [rules.first_day, *rules.last_day.values()]
        in_order = days == sorted(set(days))
        sensible = 0 < rules.heldout_share < 1 and isinstance(rules.seed, str)
    except (KeyError, TypeError) as error:
        raise SchemaError(f"{path}: missing or misplaced value: {error!r}") from error
    if not in_order:
        raise SchemaError(f"{path}: the days must be in order, got {[str(d) for d in days]}")
    if not sensible:
        raise SchemaError(f"{path}: heldout needs a share between 0 and 1 and a seed in words")
    return rules


def is_heldout(cik: int, rules: SplitRules) -> bool:
    digest = hashlib.sha256(f"{rules.seed}:{cik}".encode()).digest()
    return int.from_bytes(digest[:8]) / 2**64 < rules.heldout_share


def first_moment(rules: SplitRules) -> datetime:
    """When the first day begins. Everything that lists filings starts here, because lists that
    end earlier are never downloaded."""
    return datetime.combine(rules.first_day, time.min, NEW_YORK).astimezone(UTC)


def split_for(accepted: datetime, rules: SplitRules) -> str | None:
    """The split for an acceptance time, or None if it's outside the dates."""
    day = accepted.astimezone(NEW_YORK).date()
    if day < rules.first_day:
        return None
    return next((split for split, last in rules.last_day.items() if day <= last), None)


def split_problem(accepted: datetime, cik: int, rules: SplitRules) -> str | None:
    """Why a filing belongs in no split, or None if it has one."""
    split = split_for(accepted, rules)
    if split is None:
        return "outside the dates"
    if split == "train" and is_heldout(cik, rules):
        return "held-out company before validation"
    return None


def assign_splits(df: pl.DataFrame, rules: SplitRules) -> tuple[pl.DataFrame, dict[str, int]]:
    """Add `split` and `heldout_company`, and count the filings that can't be used by reason."""
    splits = [split_for(accepted, rules) for accepted in df["acceptance_ts"]]
    heldout = [is_heldout(cik, rules) for cik in df["cik"]]
    reasons = [
        split_problem(accepted, cik, rules)
        for accepted, cik in zip(df["acceptance_ts"], df["cik"], strict=True)
    ]
    kept = (
        df.with_columns(
            pl.Series("split", splits, dtype=pl.String),
            pl.Series("heldout_company", heldout, dtype=pl.Boolean),
        )
        .filter(pl.Series([reason is None for reason in reasons], dtype=pl.Boolean))
        .sort("acceptance_ts", "accession")
    )
    return kept, dict(Counter(reason for reason in reasons if reason is not None))


def _fingerprint(text: str) -> str:
    """The same for texts that differ only in capitals, spacing, punctuation and numbers."""
    letters = "".join(char for char in text.casefold() if char.isalpha())
    return hashlib.sha256(letters.encode()).hexdigest()


def _copies(df: pl.DataFrame) -> list[bool]:
    """Whether each row repeats a text from an earlier split."""
    first_split: dict[str, int] = {}
    keys = [_fingerprint(text) for text in df["text"]]
    order = [SPLITS.index(split) for split in df["split"]]
    for key, split in zip(keys, order, strict=True):
        first_split[key] = min(split, first_split.get(key, split))
    return [first_split[key] < split for key, split in zip(keys, order, strict=True)]


def remove_copies(df: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    """Keep a repeated text only in the earliest split that has it. Counts removals by split.

    Companies reuse the same sentences every quarter and change only dates and amounts. A model
    that has seen one in train has seen the answer to the next.
    """
    copy = pl.Series(_copies(df), dtype=pl.Boolean)
    return df.filter(~copy), dict(Counter(df.filter(copy)["split"]))


def check_splits(df: pl.DataFrame, rules: SplitRules) -> None:
    """Raise if a finished corpus breaks any of the rules above, whatever its columns claim."""
    for row in df.select("accession", "cik", "acceptance_ts", "split").iter_rows(named=True):
        accession, split = row["accession"], row["split"]
        if split == "train" and is_heldout(row["cik"], rules):
            raise SplitLeak(f"{accession} in train is from held-out company {row['cik']}")
        expected = split_for(row["acceptance_ts"], rules)
        if split != expected:
            raise SplitLeak(f"{accession} is in {split} but its date belongs in {expected}")
    copied = df.filter(pl.Series(_copies(df), dtype=pl.Boolean))
    if copied.height:
        raise SplitLeak(f"{copied['accession'][0]} has the same text as an earlier split")

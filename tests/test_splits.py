"""Labels from EDGAR's item codes, and splits that keep companies and years apart."""

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from filing_nlp import schemas
from filing_nlp.corpus.labels import drop_reason, labels_for
from filing_nlp.corpus.splits import (
    SplitLeak,
    SplitRules,
    assign_splits,
    check_splits,
    is_heldout,
    load_split_rules,
    remove_copies,
    split_for,
)

RULES = load_split_rules()
NEW_YORK = ZoneInfo("America/New_York")
CIKS = list(range(1001, 1061))


def unsplit() -> pl.DataFrame:
    """60 companies with a filing every 100 days from 2018 to early 2026, all different texts."""
    rows = []
    for cik in CIKS:
        for n in range(30):
            when = datetime(2018, 1, 1, 12, tzinfo=UTC) + timedelta(days=100 * n + cik % 50)
            words = f"{chr(97 + n)} {chr(97 + (cik - 1001) % 26)} {chr(97 + (cik - 1001) // 26)}"
            rows.append(
                {
                    "accession": f"{cik:010d}-{when.year % 100:02d}-{n:06d}",
                    "cik": cik,
                    "company": f"Company {cik}",
                    "acceptance_ts": when,
                    "text": f"The company told investors {words}.",
                    "labels": ["item_8_01"],
                }
            )
    return pl.DataFrame(rows)


@pytest.fixture(scope="module")
def corpus() -> pl.DataFrame:
    return assign_splits(unsplit(), RULES)[0]


# Written apart from the code under test: these look only at company numbers and dates, and never
# trust the `heldout_company` column.


def heldout_companies_in_train(df: pl.DataFrame) -> set[int]:
    train = set(df.filter(pl.col("split") == "train")["cik"])
    return {cik for cik in train if is_heldout(cik, RULES)}


def train_filings_after_cutoff(df: pl.DataFrame) -> list[str]:
    return [
        row["accession"]
        for row in df.filter(pl.col("split") == "train").iter_rows(named=True)
        if row["acceptance_ts"].astimezone(NEW_YORK).year > 2022
    ]


# --- the two leaks that would spoil every score ---------------------------------------------


def test_no_heldout_company_in_train(corpus: pl.DataFrame) -> None:
    assert heldout_companies_in_train(corpus) == set()
    heldout = set(corpus.filter(pl.col("heldout_company"))["cik"])
    assert heldout == {cik for cik in CIKS if is_heldout(cik, RULES)}
    assert heldout
    check_splits(corpus, RULES)


def test_no_train_filing_after_cutoff(corpus: pl.DataFrame) -> None:
    assert train_filings_after_cutoff(corpus) == []
    assert corpus.filter(pl.col("split") == "train").height > 0
    check_splits(corpus, RULES)


def test_a_heldout_company_put_into_train_is_found(corpus: pl.DataFrame) -> None:
    cik = next(cik for cik in CIKS if is_heldout(cik, RULES))
    # The column is made to lie too, so only the company number gives it away.
    broken = corpus.with_columns(
        split=pl.when(pl.col("cik") == cik).then(pl.lit("train")).otherwise("split"),
        heldout_company=pl.col("heldout_company") & (pl.col("cik") != cik),
    )
    assert heldout_companies_in_train(broken) == {cik}
    with pytest.raises(SplitLeak, match="held-out"):
        check_splits(broken, RULES)


def test_a_late_filing_put_into_train_is_found(corpus: pl.DataFrame) -> None:
    late = corpus.filter((pl.col("split") == "validation") & ~pl.col("heldout_company"))
    accession = late["accession"][0]
    broken = corpus.with_columns(
        split=pl.when(pl.col("accession") == accession).then(pl.lit("train")).otherwise("split")
    )
    assert train_filings_after_cutoff(broken) == [accession]
    with pytest.raises(SplitLeak, match=accession):
        check_splits(broken, RULES)


def test_a_copy_across_splits_is_found(corpus: pl.DataFrame) -> None:
    text = corpus.filter(pl.col("split") == "train")["text"][0]
    accession = corpus.filter(pl.col("split") == "test")["accession"][0]
    broken = corpus.with_columns(
        text=pl.when(pl.col("accession") == accession)
        .then(pl.lit(text.upper()))
        .otherwise(pl.col("text"))
    )
    with pytest.raises(SplitLeak, match="same text"):
        check_splits(broken, RULES)


# --- splits by time -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("utc", "split"),
    [
        ("2019-01-01T04:59:59", None),
        ("2019-01-01T05:00:00", "train"),
        ("2023-01-01T04:59:59", "train"),
        ("2023-01-01T05:00:00", "validation"),
        ("2024-01-01T04:59:59", "validation"),
        ("2024-01-01T05:00:00", "test"),
        ("2026-01-01T04:59:59", "test"),
        ("2026-01-01T05:00:00", None),
    ],
)
def test_years_end_at_midnight_in_new_york(utc: str, split: str | None) -> None:
    assert split_for(datetime.fromisoformat(utc).replace(tzinfo=UTC), RULES) == split


def test_rules_are_the_agreed_ones() -> None:
    assert RULES.first_day == date(2019, 1, 1)
    assert RULES.last_day == {
        "train": date(2022, 12, 31),
        "validation": date(2023, 12, 31),
        "test": date(2025, 12, 31),
    }
    assert RULES.heldout_share == 0.2


# --- held-out companies ---------------------------------------------------------------------


def test_adding_a_company_moves_no_other() -> None:
    before = {cik: is_heldout(cik, RULES) for cik in CIKS}
    some = unsplit().filter(pl.col("cik") != 1010)
    small = assign_splits(some, RULES)[0]
    large = assign_splits(unsplit(), RULES)[0]
    assert {cik: is_heldout(cik, RULES) for cik in [*CIKS, 5, 99_999]}.items() >= before.items()
    assert large.filter(pl.col("cik") != 1010).equals(small)


def test_about_a_fifth_of_companies_is_held_out() -> None:
    share = sum(is_heldout(cik, RULES) for cik in range(1, 20_001)) / 20_000
    assert 0.19 < share < 0.21


def test_another_seed_picks_other_companies() -> None:
    other = SplitRules(RULES.first_day, RULES.last_day, RULES.heldout_share, "another")
    assert [is_heldout(c, RULES) for c in CIKS] != [is_heldout(c, other) for c in CIKS]


def test_dropped_filings_are_counted_by_reason(corpus: pl.DataFrame) -> None:
    everything = unsplit()
    kept, dropped = assign_splits(everything, RULES)
    assert set(dropped) == {"outside the dates", "held-out company before validation"}
    assert kept.height + sum(dropped.values()) == everything.height
    early = everything.filter(
        pl.col("cik").is_in([c for c in CIKS if is_heldout(c, RULES)])
        & (pl.col("acceptance_ts") >= datetime(2019, 1, 1, 5, tzinfo=UTC))
        & (pl.col("acceptance_ts") < datetime(2023, 1, 1, 5, tzinfo=UTC))
    )
    assert dropped["held-out company before validation"] == early.height > 0


def test_result_is_a_valid_corpus_and_does_not_depend_on_row_order(corpus: pl.DataFrame) -> None:
    schemas.validate_corpus(corpus)
    shuffled = unsplit().sample(fraction=1.0, shuffle=True, seed=3)
    assert assign_splits(shuffled, RULES)[0].equals(corpus)


# --- copies ---------------------------------------------------------------------------------


def copies(*rows: tuple[str, str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "accession": [f"0000000001-20-{n:06d}" for n in range(len(rows))],
            "split": [split for split, _ in rows],
            "text": [text for _, text in rows],
        }
    )


def test_copies_across_splits_are_removed_and_counted() -> None:
    kept, removed = remove_copies(
        copies(
            ("test", "Apple issued a PRESS release on May 2, 2024."),
            ("train", "Apple issued a press release on May 1, 2021."),
            ("validation", "Apple issued a press\u00a0release, on May 12, 2023"),
            ("validation", "A new office was opened."),
            ("test", "A new office was opened."),
            ("test", "Something only said here."),
        )
    )
    assert kept["split"].to_list() == ["train", "validation", "test"]
    assert kept["text"][-1] == "Something only said here."
    assert removed == {"validation": 1, "test": 2}


def test_copies_inside_one_split_stay() -> None:
    df = copies(("train", "Same words."), ("train", "Same words."), ("test", "Other words."))
    kept, removed = remove_copies(df)
    assert kept.equals(df)
    assert removed == {}


# --- labels ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        (("2.02", "9.01"), ["item_2_02"]),
        (("8.01", "1.01", "2.03"), ["item_1_01", "item_2_03", "item_8_01"]),
        (("5.02", "5.02"), ["item_5_02"]),
        (("1.05",), ["other"]),
        (("3.03", "5.03", "5.05", "9.01"), ["item_5_03", "other"]),
        (("9.01",), []),
        ((), []),
    ],
)
def test_labels_for_items(items: tuple[str, ...], expected: list[str]) -> None:
    assert labels_for(items) == expected


@pytest.mark.parametrize(
    ("form", "items", "reason"),
    [
        ("8-K", ("2.02", "9.01"), None),
        ("8-K/A", ("2.02",), "amendment"),
        ("8-K", ("9.01",), "only exhibits"),
        ("8-K", (), "no items"),
        ("8-K12B", ("8.01",), "not an 8-K"),
        ("10-Q", (), "not an 8-K"),
    ],
)
def test_drop_reasons(form: str, items: tuple[str, ...], reason: str | None) -> None:
    assert drop_reason(form, items) == reason


# --- the rules file -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        lambda text: text.replace("train: 2022-12-31", "train: 2024-12-31"),
        lambda text: text.replace("share: 0.2", "share: 20"),
        lambda text: text.replace("seed:", "sead:"),
    ],
    ids=["order", "share", "name"],
)
def test_a_broken_rules_file_is_refused(
    change: Callable[[str], str], tmp_path_factory: pytest.TempPathFactory
) -> None:
    from filing_nlp.corpus.splits import SPLITS_PATH

    original = SPLITS_PATH.read_text(encoding="utf-8")
    assert change(original) != original
    path = tmp_path_factory.mktemp("rules") / "splits.yaml"
    path.write_text(change(original), encoding="utf-8")
    with pytest.raises(schemas.SchemaError, match=r"splits\.yaml"):
        load_split_rules(path)

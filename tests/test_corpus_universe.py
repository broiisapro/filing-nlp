"""The committed list of companies, and how it is made."""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from filing_nlp.corpus.splits import is_heldout, load_split_rules
from filing_nlp.corpus.universe import (
    TICKERS_URL,
    Company,
    choose_companies,
    load_universe,
    write_universe,
)
from filing_nlp.schemas import SchemaError
from filing_nlp.sec.client import Filing, SecNotFound

RULES = load_split_rules()


class FakeSec:
    """Company 1 and 4 file 8-Ks, 2 files 6-Ks, 3 is unknown and 5 only started in 2026."""

    def get(self, url: str) -> bytes:
        assert url == TICKERS_URL
        rows = [(1, "ONE"), (2, "TWO"), (1, "ONE-B"), (3, "THREE"), (5, "FIVE"), (4, "FOUR")]
        return json.dumps(
            {
                str(n): {"cik_str": cik, "ticker": ticker, "title": f"Company {cik}"}
                for n, (cik, ticker) in enumerate(rows)
            }
        ).encode()

    def filings(self, cik: int, *, since: datetime | None = None) -> list[Filing]:
        if cik == 3:
            raise SecNotFound("no such company")
        form = "6-K" if cik == 2 else "8-K"
        when = datetime(2026 if cik == 5 else 2020, 6, 1, tzinfo=UTC)
        return [Filing(f"{cik:010d}-20-000001", cik, f"Company {cik}", form, when, (), "a.htm")]


def test_companies_that_file_8ks_are_taken_in_order_once_each() -> None:
    companies = choose_companies(FakeSec(), RULES, size=2, as_of=date(2026, 12, 22))
    assert [(c.cik, c.ticker) for c in companies] == [(1, "ONE"), (4, "FOUR")]
    assert companies[0] == Company(1, "ONE", "Company 1", date(2026, 12, 22))


def test_a_list_that_runs_out_is_an_error() -> None:
    with pytest.raises(ValueError, match="only 2"):
        choose_companies(FakeSec(), RULES, size=3, as_of=date(2026, 12, 22))


def test_a_list_survives_being_written_and_read(tmp_path: Path) -> None:
    companies = [Company(7, "SEV", 'Seven, "The" Co', date(2026, 12, 22))]
    write_universe(companies, tmp_path / "u.csv")
    assert load_universe(tmp_path / "u.csv") == companies


@pytest.mark.parametrize(
    "content",
    [
        "",
        "cik,ticker\n1,ONE\n",
        "cik,ticker,company,as_of\n",
        "cik,ticker,company,as_of\n1,ONE,One,2026-12-22\n1,ONEB,One,2026-12-22\n",
        "cik,ticker,company,as_of\nx,ONE,One,2026-12-22\n",
    ],
    ids=["empty", "columns", "no rows", "repeated", "not a number"],
)
def test_a_broken_list_is_refused(tmp_path: Path, content: str) -> None:
    path = tmp_path / "u.csv"
    path.write_text(content)
    with pytest.raises(SchemaError, match=r"u\.csv"):
        load_universe(path)


def test_the_committed_list() -> None:
    companies = load_universe()
    assert len(companies) == 300
    assert len({c.as_of for c in companies}) == 1
    heldout = sum(is_heldout(c.cik, RULES) for c in companies)
    assert 45 <= heldout <= 75

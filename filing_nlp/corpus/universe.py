"""The companies in the corpus.

`configs/universe.csv` was made once and is committed, so everyone builds the same corpus:

    python -m filing_nlp.corpus.universe --data data --out configs/universe.csv

It holds today's largest companies. Companies that shrank, merged or closed since 2019 are missing.
"""

import argparse
import csv
import json
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import NamedTuple, Protocol

from filing_nlp.corpus.splits import NEW_YORK, SplitRules, load_split_rules, split_for
from filing_nlp.schemas import SchemaError
from filing_nlp.sec.client import Filing, SecClient, SecNotFound

UNIVERSE_PATH = Path(__file__).resolve().parents[2] / "configs" / "universe.csv"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SIZE = 300


class Company(NamedTuple):
    cik: int
    ticker: str
    company: str
    as_of: date
    """The day SEC's list was downloaded. Its order follows market value and changes daily."""


class Sec(Protocol):
    def get(self, url: str) -> bytes: ...
    def filings(self, cik: int, *, since: datetime | None = None) -> list[Filing]: ...


def choose_companies(sec: Sec, rules: SplitRules, *, size: int, as_of: date) -> list[Company]:
    """The first `size` companies in SEC's order that filed an 8-K within the dates.

    Foreign companies report on Form 6-K and funds on other forms, so they are passed over. A
    company with several share classes is listed once, under its first ticker.
    """
    since = datetime.combine(rules.first_day, time.min, NEW_YORK).astimezone(UTC)
    seen: set[int] = set()
    chosen: list[Company] = []
    for row in json.loads(sec.get(TICKERS_URL)).values():
        cik = int(row["cik_str"])
        if cik in seen:
            continue
        seen.add(cik)
        try:
            filings = sec.filings(cik, since=since)
        except SecNotFound:
            continue
        if any(f.form == "8-K" and split_for(f.accepted, rules) for f in filings):
            chosen.append(Company(cik, row["ticker"], row["title"], as_of))
        if len(chosen) == size:
            return chosen
    raise ValueError(f"only {len(chosen)} companies filed an 8-K, wanted {size}")


def load_universe(path: Path = UNIVERSE_PATH) -> list[Company]:
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(Company._fields):
            raise SchemaError(f"{path}: the columns must be {', '.join(Company._fields)}")
        try:
            companies = [
                Company(
                    int(row["cik"]),
                    row["ticker"],
                    row["company"],
                    date.fromisoformat(row["as_of"]),
                )
                for row in reader
            ]
        except (TypeError, ValueError) as error:
            raise SchemaError(f"{path}: line {reader.line_num}: {error}") from error
    if not companies:
        raise SchemaError(f"{path}: no companies")
    if len({company.cik for company in companies}) != len(companies):
        raise SchemaError(f"{path}: a company is listed twice")
    return companies


def write_universe(companies: list[Company], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(Company._fields)
        writer.writerows(companies)


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose the companies for the corpus.")
    parser.add_argument("--data", type=Path, required=True, help="folder for raw SEC files")
    parser.add_argument("--out", type=Path, default=UNIVERSE_PATH)
    parser.add_argument("--size", type=int, default=SIZE)
    parser.add_argument("--as-of", type=date.fromisoformat, default=datetime.now(NEW_YORK).date())
    args = parser.parse_args()
    with SecClient(args.data) as sec:
        companies = choose_companies(sec, load_split_rules(), size=args.size, as_of=args.as_of)
    write_universe(companies, args.out)
    print(f"{len(companies)} companies written to {args.out}")


if __name__ == "__main__":
    main()

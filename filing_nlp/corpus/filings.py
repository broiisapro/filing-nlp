"""Which filings go into the corpus, decided once for both `fetch` and `build-corpus`."""

from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime
from typing import Protocol

from filing_nlp.corpus.labels import drop_reason
from filing_nlp.corpus.splits import (
    SplitRules,
    first_moment,
    is_heldout,
    split_for,
    split_problem,
)
from filing_nlp.corpus.universe import Company
from filing_nlp.sec.client import Filing


class Lists(Protocol):
    def filings(self, cik: int, *, since: datetime | None = None) -> list[Filing]: ...


def list_filings(
    sec: Lists, companies: Iterable[Company], rules: SplitRules
) -> list[tuple[Filing, str | None]]:
    """Every kind of 8-K within the dates, each with the reason it can't be used or None."""
    found = [
        filing
        for company in companies
        for filing in sec.filings(company.cik, since=first_moment(rules))
        if filing.form.startswith("8-K") and split_for(filing.accepted, rules)
    ]
    # Companies can file together, for example a parent and its subsidiary. EDGAR then lists the
    # same filing under each of them.
    owners: dict[str, list[int]] = defaultdict(list)
    for filing in found:
        owners[filing.accession].append(filing.cik)

    def reason(filing: Filing) -> str | None:
        together = owners[filing.accession]
        if len({is_heldout(cik, rules) for cik in together}) > 1:
            return "shared by held-out and other companies"
        if filing.cik != together[0]:
            return "also listed under another company"
        return drop_reason(filing.form, filing.items) or split_problem(
            filing.accepted, filing.cik, rules
        )

    return [(filing, reason(filing)) for filing in found]

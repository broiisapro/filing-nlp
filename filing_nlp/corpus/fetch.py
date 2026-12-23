"""The `fetch` command: download the lists of filings and every document the corpus needs.

For the guidance task that is each filing's index page and press release instead.

This takes hours, so it can be stopped at any time. The same line continues where it stopped.
"""

import argparse
import json
import sys
import time
from contextlib import suppress
from pathlib import Path

from filing_nlp.corpus.filings import list_filings
from filing_nlp.corpus.guidance import NoRelease, release, reports_results
from filing_nlp.corpus.splits import SplitRules, load_split_rules
from filing_nlp.corpus.universe import Company, load_universe, write_universe
from filing_nlp.schemas import SchemaError
from filing_nlp.sec.cache import CacheError
from filing_nlp.sec.client import Filing, SecClient, SecError, SecForbidden, SecNotFound

# Written beside the raw files, for `build-corpus`.
UNIVERSE_NAME = "universe.csv"
UNAVAILABLE_NAME = "unavailable.json"
UNAVAILABLE_RELEASES_NAME = "unavailable-releases.json"

# One bad document is skipped. Several in a row mean that SEC or the network is down.
MAX_FAILURES_IN_A_ROW = 3
REPORT_EVERY = 500


def _universe_to_keep(out: Path, companies: list[Company], limited: bool) -> list[Company]:
    """A trial with a few companies must not shrink a folder that already has more."""
    path = out / UNIVERSE_NAME
    if limited and path.is_file():
        known = load_universe(path)
        if {company.cik for company in companies} <= {company.cik for company in known}:
            return known
    return companies


def read_unavailable(folder: Path, *, releases: bool = False) -> set[str]:
    """Filings whose document, or press release, SEC doesn't have."""
    path = folder / (UNAVAILABLE_RELEASES_NAME if releases else UNAVAILABLE_NAME)
    return set(json.loads(path.read_text())) if path.is_file() else set()


def _get_release(sec: SecClient, filing: Filing) -> None:
    with suppress(NoRelease):  # The build reads the same page and counts the reason.
        release(sec, filing)


def fetch(
    sec: SecClient,
    out: Path,
    companies: list[Company],
    rules: SplitRules,
    *,
    keep_notes: bool = True,
    limited: bool = False,
    releases: bool = False,
) -> int:
    """Download what is missing. Returns 0 only if everything the corpus needs is there."""
    unavailable: list[str] = []
    failed: list[str] = []
    in_a_row = 0
    start = time.monotonic()
    if keep_notes:
        # First, so that a build after a stopped download misses files instead of companies.
        write_universe(_universe_to_keep(out, companies, limited), out / UNIVERSE_NAME)
    try:
        print(f"reading the lists of {len(companies)} companies", flush=True)
        wanted = [
            filing
            for filing, reason in list_filings(sec, companies, rules)
            if reason is None and (not releases or reports_results(filing))
        ]
        print(f"{len(wanted)} documents needed", flush=True)
        for done, filing in enumerate(wanted, start=1):
            try:
                if releases:
                    _get_release(sec, filing)
                else:
                    sec.document(filing)
                in_a_row = 0
            except SecNotFound:
                unavailable.append(filing.accession)
            except SecForbidden:
                raise
            except (SecError, SchemaError) as error:
                print(error, file=sys.stderr)
                failed.append(filing.accession)
                in_a_row += 1
                if in_a_row == MAX_FAILURES_IN_A_ROW:
                    print("too many failures in a row, so this stops here", file=sys.stderr)
                    break
            if done % REPORT_EVERY == 0:
                minutes = (time.monotonic() - start) / 60
                print(f"{done} of {len(wanted)} after {minutes:.0f} minutes", flush=True)
    except (SecError, CacheError) as error:
        print(error, file=sys.stderr)
        return 1
    if failed:
        print("some documents failed; run the same line again to get the rest", file=sys.stderr)
        return 1
    if keep_notes:
        others = read_unavailable(out, releases=releases) - {filing.accession for filing in wanted}
        notes = json.dumps(sorted(others.union(unavailable)), indent=1)
        name = UNAVAILABLE_RELEASES_NAME if releases else UNAVAILABLE_NAME
        (out / name).write_text(notes + "\n")
    present = len(wanted) - len(unavailable)
    print(f"{present} documents are here, {len(unavailable)} not available at SEC")
    return 0


def run(args: argparse.Namespace) -> int:
    root = Path(args.fixtures if args.offline else args.out)
    universe = root / UNIVERSE_NAME if args.offline else Path(args.universe)
    try:
        companies = load_universe(universe)[: args.limit]
        with SecClient(root, offline=args.offline) as sec:
            return fetch(
                sec,
                root,
                companies,
                load_split_rules(),
                keep_notes=not args.offline,
                limited=args.limit is not None,
                releases=getattr(args, "task", "events") == "guidance",
            )
    except (OSError, SchemaError, SecError, CacheError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped; run the same line to continue", file=sys.stderr)
        return 1

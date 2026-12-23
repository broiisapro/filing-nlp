"""The `fetch` command: download the lists of filings and every document the corpus needs.

For the guidance task that is each filing's index page and press release instead.

This takes hours, so it can be stopped at any time. The same line continues where it stopped.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable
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


def read_unavailable(folder: Path, name: str = UNAVAILABLE_NAME) -> set[str]:
    """Filings whose document SEC doesn't have."""
    path = folder / name
    return set(json.loads(path.read_text())) if path.is_file() else set()


def fetch(
    sec: SecClient,
    out: Path,
    companies: list[Company],
    rules: SplitRules,
    *,
    keep_notes: bool = True,
    limited: bool = False,
) -> int:
    """Download what is missing. Returns 0 only if everything the corpus needs is there."""

    def wanted() -> list[Filing]:
        return [f for f, reason in list_filings(sec, companies, rules) if reason is None]

    if keep_notes:
        # First, so that a build after a stopped download misses files instead of companies.
        write_universe(_universe_to_keep(out, companies, limited), out / UNIVERSE_NAME)
    notes = out / UNAVAILABLE_NAME if keep_notes else None
    return _download(wanted, sec.document, notes, len(companies))


def fetch_releases(
    sec: SecClient,
    out: Path,
    companies: list[Company],
    rules: SplitRules,
    *,
    keep_notes: bool = True,
    limited: bool = False,
) -> int:
    """The same for press releases, from the same filings that `fetch` lists."""

    def wanted() -> list[Filing]:
        listed = list_filings(sec, companies, rules)
        return [f for f, reason in listed if reason is None and reports_results(f)]

    def get(filing: Filing) -> None:
        with suppress(NoRelease):  # Counted by the build, which reads the same page.
            release(sec, filing)

    if keep_notes:
        write_universe(_universe_to_keep(out, companies, limited), out / UNIVERSE_NAME)
    notes = out / UNAVAILABLE_RELEASES_NAME if keep_notes else None
    return _download(wanted, get, notes, len(companies))


def _download(
    list_wanted: Callable[[], list[Filing]],
    get: Callable[[Filing], object],
    notes: Path | None,
    companies: int,
) -> int:
    unavailable: list[str] = []
    failed: list[str] = []
    in_a_row = 0
    start = time.monotonic()
    try:
        print(f"reading the lists of {companies} companies", flush=True)
        wanted = list_wanted()
        print(f"{len(wanted)} documents needed", flush=True)
        for done, filing in enumerate(wanted, start=1):
            try:
                get(filing)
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
    if notes:
        others = read_unavailable(notes.parent, notes.name) - {f.accession for f in wanted}
        notes.write_text(json.dumps(sorted(others.union(unavailable)), indent=1) + "\n")
    present = len(wanted) - len(unavailable)
    print(f"{present} documents are here, {len(unavailable)} not available at SEC")
    return 0


def run(args: argparse.Namespace) -> int:
    root = Path(args.fixtures if args.offline else args.out)
    universe = root / UNIVERSE_NAME if args.offline else Path(args.universe)
    download = fetch_releases if getattr(args, "task", "events") == "guidance" else fetch
    try:
        companies = load_universe(universe)[: args.limit]
        with SecClient(root, offline=args.offline) as sec:
            return download(
                sec,
                root,
                companies,
                load_split_rules(),
                keep_notes=not args.offline,
                limited=args.limit is not None,
            )
    except (OSError, SchemaError, SecError, CacheError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped; run the same line to continue", file=sys.stderr)
        return 1

"""The document of a filing, asked for by accession number.

SEC lists filings by company, and an accession number does not say whose filing it is: its first
ten digits are those of whoever sent it in, often an agent. So the company lists are searched,
first those already saved, then SEC's, for that number and the companies in the universe.
A list or a document that is saved is never asked for again.
"""

import logging
import re
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx

from filing_nlp.corpus.universe import load_universe
from filing_nlp.sec.cache import CacheError, NotInCache, path_for
from filing_nlp.sec.client import (
    SUBMISSIONS,
    Filing,
    SecClient,
    SecError,
    SecForbidden,
    SecNotFound,
)
from filing_nlp.serve.errors import BadInput, NotFound, RequestError, Unavailable

_ACCESSION = re.compile(r"([0-9]{10})-([0-9]{2})-[0-9]{6}")
_LIST_NAME = re.compile(r"CIK([0-9]{10})\.json")
# The client waits up to ten minutes for SEC, which suits a download but not someone waiting for
# an answer. A wait longer than this ends the request instead.
MAX_WAIT_SECONDS = 10.0
# How long one request spends looking through SEC's company lists. A number that no company has
# would otherwise mean hundreds of lists and more than a minute. What was read is remembered, so
# asking again carries on from there.
SEARCH_SECONDS = 15.0

_log = logging.getLogger(__name__)


class _Busy(SecError):
    """SEC asks for a longer wait than a request is kept for."""


def _wait(seconds: float) -> None:
    if seconds > MAX_WAIT_SECONDS:
        raise _Busy(f"SEC asks to wait {seconds:.0f} seconds")
    time.sleep(seconds)


def _earliest(year: str) -> datetime:
    """A number is given when a filing is sent, so none was accepted before its number's year.

    The start of that year, and no earlier: a download of recent years has no older lists.
    """
    two = int(year)
    return datetime((1900 if two >= 90 else 2000) + two, 1, 1, tzinfo=UTC)


class FilingStore:
    """Saved filings in `data`, added to from SEC when something is not there.

    One store keeps one client, so SEC's limit on requests holds from one request to the next.
    Once it has asked SEC for anything, it holds the folder until `close`.
    """

    def __init__(
        self,
        data: Path,
        *,
        companies: Sequence[int] | None = None,
        user_agent: str | None = None,
        transport: httpx.BaseTransport | None = None,
        search_seconds: float = SEARCH_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.data = data
        self._search_seconds = search_seconds
        self._clock = clock
        self._companies = companies
        self._user_agent = user_agent
        self._transport = transport
        self._saved: SecClient | None = None
        self._live: SecClient | None = None
        self._filings: dict[str, Filing] = {}
        self._read: dict[int, datetime] = {}  # company: how far back its lists have been read
        self._lock = threading.Lock()

    def documents(self, accessions: Sequence[str]) -> list[bytes]:
        """The main document of each filing, as SEC sent it, in the order asked."""
        for number, accession in enumerate(accessions):
            if not _ACCESSION.fullmatch(accession):
                raise BadInput(
                    f"accessions.{number}: an accession number looks like 0000320193-24-000001"
                )
        deadline = self._clock() + self._search_seconds
        if not self._lock.acquire(timeout=self._search_seconds):
            raise Unavailable("the server is busy looking for other filings; try again shortly")
        try:
            try:
                return [self._document(accession, deadline) for accession in accessions]
            except RequestError:
                raise
            except SecForbidden as error:
                raise Unavailable(str(error)) from error
            except SecError as error:
                _log.warning("SEC could not be asked: %s", error)
                raise Unavailable("SEC could not be asked just now; try again later") from error
            except (CacheError, OSError, ValueError) as error:
                _log.error("the saved filings cannot be used: %s", error)
                raise Unavailable(
                    "the saved filings cannot be used; a download may be running, "
                    "and the server's log says more"
                ) from error
        finally:
            self._lock.release()

    def close(self) -> None:
        with self._lock:
            for client in (self._saved, self._live):
                if client is not None:
                    client.close()
            self._saved = self._live = None

    def _document(self, accession: str, deadline: float) -> bytes:
        filing = self._find(accession, deadline)
        if not filing.form.startswith("8-K"):
            raise BadInput(f"{accession} is a {filing.form} filing, not an 8-K")
        try:
            saved = self._on_disk()
            if saved is not None:
                try:
                    return saved.document(filing)
                except NotInCache:
                    pass
            return self._at_sec(accession).document(filing)
        except SecNotFound as error:
            raise NotFound(f"SEC has no document for {accession}") from error

    def _find(self, accession: str, deadline: float) -> Filing:
        if accession in self._filings:
            return self._filings[accession]
        match = _ACCESSION.fullmatch(accession)
        assert match is not None, "checked by `documents`"
        sender, since = int(match[1]), _earliest(match[2])

        saved = self._on_disk()
        if saved is not None:
            lists = self._saved_lists()
            first = [sender] if sender in lists else []
            filing = self._search(saved, [*first, *lists], accession, since)
            if filing is not None:
                return filing
        live = self._at_sec(accession)
        filing = self._search(live, [sender, *self._universe()], accession, since, deadline)
        if filing is None:
            raise NotFound(
                f"no filing {accession} among those of the companies searched; "
                "only the companies of the universe are searched at SEC"
            )
        return filing

    def _search(
        self,
        client: SecClient,
        companies: Iterable[int],
        accession: str,
        since: datetime,
        deadline: float | None = None,
    ) -> Filing | None:
        read = 0
        for cik in companies:
            if cik in self._read and self._read[cik] <= since:
                continue
            # At least one list first, so that asking again always gets further.
            if deadline is not None and read and self._clock() >= deadline:
                raise Unavailable(
                    f"{accession} has not turned up after {self._search_seconds:.0f} seconds "
                    "in SEC's company lists; ask again to carry on from there"
                )
            read += 1
            try:
                filings = client.filings(cik, since=since)
            except NotInCache:
                continue  # Not all of its lists are saved.
            except SecNotFound:
                filings = []  # The number of an agent, with no list of its own.
            for filing in filings:
                self._filings.setdefault(filing.accession, filing)
            self._read[cik] = since
            if accession in self._filings:
                return self._filings[accession]
        return None

    def _on_disk(self) -> SecClient | None:
        """A client that reads what is saved, or None if nothing is."""
        if self._live is not None:
            return self._live  # It reads the saved files too, and knows the newest ones.
        if self._saved is None and (self.data / "manifest.jsonl").is_file():
            self._saved = SecClient(self.data, offline=True)
        return self._saved

    def _at_sec(self, accession: str) -> SecClient:
        if self._live is None:
            try:
                self._live = SecClient(
                    self.data,
                    user_agent=self._user_agent,
                    transport=self._transport,
                    clock=self._clock,
                    sleep=_wait,
                )
            except SecError as error:  # No SEC_USER_AGENT.
                raise Unavailable(
                    f"{accession} is not among the saved filings, and SEC cannot be asked: {error}"
                ) from error
        return self._live

    def _saved_lists(self) -> list[int]:
        folder = self.data / Path(path_for(f"{SUBMISSIONS}CIK.json")).parent
        found = (_LIST_NAME.fullmatch(path.name) for path in folder.glob("CIK*.json"))
        return sorted(int(match[1]) for match in found if match)

    def _universe(self) -> Sequence[int]:
        if self._companies is None:
            self._companies = [company.cik for company in load_universe()]
        return self._companies

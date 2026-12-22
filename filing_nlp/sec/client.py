"""Lists of filings and their documents, from SEC or from files saved earlier.

    with SecClient(Path("data")) as sec:
        for filing in sec.filings(320193):
            html = sec.document(filing)

Every file is kept after the first download and never asked for again. That includes the list of
a company's filings: to see newer filings, start a new folder.
"""

import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from urllib.parse import quote

import httpx

from filing_nlp.sec.cache import RawCache
from filing_nlp.sec.limiter import RateLimiter

SUBMISSIONS = "https://data.sec.gov/submissions/"
ARCHIVES = "https://www.sec.gov/Archives/edgar/data"

# Doubling from 5 seconds, eight tries take more than ten minutes. That is how long SEC blocks a
# caller that went over its limit.
MAX_TRIES = 8
FIRST_WAIT_SECONDS = 5.0
TIMEOUT_SECONDS = 60.0

_log = logging.getLogger(__name__)

_COLUMNS = ("accessionNumber", "form", "acceptanceDateTime", "items", "primaryDocument")

_FORBIDDEN = (
    "SEC refused the request (403), so nothing more was asked. Check that SEC_USER_AGENT holds "
    "your name and a working email address, and that nothing else on this network is downloading "
    "from sec.gov. Then wait ten minutes before trying again."
)


class SecError(Exception):
    """SEC couldn't be asked, or gave an answer that can't be used."""


class SecForbidden(SecError):
    """SEC refused this caller. Asking again makes it worse."""


class SecNotFound(SecError):
    """SEC has no such file."""


@dataclass(frozen=True)
class Filing:
    accession: str
    cik: int
    company: str
    form: str
    accepted: datetime
    """In UTC."""
    items: tuple[str, ...]
    """Item codes as EDGAR lists them, for example ("2.02", "9.01")."""
    primary_document: str

    @property
    def url(self) -> str:
        return document_url(self.cik, self.accession, self.primary_document)


def document_url(cik: int, accession: str, document: str) -> str:
    return f"{ARCHIVES}/{cik}/{accession.replace('-', '')}/{quote(document)}"


class SecClient:
    def __init__(
        self,
        root: Path,
        *,
        offline: bool = False,
        user_agent: str | None = None,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._sleep = sleep
        self._limiter = RateLimiter(clock=clock, sleep=sleep)
        self._refused = False
        self._http: httpx.Client | None = None
        if not offline:
            agent = (user_agent or os.environ.get("SEC_USER_AGENT") or "").strip()
            if not agent:
                raise SecError(
                    "SEC_USER_AGENT is not set. SEC requires a name and an email address with "
                    'every request, for example SEC_USER_AGENT="Your Name you@example.com"'
                )
        self._cache = RawCache(root, offline=offline)
        if not offline:
            self._http = httpx.Client(
                headers={"User-Agent": agent},
                transport=transport,
                timeout=TIMEOUT_SECONDS,
                # A redirect would skip the limiter and could send the email address elsewhere.
                follow_redirects=False,
            )

    def get(self, url: str) -> bytes:
        """The file at this URL, downloaded only if it isn't saved yet."""
        content = self._cache.read(url)
        if content is None:
            content = self._download(url)
            self._cache.write(url, content)
        return content

    def _download(self, url: str) -> bytes:
        assert self._http is not None, "offline reads never get here"
        if self._refused:
            raise SecForbidden(_FORBIDDEN)
        problem = ""
        for attempt in range(MAX_TRIES):
            asked_to_wait = 0.0
            self._limiter.wait()
            try:
                response = self._http.get(url)
            except httpx.TransportError as error:
                problem = f"{type(error).__name__}: {error}"
            else:
                status = response.status_code
                if status == 200 and response.content:
                    return response.content
                if status == 403:
                    self._refused = True
                    raise SecForbidden(_FORBIDDEN)
                if status == 404:
                    raise SecNotFound(f"SEC has no file at {url}")
                if status not in {200, 429} and status < 500:
                    raise SecError(f"unexpected answer {status} for {url}")
                problem = f"status {status}" if status != 200 else "an empty file"
                asked_to_wait = _retry_after(response)
            if attempt < MAX_TRIES - 1:
                wait = max(FIRST_WAIT_SECONDS * 2**attempt, asked_to_wait)
                _log.warning("%s for %s; trying again in %.0f seconds", problem, url, wait)
                self._sleep(wait)
        raise SecError(
            f"gave up on {url} after {MAX_TRIES} tries; the last one ended with {problem}"
        )

    def filings(self, cik: int, *, since: datetime | None = None) -> list[Filing]:
        """Every filing of a company, newest file first, optionally only those accepted since.

        The main file holds only the newest filings. Large filers have dozens of older files, and
        without them whole years would be missing without any error.
        """
        name = f"CIK{cik:010d}.json"
        main = self._json(name)
        try:
            company = main["name"]
            pages = [(name, main["filings"]["recent"])]
            for older in main["filings"]["files"]:
                if since is None or _may_reach(older["filingTo"], since):
                    pages.append((older["name"], self._json(older["name"])))
        except (KeyError, TypeError) as error:
            raise SecError(f"{name} doesn't have the expected fields: {error!r}") from error

        found: dict[str, Filing] = {}
        for page_name, page in pages:
            for filing in _read_page(page_name, page, cik, company):
                if since is None or filing.accepted >= since:
                    found.setdefault(filing.accession, filing)
        return list(found.values())

    def document(self, filing: Filing) -> bytes:
        """The main document of a filing, as SEC sent it."""
        if not filing.primary_document:
            raise SecNotFound(f"{filing.accession} has no primary document")
        return self.get(filing.url)

    def _json(self, name: str) -> Any:
        try:
            return json.loads(self.get(SUBMISSIONS + name))
        except ValueError as error:
            raise SecError(f"{name} is not valid JSON: {error}") from error

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
        self._cache.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()


def _may_reach(last_filing_date: str, since: datetime) -> bool:
    """Filing dates are in US time and can be a few days after acceptance, so leave a margin."""
    return date.fromisoformat(last_filing_date) >= since.date() - timedelta(days=7)


def _read_page(name: str, page: Any, cik: int, company: str) -> list[Filing]:
    try:
        rows = list(zip(*(page[column] for column in _COLUMNS), strict=True))
        return [
            Filing(
                accession=accession,
                cik=cik,
                company=company,
                form=form,
                accepted=_utc(accepted),
                items=tuple(item.strip() for item in items.split(",") if item.strip()),
                primary_document=document,
            )
            for accession, form, accepted, items, document in rows
        ]
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise SecError(f"{name} doesn't have the expected columns: {error!r}") from error


def _utc(value: str) -> datetime:
    moment = datetime.fromisoformat(value)
    if moment.tzinfo is None:
        raise ValueError(f"acceptance time without a time zone: {value}")
    return moment.astimezone(UTC)


def _retry_after(response: httpx.Response) -> float:
    """Seconds the server asked for, given either as a number or as a date. 0 if it didn't."""
    value = response.headers.get("retry-after", "").strip()
    if value.isdigit():
        return float(value)
    try:
        return max(0.0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError):
        return 0.0

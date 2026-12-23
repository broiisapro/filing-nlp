"""Finding a filing by its accession number, in saved files or at SEC. No test uses the network."""

import json
import shutil
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from filing_nlp.sec.cache import RawCache, path_for
from filing_nlp.sec.client import SUBMISSIONS, SecClient, document_url
from filing_nlp.serve.errors import BadInput, NotFound, Unavailable
from filing_nlp.serve.filings import SEARCH_SECONDS, FilingStore

FIXTURES = Path(__file__).parent / "fixtures" / "sec"

APPLE = "0000320193-25-000007"
# Filed by an agent, so its first ten digits are not the company's number (8670).
BY_AGENT = "0000950142-25-001211"
# Only in the company's older list, and filed by an agent.
IN_OLDER_LIST = "0001140361-19-001470"
AMENDMENT = "0001193125-22-304473"
AGENT = "Test Person test@example.com"


@pytest.fixture(autouse=True)
def no_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)


def saved_document(accession: str) -> bytes:
    for line in (FIXTURES / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if accession.replace("-", "") in entry["url"]:
            return (FIXTURES / entry["path"]).read_bytes()
    raise AssertionError(f"no fixture for {accession}")


class FakeSec:
    """SEC, answering from the fixtures and remembering what was asked and when."""

    def __init__(self) -> None:
        self.urls: list[str] = []
        self.times: list[float] = []
        self.answers: dict[str, httpx.Response] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.urls.append(url)
        self.times.append(time.monotonic())
        if url in self.answers:
            return self.answers[url]
        path = FIXTURES / path_for(url)
        if path.is_file():
            return httpx.Response(200, content=path.read_bytes())
        return httpx.Response(404)


@pytest.fixture
def sec() -> FakeSec:
    return FakeSec()


@pytest.fixture
def live(tmp_path: Path, sec: FakeSec) -> Iterator[FilingStore]:
    store = FilingStore(
        tmp_path / "data",
        companies=[320193, 8670],
        user_agent=AGENT,
        transport=httpx.MockTransport(sec),
    )
    yield store
    store.close()


def files_under(folder: Path) -> list[str]:
    return sorted(str(path) for path in folder.rglob("*"))


@pytest.mark.parametrize("accession", [APPLE, BY_AGENT, IN_OLDER_LIST, AMENDMENT])
def test_saved_filings_are_found_without_a_network(accession: str) -> None:
    store = FilingStore(FIXTURES)

    assert store.documents([accession]) == [saved_document(accession)]


def test_documents_come_back_in_the_order_asked() -> None:
    store = FilingStore(FIXTURES)

    found = store.documents([BY_AGENT, APPLE, BY_AGENT])

    assert found == [saved_document(a) for a in (BY_AGENT, APPLE, BY_AGENT)]


def test_a_download_of_recent_years_is_enough_for_their_filings(tmp_path: Path) -> None:
    """A download that starts in 2019 skips the older lists that end before it."""
    accession = "0000000007-19-000001"
    recent = {
        "accessionNumber": [accession],
        "form": ["8-K"],
        "acceptanceDateTime": ["2019-03-01T12:00:00.000Z"],
        "items": ["8.01"],
        "primaryDocument": ["news.htm"],
    }
    skipped = {"name": "CIK0000000007-submissions-001.json", "filingTo": "2018-12-10"}
    main = {"name": "Example Co", "filings": {"recent": recent, "files": [skipped]}}
    with RawCache(tmp_path) as cache:
        cache.write(f"{SUBMISSIONS}CIK0000000007.json", json.dumps(main).encode())
        cache.write(document_url(7, accession, "news.htm"), b"<p>Sales rose.</p>")

    assert FilingStore(tmp_path).documents([accession]) == [b"<p>Sales rose.</p>"]


def test_offline_files_are_never_changed() -> None:
    before = files_under(FIXTURES)
    store = FilingStore(FIXTURES)
    store.documents([APPLE])
    with pytest.raises(Unavailable):
        store.documents(["0000320193-25-999999"])

    assert files_under(FIXTURES) == before


def test_a_filing_that_is_not_saved_needs_a_user_agent(tmp_path: Path) -> None:
    for data in (FIXTURES, tmp_path / "nothing-here"):
        with pytest.raises(Unavailable, match="SEC_USER_AGENT") as error:
            FilingStore(data).documents(["0000320193-25-999999"])
        assert str(data) not in str(error.value)
    assert not (tmp_path / "nothing-here").exists()


@pytest.mark.parametrize(
    "accession",
    [
        "",
        "../../etc/passwd",
        "0000320193-25-00000",
        "0000320193-25-0000070",
        "000032019325000007",
        "0000320193-25-000007\n",
        " 0000320193-25-000007",
        "0000320193/25/000007",
        "0000320193-25-000007/../..",
        "０００００３２０１９３-25-000007",
    ],
)
def test_a_bad_accession_number_is_refused_before_anything_is_read(
    accession: str, tmp_path: Path, live: FilingStore, sec: FakeSec
) -> None:
    with pytest.raises(BadInput, match="accession"):
        live.documents([APPLE, accession])

    assert sec.urls == []
    assert not (tmp_path / "data").exists()


def test_a_filing_is_fetched_once_and_then_read_from_disk(live: FilingStore, sec: FakeSec) -> None:
    assert live.documents([APPLE]) == [saved_document(APPLE)]
    assert sec.urls == [
        f"{SUBMISSIONS}CIK0000320193.json",
        document_url(320193, APPLE, "aapl-20250130.htm"),
    ]

    assert live.documents([APPLE]) == [saved_document(APPLE)]
    assert len(sec.urls) == 2


def test_companies_are_searched_for_a_filing_that_an_agent_filed(
    live: FilingStore, sec: FakeSec
) -> None:
    assert live.documents([BY_AGENT]) == [saved_document(BY_AGENT)]

    # The agent's own number first, then the companies in order.
    assert sec.urls[:3] == [
        f"{SUBMISSIONS}CIK0000950142.json",
        f"{SUBMISSIONS}CIK0000320193.json",
        f"{SUBMISSIONS}CIK0000008670.json",
    ]
    # One client for all of it, so the limit on requests holds from one request to the next.
    live.documents([APPLE])
    gaps = [later - earlier for earlier, later in zip(sec.times, sec.times[1:], strict=False)]
    assert len(gaps) == 4
    assert min(gaps) >= 0.2


def test_a_saved_folder_is_added_to_from_sec(tmp_path: Path, sec: FakeSec) -> None:
    data = tmp_path / "data"
    shutil.copytree(FIXTURES, data)
    missing = document_url(320193, APPLE, "aapl-20250130.htm")
    manifest = data / "manifest.jsonl"
    lines = manifest.read_text(encoding="utf-8").splitlines(keepends=True)
    manifest.write_text("".join(x for x in lines if json.loads(x)["url"] != missing), "utf-8")
    (data / path_for(missing)).unlink()
    store = FilingStore(data, user_agent=AGENT, transport=httpx.MockTransport(sec))

    assert store.documents([BY_AGENT, APPLE]) == [saved_document(BY_AGENT), saved_document(APPLE)]
    assert sec.urls == [missing]
    store.close()


def test_a_filing_nobody_lists_is_not_found(live: FilingStore, sec: FakeSec) -> None:
    with pytest.raises(NotFound, match="0000320193-25-999999"):
        live.documents(["0000320193-25-999999"])

    asked = len(sec.urls)
    with pytest.raises(NotFound):
        live.documents(["0000320193-25-999999"])
    assert len(sec.urls) == asked  # the lists are not asked for again


def test_a_document_sec_does_not_have_is_not_found(live: FilingStore, sec: FakeSec) -> None:
    sec.answers[document_url(320193, APPLE, "aapl-20250130.htm")] = httpx.Response(404)

    with pytest.raises(NotFound, match=APPLE):
        live.documents([APPLE])


def test_only_8k_filings_are_read(live: FilingStore, sec: FakeSec) -> None:
    url = f"{SUBMISSIONS}CIK0000320193.json"
    body = json.loads((FIXTURES / path_for(url)).read_bytes())
    body["filings"]["recent"]["form"][0] = "10-Q"
    sec.answers[url] = httpx.Response(200, json=body)

    with pytest.raises(BadInput, match="10-Q"):
        live.documents([APPLE])

    assert sec.urls == [url]


@pytest.mark.parametrize(
    "answer",
    [httpx.Response(429, headers={"retry-after": "600"}), httpx.Response(500)],
)
def test_a_busy_sec_is_not_waited_for_for_minutes(
    live: FilingStore, sec: FakeSec, answer: httpx.Response
) -> None:
    sec.answers[f"{SUBMISSIONS}CIK0000320193.json"] = answer
    started = time.monotonic()

    with pytest.raises(Unavailable, match="try again"):
        live.documents([APPLE])

    assert time.monotonic() - started < 20
    assert len(sec.urls) <= 3


def test_after_a_refusal_sec_is_not_asked_again(live: FilingStore, sec: FakeSec) -> None:
    sec.answers[f"{SUBMISSIONS}CIK0000320193.json"] = httpx.Response(403)

    for _ in range(2):
        with pytest.raises(Unavailable, match="403"):
            live.documents([APPLE])

    assert len(sec.urls) == 1


def test_a_folder_that_a_download_is_using_is_left_alone(tmp_path: Path, sec: FakeSec) -> None:
    data = tmp_path / "data"
    with RawCache(data):
        store = FilingStore(data, user_agent=AGENT, transport=httpx.MockTransport(sec))
        with pytest.raises(Unavailable) as error:
            store.documents([APPLE])

    assert str(data) not in str(error.value)
    assert sec.urls == []


def test_a_damaged_saved_file_is_reported_without_its_path(tmp_path: Path) -> None:
    data = tmp_path / "data"
    shutil.copytree(FIXTURES, data)
    (data / path_for(document_url(320193, APPLE, "aapl-20250130.htm"))).write_bytes(b"changed")

    with pytest.raises(Unavailable) as error:
        FilingStore(data).documents([APPLE])

    assert str(tmp_path) not in str(error.value)


def test_closing_frees_the_folder(live: FilingStore, tmp_path: Path, sec: FakeSec) -> None:
    live.documents([APPLE])
    live.close()

    with SecClient(tmp_path / "data", user_agent=AGENT, transport=httpx.MockTransport(sec)):
        pass


UNLISTED = "0000000999-25-000001"
NOBODY = list(range(1000, 1100))  # companies with no list at SEC


class SlowSec(FakeSec):
    """Each request takes a second of the store's time, and no real time."""

    def __init__(self) -> None:
        super().__init__()
        self.now = 0.0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.now += 1
        return super().__call__(request)


def slow_store(folder: Path, sec: SlowSec, companies: list[int]) -> FilingStore:
    return FilingStore(
        folder,
        companies=companies,
        user_agent=AGENT,
        transport=httpx.MockTransport(sec),
        clock=lambda: sec.now,
    )


def test_a_lookup_stops_after_a_stated_time(tmp_path: Path) -> None:
    sec = SlowSec()
    store = slow_store(tmp_path, sec, NOBODY)

    with pytest.raises(Unavailable, match="ask again"):
        store.documents([UNLISTED])

    assert len(sec.urls) <= SEARCH_SECONDS + 1
    store.close()


def test_asking_again_carries_on_until_the_answer_is_known(tmp_path: Path) -> None:
    sec = SlowSec()
    store = slow_store(tmp_path, sec, NOBODY)

    for _ in range(len(NOBODY)):
        try:
            store.documents([UNLISTED])
        except Unavailable:
            continue
        except NotFound:
            break

    assert len(sec.urls) == len(NOBODY) + 1  # the sender too, and none of them twice
    with pytest.raises(NotFound):
        store.documents([UNLISTED])
    store.close()


def test_a_filing_far_down_the_list_is_found_on_a_later_try(tmp_path: Path) -> None:
    sec = SlowSec()
    store = slow_store(tmp_path, sec, [*NOBODY[:30], 8670])

    with pytest.raises(Unavailable):
        store.documents([BY_AGENT])
    for _ in range(3):
        try:
            found = store.documents([BY_AGENT])
            break
        except Unavailable:
            continue

    assert found == [saved_document(BY_AGENT)]
    store.close()


def test_a_request_does_not_queue_behind_a_long_search_for_good(tmp_path: Path) -> None:
    store = FilingStore(tmp_path, companies=[], search_seconds=0.05)
    store._lock.acquire()  # someone else's search

    started = time.monotonic()
    with pytest.raises(Unavailable, match="busy"):
        store.documents([UNLISTED])

    assert time.monotonic() - started < 5
    store._lock.release()

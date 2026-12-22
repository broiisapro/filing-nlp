"""The SEC client against a fake server and a fake clock. Nothing here opens an outside connection."""

import hashlib
import json
import socket
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import httpx
import pytest

from filing_nlp.sec.cache import CacheError, NotInCache, RawCache
from filing_nlp.sec.client import SecClient, SecError, SecForbidden, SecNotFound
from filing_nlp.sec.limiter import RateLimiter

AGENT = "Test Person test@example.com"
DOC = "https://www.sec.gov/Archives/edgar/data/320193/000032019324000001/a8k.htm"


class FakeClock:
    """Time that only moves when someone sleeps or a request takes time."""

    def __init__(self) -> None:
        self.now = 1_000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class FakeServer:
    """Answers from a list of handlers per URL, then keeps repeating the last one."""

    def __init__(self, clock: FakeClock, seconds_per_request: float = 0.0) -> None:
        self.clock = clock
        self.seconds_per_request = seconds_per_request
        self.answers: dict[str, list[httpx.Response | Exception]] = {}
        self.calls: list[tuple[float, str]] = []
        self.agents: set[str] = set()

    def add(self, url: str, *answers: httpx.Response | Exception) -> None:
        self.answers[url] = list(answers)

    def add_json(self, url: str, body: object) -> None:
        self.add(url, httpx.Response(200, content=json.dumps(body).encode()))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.calls.append((self.clock.now, url))
        self.agents.add(request.headers["user-agent"])
        self.clock.now += self.seconds_per_request
        queue = self.answers.get(url)
        if queue is None:
            return httpx.Response(404)
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer.status_code, headers=answer.headers, content=answer.content)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def server(clock: FakeClock) -> FakeServer:
    return FakeServer(clock)


Connect = Callable[..., SecClient]


@pytest.fixture
def connect(tmp_path: Path, clock: FakeClock, server: FakeServer) -> Iterator[Connect]:
    opened: list[SecClient] = []

    def open_client(root: Path = tmp_path) -> SecClient:
        client = SecClient(
            root,
            user_agent=AGENT,
            transport=httpx.MockTransport(server),
            clock=clock,
            sleep=clock.sleep,
        )
        opened.append(client)
        return client

    yield open_client
    for client in opened:
        client.close()


def files_under(root: Path) -> list[str]:
    return sorted(p.name for p in root.rglob("*") if p.is_file() and p.name != ".lock")


# --- rate limit -----------------------------------------------------------------------------


@pytest.mark.parametrize("seconds_per_request", [0.0, 0.05, 0.19, 0.7])
def test_at_most_five_requests_in_any_second(
    connect: Connect, server: FakeServer, seconds_per_request: float
) -> None:
    server.seconds_per_request = seconds_per_request
    hosts = ["https://www.sec.gov/Archives", "https://data.sec.gov/submissions"]
    client = connect()
    for n in range(40):
        url = f"{hosts[n % 2]}/{n}.json"
        # Two need a second try, so retries are counted too. More would hide a burst behind waits.
        ok = httpx.Response(200, content=b"x")
        server.add(url, *([httpx.Response(500), ok] if n in {10, 25} else [ok]))
        client.get(url)

    times = [when for when, _ in server.calls]
    assert len(times) == 42
    for start in times:
        assert sum(start <= t <= start + 1.001 for t in times) <= 5


def test_limiter_does_not_wait_when_requests_are_already_slow(clock: FakeClock) -> None:
    limiter = RateLimiter(clock=clock, sleep=clock.sleep)
    for _ in range(10):
        limiter.wait()
        clock.now += 1.0
    assert clock.slept == []


# --- retries --------------------------------------------------------------------------------


def test_429_is_waited_out(connect: Connect, server: FakeServer, clock: FakeClock) -> None:
    busy = httpx.Response(429)
    server.add(DOC, busy, busy, busy, httpx.Response(200, content=b"filing"))
    assert connect().get(DOC) == b"filing"
    waits = [b - a for (a, _), (b, _) in zip(server.calls, server.calls[1:], strict=False)]
    assert len(waits) == 3
    assert waits[0] < waits[1] < waits[2]


@pytest.mark.parametrize("as_date", [False, True])
def test_retry_after_is_respected(connect: Connect, server: FakeServer, as_date: bool) -> None:
    value = "120"
    if as_date:
        value = format_datetime(datetime.now(UTC) + timedelta(seconds=125), usegmt=True)
    server.add(
        DOC,
        httpx.Response(429, headers={"retry-after": value}),
        httpx.Response(200, content=b"filing"),
    )
    assert connect().get(DOC) == b"filing"
    assert server.calls[1][0] - server.calls[0][0] >= 120


def test_waits_outlast_a_ten_minute_block(connect: Connect, server: FakeServer) -> None:
    server.add(DOC, httpx.Response(429))
    with pytest.raises(SecError, match="429"):
        connect().get(DOC)
    assert server.calls[-1][0] - server.calls[0][0] > 600


@pytest.mark.parametrize(
    "failure",
    [
        httpx.Response(500),
        httpx.Response(503),
        httpx.ReadTimeout("slow"),
        httpx.RemoteProtocolError("cut off"),
        httpx.Response(200, content=b""),
    ],
    ids=["500", "503", "timeout", "cut-off", "empty"],
)
def test_passing_failures_are_retried(
    connect: Connect, server: FakeServer, failure: httpx.Response | Exception
) -> None:
    server.add(DOC, failure, httpx.Response(200, content=b"filing"))
    assert connect().get(DOC) == b"filing"
    assert len(server.calls) == 2


def test_403_stops_and_says_what_to_check(
    connect: Connect, server: FakeServer, tmp_path: Path
) -> None:
    server.add(DOC, httpx.Response(403))
    client = connect()
    with pytest.raises(SecForbidden, match="SEC_USER_AGENT") as error:
        client.get(DOC)
    assert "test@example.com" not in str(error.value)
    # The next request doesn't reach SEC either.
    with pytest.raises(SecForbidden):
        client.get(DOC.replace("a8k", "other"))
    assert len(server.calls) == 1
    assert files_under(tmp_path) == []


def test_404_is_its_own_error_and_not_retried(connect: Connect, server: FakeServer) -> None:
    with pytest.raises(SecNotFound):
        connect().get(DOC)
    assert len(server.calls) == 1


def test_a_redirect_is_not_followed(connect: Connect, server: FakeServer) -> None:
    server.add(DOC, httpx.Response(302, headers={"location": "https://example.com/"}))
    with pytest.raises(SecError, match="302"):
        connect().get(DOC)
    assert len(server.calls) == 1


# --- who is asking, and whom ----------------------------------------------------------------


def test_user_agent_is_sent(connect: Connect, server: FakeServer) -> None:
    server.add(DOC, httpx.Response(200, content=b"filing"))
    connect().get(DOC)
    assert server.agents == {AGENT}


@pytest.mark.parametrize("value", [None, "", "   "])
def test_refuses_to_start_without_user_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    else:
        monkeypatch.setenv("SEC_USER_AGENT", value)
    with pytest.raises(SecError, match="SEC_USER_AGENT"):
        SecClient(tmp_path)


@pytest.mark.parametrize(
    "url",
    [
        "http://www.sec.gov/a.htm",
        "https://example.com/a.htm",
        "https://www.sec.gov.example.com/a.htm",
        "https://www.sec.gov/../../etc/passwd",
        "https://www.sec.gov/a/%2e%2e/%2e%2e/b.htm",
        "https://www.sec.gov/a.htm?x=1",
        "https://www.sec.gov/",
        "https://www.sec.gov/a//b",
        "https://user@www.sec.gov/a.htm",
    ],
)
def test_unexpected_urls_are_refused(connect: Connect, server: FakeServer, url: str) -> None:
    with pytest.raises(ValueError, match="URL"):
        connect().get(url)
    assert server.calls == []


# --- raw cache ------------------------------------------------------------------------------


def test_a_file_is_downloaded_once_and_listed(
    connect: Connect, server: FakeServer, tmp_path: Path
) -> None:
    server.add(DOC, httpx.Response(200, content=b"filing"))
    connect().get(DOC)
    (line,) = (tmp_path / "manifest.jsonl").read_text().splitlines()
    entry = json.loads(line)
    assert entry["url"] == DOC
    assert (tmp_path / entry["path"]).read_bytes() == b"filing"
    assert entry["sha256"] == hashlib.sha256(b"filing").hexdigest()
    assert entry["size"] == 6
    assert datetime.fromisoformat(entry["time"]).tzinfo is not None


def test_a_second_run_downloads_only_what_is_missing(
    connect: Connect, server: FakeServer, tmp_path: Path
) -> None:
    other = DOC.replace("a8k", "b8k")
    for url in (DOC, other):
        server.add(url, httpx.Response(200, content=url.encode()))
    first = connect()
    first.get(DOC)
    first.get(DOC)
    first.close()
    second = connect()
    assert second.get(DOC) == DOC.encode()
    assert second.get(other) == other.encode()
    assert [url for _, url in server.calls] == [DOC, other]
    assert len((tmp_path / "manifest.jsonl").read_text().splitlines()) == 2


def test_a_cut_off_download_leaves_no_file(
    connect: Connect, server: FakeServer, tmp_path: Path
) -> None:
    server.add(DOC, httpx.RemoteProtocolError("peer closed connection"))
    with pytest.raises(SecError):
        connect().get(DOC)
    assert files_under(tmp_path) == []


def test_a_real_connection_closed_early_is_an_error_not_a_short_file(tmp_path: Path) -> None:
    """A real local server promises 100 bytes, sends 10 and hangs up."""

    class HangsUp(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b"0123456789")

        def log_message(self, format: str, *args: object) -> None:
            pass

    local = HTTPServer(("127.0.0.1", 0), HangsUp)
    thread = Thread(target=local.serve_forever, daemon=True)
    thread.start()

    class ToLocal(httpx.HTTPTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            request.url = request.url.copy_with(
                scheme="http", host="127.0.0.1", port=local.server_port
            )
            return super().handle_request(request)

    clock = FakeClock()
    try:
        with (
            SecClient(
                tmp_path, user_agent=AGENT, transport=ToLocal(), clock=clock, sleep=clock.sleep
            ) as client,
            pytest.raises(SecError),
        ):
            client.get(DOC)
    finally:
        local.shutdown()
        local.server_close()
        thread.join()
    assert files_under(tmp_path) == []


def test_a_kill_while_writing_leaves_nothing_that_looks_finished(
    connect: Connect, server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.add(DOC, httpx.Response(200, content=b"filing"))

    def killed(*args: object) -> None:
        raise KeyboardInterrupt

    client = connect()
    with monkeypatch.context() as patch:
        patch.setattr("filing_nlp.sec.cache.os.replace", killed)
        with pytest.raises(KeyboardInterrupt):
            client.get(DOC)
    client.close()
    assert not (tmp_path / "raw").exists() or files_under(tmp_path / "raw") == []
    assert connect().get(DOC) == b"filing"
    assert files_under(tmp_path) == ["a8k.htm", "manifest.jsonl"]


def test_a_file_saved_just_before_a_kill_is_listed_not_downloaded_again(
    connect: Connect, server: FakeServer, tmp_path: Path
) -> None:
    server.add(DOC, httpx.Response(200, content=b"filing"))
    first = connect()
    first.get(DOC)
    first.close()
    (tmp_path / "manifest.jsonl").write_text("")
    assert connect().get(DOC) == b"filing"
    assert len(server.calls) == 1
    assert json.loads((tmp_path / "manifest.jsonl").read_text())["url"] == DOC


def test_a_manifest_line_cut_off_by_a_kill_is_repaired(
    connect: Connect, server: FakeServer, tmp_path: Path
) -> None:
    other = DOC.replace("a8k", "b8k")
    for url in (DOC, other):
        server.add(url, httpx.Response(200, content=url.encode()))
    first = connect()
    first.get(DOC)
    first.get(other)
    first.close()
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_bytes(manifest.read_bytes()[:-30])
    second = connect()
    second.get(DOC)
    second.get(other)
    assert len(server.calls) == 2
    assert [json.loads(x)["url"] for x in manifest.read_text().splitlines()] == [DOC, other]


def test_a_changed_raw_file_is_noticed(
    connect: Connect, server: FakeServer, tmp_path: Path
) -> None:
    server.add(DOC, httpx.Response(200, content=b"filing"))
    client = connect()
    client.get(DOC)
    next((tmp_path / "raw").rglob("a8k.htm")).write_bytes(b"edited")
    with pytest.raises(CacheError, match="changed"):
        client.get(DOC)


def test_two_downloads_into_one_folder_are_refused(connect: Connect) -> None:
    connect()
    with pytest.raises(CacheError, match="already"):
        connect()


# --- offline --------------------------------------------------------------------------------


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    tried: list[object] = []

    def refuse(self: socket.socket, address: object) -> None:
        tried.append(address)
        raise AssertionError(f"tried to connect to {address}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    return tried


def test_offline_never_opens_a_connection(
    connect: Connect,
    server: FakeServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_network: list[object],
) -> None:
    server.add(DOC, httpx.Response(200, content=b"filing"))
    live = connect()
    live.get(DOC)
    live.close()
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    client = SecClient(tmp_path, offline=True)
    assert client.get(DOC) == b"filing"
    with pytest.raises(NotInCache, match="b8k"):
        client.get(DOC.replace("a8k", "b8k"))
    with pytest.raises(NotInCache):
        client.filings(320193)
    assert no_network == []
    assert len(server.calls) == 1
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_offline_ignores_a_file_that_is_not_in_the_manifest(tmp_path: Path) -> None:
    path = tmp_path / "raw/www.sec.gov/a.htm"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x")
    (tmp_path / "manifest.jsonl").touch()
    with pytest.raises(NotInCache):
        SecClient(tmp_path, offline=True).get("https://www.sec.gov/a.htm")


def test_offline_needs_an_existing_folder(tmp_path: Path) -> None:
    with pytest.raises(CacheError, match="manifest"):
        RawCache(tmp_path / "missing", offline=True)


# --- lists of filings -----------------------------------------------------------------------

SUBMISSIONS = "https://data.sec.gov/submissions/"


def rows(*filings: tuple[str, str, str, str, str]) -> dict[str, list[str]]:
    names = ("accessionNumber", "form", "acceptanceDateTime", "items", "primaryDocument")
    return {name: [f[n] for f in filings] for n, name in enumerate(names)}


NEW = ("0000320193-24-000009", "8-K", "2024-02-01T21:30:32.000Z", "2.02,9.01", "new8k.htm")
QUARTERLY = ("0000320193-24-000008", "10-Q", "2024-02-02T11:00:00.000Z", "", "q.htm")
AMENDED = ("0000320193-24-000007", "8-K/A", "2024-01-05T11:00:00.000Z", "5.02", "amended.htm")
MIDDLE = ("0001193125-20-000005", "8-K", "2020-05-01T20:00:00.000Z", "5.07", "mid8k.htm")
OLD = ("0001193125-08-000001", "8-K", "2008-05-01T20:00:00.000Z", "8.01", "old8k.htm")


@pytest.fixture
def apple(server: FakeServer) -> FakeServer:
    def older(name: str, first: str, last: str) -> dict[str, object]:
        return {"name": name, "filingCount": 1, "filingFrom": first, "filingTo": last}

    server.add_json(
        SUBMISSIONS + "CIK0000320193.json",
        {
            "cik": "0000320193",
            "name": "Apple Inc.",
            "filings": {
                "recent": rows(NEW, QUARTERLY, AMENDED),
                "files": [
                    older("CIK0000320193-submissions-001.json", "2015-01-02", "2023-12-29"),
                    older("CIK0000320193-submissions-002.json", "1994-01-26", "2014-12-31"),
                ],
            },
        },
    )
    # The middle filing is also repeated here, as if the pages had moved between two requests.
    server.add_json(SUBMISSIONS + "CIK0000320193-submissions-001.json", rows(NEW, MIDDLE))
    server.add_json(SUBMISSIONS + "CIK0000320193-submissions-002.json", rows(OLD))
    return server


def test_filings_include_the_older_files(connect: Connect, apple: FakeServer) -> None:
    found = connect().filings(320193)
    assert [f.accession for f in found] == [NEW[0], QUARTERLY[0], AMENDED[0], MIDDLE[0], OLD[0]]


def test_filing_fields(connect: Connect, apple: FakeServer) -> None:
    filing = connect().filings(320193)[0]
    assert filing.cik == 320193
    assert filing.company == "Apple Inc."
    assert filing.form == "8-K"
    assert filing.accepted == datetime(2024, 2, 1, 21, 30, 32, tzinfo=UTC)
    assert filing.items == ("2.02", "9.01")
    assert filing.url == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019324000009/new8k.htm"
    )


def test_older_files_before_the_wanted_dates_are_not_downloaded(
    connect: Connect, apple: FakeServer
) -> None:
    found = connect().filings(320193, since=datetime(2019, 1, 1, tzinfo=UTC))
    assert MIDDLE[0] in [f.accession for f in found]
    assert OLD[0] not in [f.accession for f in found]
    assert not any(url.endswith("002.json") for _, url in apple.calls)


def test_since_also_drops_single_filings(connect: Connect, apple: FakeServer) -> None:
    found = connect().filings(320193, since=datetime(2024, 2, 1, tzinfo=UTC))
    assert [f.accession for f in found] == [NEW[0], QUARTERLY[0]]


def test_columns_of_different_length_are_refused(connect: Connect, server: FakeServer) -> None:
    broken = rows(NEW, MIDDLE)
    broken["items"].pop()
    server.add_json(
        SUBMISSIONS + "CIK0000000007.json",
        {"cik": "7", "name": "Seven", "filings": {"recent": broken, "files": []}},
    )
    with pytest.raises(SecError, match="CIK0000000007"):
        connect().filings(7)


def test_a_time_without_a_zone_is_refused(connect: Connect, server: FakeServer) -> None:
    local = rows((*NEW[:2], "2024-02-01T21:30:32", *NEW[3:]))
    server.add_json(
        SUBMISSIONS + "CIK0000000007.json",
        {"cik": "7", "name": "Seven", "filings": {"recent": local, "files": []}},
    )
    with pytest.raises(SecError, match="time zone"):
        connect().filings(7)


def test_document_of_a_filing_without_one(connect: Connect, server: FakeServer) -> None:
    server.add_json(
        SUBMISSIONS + "CIK0000000007.json",
        {
            "cik": "7",
            "name": "Seven",
            "filings": {"recent": rows((*NEW[:4], "")), "files": []},
        },
    )
    client = connect()
    (filing,) = client.filings(7)
    with pytest.raises(SecNotFound, match="no primary document"):
        client.document(filing)

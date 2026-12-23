"""The mock and live providers. The live one is only ever pointed at a fake server on this machine."""

import json
import logging
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from filing_nlp.interfaces import Completion, LLMProvider, Message
from filing_nlp.llm.provider import (
    LIMIT_REACHED,
    CallLimitReached,
    CommandProvider,
    CommandSettings,
    LiveProvider,
    LiveSettings,
    MockProvider,
    ProviderError,
    RunOver,
)

# Not a real key: a marker to look for in logs, errors and answers.
PLACEHOLDER = "placeholder-for-the-key"
MESSAGES: list[Message] = [{"role": "user", "content": "Which items does this filing report?"}]


@dataclass
class Reply:
    status: int = 200
    body: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    delay: float = 0.0


@dataclass
class Seen:
    path: str
    headers: dict[str, str]
    body: dict[str, Any]


def answer(content: str | None = '{"labels": []}', usage: bool = True) -> str:
    payload: dict[str, Any] = {
        "model": "fake-model-001",
        "choices": [{"message": {"role": "assistant", "content": content}}],
    }
    if usage:
        payload["usage"] = {"prompt_tokens": 120, "completion_tokens": 7}
    return json.dumps(payload)


class FakeServer:
    def __init__(self) -> None:
        self.replies: list[Reply] = []
        self.seen: list[Seen] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers["content-length"])
                body = json.loads(self.rfile.read(length))
                headers = {name.lower(): value for name, value in self.headers.items()}
                fake.seen.append(Seen(self.path, headers, body))
                reply = fake.replies.pop(0) if fake.replies else Reply()
                time.sleep(reply.delay)
                payload = (answer() if reply.body is None else reply.body).encode()
                try:
                    self.send_response(reply.status)
                    for name, value in reply.headers.items():
                        self.send_header(name, value)
                    self.send_header("content-length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except OSError:
                    pass  # the client gave up waiting

            def log_message(self, format: str, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"


@pytest.fixture
def server() -> Iterator[FakeServer]:
    fake = FakeServer()
    thread = threading.Thread(target=fake.server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def settings_for(server: FakeServer, extra: dict[str, str] | None = None) -> LiveSettings:
    return LiveSettings(server.url, "fake-model", PLACEHOLDER, extra or {})


def live(server: FakeServer, waits: list[float] | None = None, **options: Any) -> LiveProvider:
    settings = options.pop("settings", None) or settings_for(server)
    options.setdefault("max_calls", 10)
    recorded = waits if waits is not None else []
    return LiveProvider(settings, sleep=recorded.append, **options)


def test_mock_returns_its_reply_and_keeps_what_it_was_asked() -> None:
    mock = MockProvider('{"labels": ["item_2_02"]}')

    completion = mock.complete(MESSAGES)

    assert isinstance(mock, LLMProvider)
    assert completion == Completion.of_text('{"labels": ["item_2_02"]}')
    assert mock.calls == [MESSAGES]


def test_mock_can_work_out_its_reply_from_the_messages() -> None:
    mock = MockProvider(lambda messages: messages[-1]["content"].upper())

    assert mock.complete(MESSAGES).text == MESSAGES[0]["content"].upper()


def test_live_sends_the_request_and_reads_the_answer_and_usage(server: FakeServer) -> None:
    provider = live(server)

    completion = provider.complete(MESSAGES, {"type": "json_object"})

    assert isinstance(provider, LLMProvider)
    assert completion == Completion('{"labels": []}', 120, 7, "fake-model-001")
    [request] = server.seen
    assert request.path == "/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {PLACEHOLDER}"
    assert request.headers["user-agent"].startswith("filing-nlp/")
    assert request.body["model"] == "fake-model"
    assert request.body["messages"] == MESSAGES
    assert request.body["response_format"] == {"type": "json_object"}
    assert request.body["temperature"] == 0
    assert request.body["max_tokens"] == 1024


def test_live_reads_an_empty_answer_as_empty_text(server: FakeServer) -> None:
    server.replies = [Reply(body=answer(content=None, usage=False))]

    completion = live(server).complete(MESSAGES)

    assert completion == Completion("", 0, 0, "fake-model-001")


def test_live_retries_429_and_waits_as_long_as_the_server_asks(server: FakeServer) -> None:
    server.replies = [Reply(429, "slow down", {"retry-after": "7"}), Reply()]
    waits: list[float] = []
    provider = live(server, waits)

    assert provider.complete(MESSAGES).text == '{"labels": []}'
    assert provider.calls == 2
    assert waits == [7.0]


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_live_retries_server_errors_with_growing_waits(server: FakeServer, status: int) -> None:
    server.replies = [Reply(status, "broken"), Reply(status, "broken"), Reply()]
    waits: list[float] = []

    live(server, waits).complete(MESSAGES)

    assert len(server.seen) == 3
    assert waits == [1.0, 2.0]


def test_live_gives_up_after_the_last_attempt(server: FakeServer) -> None:
    server.replies = [Reply(500, "broken")] * 4

    with pytest.raises(ProviderError, match="500"):
        live(server).complete(MESSAGES)

    assert len(server.seen) == 4


def test_live_retries_a_timeout(server: FakeServer) -> None:
    server.replies = [Reply(delay=1.0), Reply()]
    provider = live(server, timeout=0.3)

    assert provider.complete(MESSAGES).text == '{"labels": []}'
    assert provider.calls == 2


def test_live_reports_a_server_that_never_answers_in_time(server: FakeServer) -> None:
    server.replies = [Reply(delay=0.3)] * 2

    with pytest.raises(ProviderError, match="Timeout"):
        live(server, timeout=0.05, attempts=2).complete(MESSAGES)


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_live_does_not_retry_a_refused_request(server: FakeServer, status: int) -> None:
    server.replies = [Reply(status, "no")]

    with pytest.raises(ProviderError, match=str(status)):
        live(server).complete(MESSAGES)

    assert len(server.seen) == 1


def test_live_does_not_follow_a_redirect(server: FakeServer) -> None:
    server.replies = [Reply(307, "", {"location": f"{server.url}/elsewhere"})]

    with pytest.raises(ProviderError, match="307"):
        live(server).complete(MESSAGES)

    assert len(server.seen) == 1


@pytest.mark.parametrize("body", ["not json", "{}", '{"choices": []}', '{"choices": [{}]}', "[]"])
def test_live_refuses_a_reply_it_cannot_read_without_paying_twice(
    server: FakeServer, body: str
) -> None:
    server.replies = [Reply(body=body)]

    with pytest.raises(ProviderError, match="unreadable"):
        live(server).complete(MESSAGES)

    assert len(server.seen) == 1


def test_live_never_sends_more_than_the_limit(server: FakeServer) -> None:
    provider = live(server, max_calls=2)
    provider.complete(MESSAGES)
    provider.complete(MESSAGES)

    with pytest.raises(CallLimitReached):
        provider.complete(MESSAGES)

    assert len(server.seen) == 2
    assert provider.calls == 2


def test_live_counts_retries_against_the_limit(server: FakeServer) -> None:
    server.replies = [Reply(500, "broken")] * 4

    with pytest.raises(CallLimitReached):
        live(server, max_calls=2).complete(MESSAGES)

    assert len(server.seen) == 2


@pytest.mark.parametrize("limit", [None, 0, -1, True, 2.5])
def test_live_refuses_to_start_without_a_real_limit(server: FakeServer, limit: Any) -> None:
    with pytest.raises(ValueError, match="max_calls"):
        LiveProvider(settings_for(server), max_calls=limit)


def environment(**changes: str) -> dict[str, str]:
    return {
        "LLM_BASE_URL": "https://models.example.com/v1",
        "LLM_MODEL": "fake-model",
        "LLM_API_KEY": PLACEHOLDER,
        **changes,
    }


def test_settings_come_from_the_environment() -> None:
    settings = LiveSettings.from_env(
        environment(
            LLM_BASE_URL="https://models.example.com/v1/",
            LLM_API_KEY=f" {PLACEHOLDER}\n",
            LLM_EXTRA_HEADERS='{"x-session": "run-1"}',
        )
    )

    assert settings.base_url == "https://models.example.com/v1"
    assert settings.api_key == PLACEHOLDER
    assert settings.extra_headers == {"x-session": "run-1"}


def test_extra_headers_are_sent(server: FakeServer) -> None:
    settings = settings_for(server, {"x-session": "run-1"})

    live(server, settings=settings).complete(MESSAGES)

    assert server.seen[0].headers["x-session"] == "run-1"


def test_missing_settings_are_all_named() -> None:
    with pytest.raises(ProviderError, match="LLM_BASE_URL, LLM_MODEL, LLM_API_KEY"):
        LiveSettings.from_env({})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LLM_BASE_URL", "http://models.example.com/v1"),
        ("LLM_BASE_URL", "models.example.com/v1"),
        ("LLM_BASE_URL", "https://someone:word@models.example.com/v1"),
        ("LLM_BASE_URL", "https://models.example.com/v1?key=1"),
        ("LLM_API_KEY", f"{PLACEHOLDER}\nx-injected: 1"),
        ("LLM_EXTRA_HEADERS", "not json"),
        ("LLM_EXTRA_HEADERS", '["x"]'),
        ("LLM_EXTRA_HEADERS", '{"x-session": 1}'),
        ("LLM_EXTRA_HEADERS", '{"Authorization": "other"}'),
        ("LLM_EXTRA_HEADERS", '{"x-bad name": "1"}'),
    ],
)
def test_bad_settings_are_refused_without_showing_the_key(name: str, value: str) -> None:
    with pytest.raises(ProviderError) as caught:
        LiveSettings.from_env(environment(**{name: value}))

    assert name in str(caught.value)
    assert PLACEHOLDER not in str(caught.value)


def test_the_key_stays_out_of_logs_errors_and_answers(
    server: FakeServer, caplog: pytest.LogCaptureFixture
) -> None:
    """A server that echoes the key back must not get it printed or saved."""
    caplog.set_level(logging.DEBUG)
    session = "run-identifier-99"
    settings = settings_for(server, {"x-session": session})
    echo = f"bad key {PLACEHOLDER} for session {session}"
    server.replies = [Reply(500, echo), Reply(body=answer(content=echo)), Reply(401, echo)]
    provider = live(server, settings=settings)

    completion = provider.complete(MESSAGES)
    with pytest.raises(ProviderError) as caught:
        provider.complete(MESSAGES)

    for hidden in (PLACEHOLDER, session):
        assert hidden not in completion.text
        assert hidden not in str(caught.value)
        assert hidden not in repr(caught.value)
        assert hidden not in caplog.text
        assert hidden not in repr(settings)
        assert hidden not in repr(provider)


def test_extra_request_fields_are_sent(server: FakeServer) -> None:
    provider = live(server, extra_body={"thinking": {"type": "disabled"}})

    provider.complete(MESSAGES)

    assert server.seen[0].body["thinking"] == {"type": "disabled"}


@pytest.mark.parametrize(
    "name", ["model", "messages", "temperature", "max_tokens", "response_format"]
)
def test_extra_request_fields_cannot_replace_the_providers_own(
    server: FakeServer, name: str
) -> None:
    with pytest.raises(ValueError, match=name):
        live(server, extra_body={name: 1})


CLIENT = Path(__file__).parent / "fixtures" / "llm" / "client.py"


def command(tmp_path: Path, **plan: object) -> CommandSettings:
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    parts = (sys.executable, str(CLIENT), str(tmp_path / "plan.json"), "{system}")
    return CommandSettings(parts, "fake-model")


def logged(tmp_path: Path) -> list[dict[str, Any]]:
    lines = (tmp_path / "plan.log").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


BOTH: list[Message] = [
    {"role": "system", "content": "Sort the filing."},
    {"role": "user", "content": "Filing: text"},
]


def test_a_command_gets_the_system_prompt_as_an_argument_and_the_rest_on_stdin(
    tmp_path: Path,
) -> None:
    reply = CommandProvider(command(tmp_path), max_calls=1).complete(BOTH)

    (call,) = logged(tmp_path)
    assert (call["system"], call["said"]) == ("Sort the filing.", "Filing: text")
    assert reply == Completion('{"labels": ["other"]}', 642, 9, "fake-model")


def test_a_command_runs_in_an_empty_folder_without_our_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOME_API_KEY", "placeholder-for-the-key")
    monkeypatch.setenv("SOME_AUTH_TOKEN", "placeholder-for-the-token")

    provider = CommandProvider(command(tmp_path), max_calls=1)
    provider.complete(BOTH)
    provider.close()

    (call,) = logged(tmp_path)
    assert not {"SOME_API_KEY", "SOME_AUTH_TOKEN"} & set(call["env"])
    assert call["files"] == []
    assert Path(call["cwd"]).resolve() != Path.cwd().resolve()
    assert not Path(call["cwd"]).exists()


@pytest.mark.parametrize(
    "plan",
    [
        {"problem": "Claude usage limit reached|1766440000"},
        {"problem": "You've hit your session limit, resets 5pm"},
        {"problem": "API Error: rate limited", "status": 429},
    ],
)
def test_a_command_that_reports_a_limit_ends_the_run(tmp_path: Path, plan: dict[str, Any]) -> None:
    provider = CommandProvider(command(tmp_path, fail_on="Filing", **plan), max_calls=1)

    with pytest.raises(RunOver, match="limit"):
        provider.complete(BOTH)


def test_a_command_error_about_one_request_does_not_end_the_run(tmp_path: Path) -> None:
    plan = {"fail_on": "Filing", "problem": "the request was refused", "status": 400}
    provider = CommandProvider(command(tmp_path, **plan), max_calls=1)

    with pytest.raises(ProviderError, match="refused") as caught:
        provider.complete(BOTH)

    assert not isinstance(caught.value, RunOver)
    assert caught.value.status == 400


@pytest.mark.parametrize("models", [["other-model"], ["fake-model", "other-model"]])
def test_a_command_answer_from_another_model_ends_the_run(
    tmp_path: Path, models: list[str]
) -> None:
    provider = CommandProvider(command(tmp_path, models=models), max_calls=1)

    with pytest.raises(RunOver, match="other-model"):
        provider.complete(BOTH)


@pytest.mark.parametrize("raw", ["not json", "[]", '{"result": "x"}', '{"is_error": false}'])
def test_an_unreadable_command_reply_is_an_error(tmp_path: Path, raw: str) -> None:
    provider = CommandProvider(command(tmp_path, raw=raw), max_calls=1)

    with pytest.raises(ProviderError):
        provider.complete(BOTH)


def test_a_command_that_takes_too_long_is_stopped(tmp_path: Path) -> None:
    provider = CommandProvider(command(tmp_path, delay=30), max_calls=1, timeout=0.5)

    with pytest.raises(ProviderError, match="no reply"):
        provider.complete(BOTH)


def test_a_command_is_never_run_more_often_than_the_limit(tmp_path: Path) -> None:
    provider = CommandProvider(command(tmp_path), max_calls=2)
    provider.complete(BOTH)
    provider.complete(BOTH)

    with pytest.raises(CallLimitReached):
        provider.complete(BOTH)

    assert len(logged(tmp_path)) == 2
    with pytest.raises(ValueError, match="max_calls"):
        CommandProvider(command(tmp_path), max_calls=0)


def test_command_settings_come_from_the_environment() -> None:
    line = f'{sys.executable} -c pass --tools "" "{{system}}"'

    settings = CommandSettings.from_env({"LLM_COMMAND": line, "LLM_MODEL": "fake-model"})

    assert settings.command == (sys.executable, "-c", "pass", "--tools", "", "{system}")
    assert settings.model == "fake-model"


@pytest.mark.parametrize(
    ("line", "model", "problem"),
    [
        ("", "fake-model", "LLM_COMMAND"),
        (f"{sys.executable} {{system}}", "", "LLM_MODEL"),
        (f"{sys.executable} -c pass", "fake-model", "system"),
        ("no-such-program {system}", "fake-model", "no-such-program"),
        (f'{sys.executable} "{{system}}', "fake-model", "LLM_COMMAND"),
    ],
)
def test_bad_command_settings_are_refused(line: str, model: str, problem: str) -> None:
    with pytest.raises(ProviderError, match=problem):
        CommandSettings.from_env({"LLM_COMMAND": line, "LLM_MODEL": model})


@pytest.mark.parametrize(
    "plan",
    [
        {"problem": "Invalid API key · Please run /login"},
        {"problem": "Not logged in · Please run /login"},
        {"problem": "OAuth token has expired"},
        {"problem": "API Error: 401 authentication_error", "status": 401},
    ],
)
def test_a_command_that_is_not_signed_in_ends_the_run(tmp_path: Path, plan: dict[str, Any]) -> None:
    provider = CommandProvider(command(tmp_path, fail_on="Filing", **plan), max_calls=1)

    with pytest.raises(RunOver, match="signed in") as caught:
        provider.complete(BOTH)

    assert LIMIT_REACHED not in str(caught.value), "waiting would not sign it in"


def test_a_limit_notice_given_as_an_answer_is_not_taken_for_one(tmp_path: Path) -> None:
    provider = CommandProvider(
        command(tmp_path, answer="You've hit your session limit · resets 5pm"), max_calls=1
    )

    with pytest.raises(RunOver, match=LIMIT_REACHED):
        provider.complete(BOTH)

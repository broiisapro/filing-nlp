"""Every call to a language model goes through here.

`MockProvider` is for tests, `LiveProvider` calls a chat-completions server and costs
money, `CommandProvider` runs a command-line client, and `recordings.RecordedProvider`
replays what a live run saved.

The key and the extra header values never appear in a log, an error or an answer.
"""

import ipaddress
import json
import logging
import math
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import version
from typing import Any, NoReturn
from urllib.parse import urlsplit

import httpx

from filing_nlp.interfaces import Completion, Message

BASE_URL_VAR = "LLM_BASE_URL"
MODEL_VAR = "LLM_MODEL"
KEY_VAR = "LLM_API_KEY"
HEADERS_VAR = "LLM_EXTRA_HEADERS"  # optional: a JSON object of further request headers
COMMAND_VAR = "LLM_COMMAND"  # a command-line client to run in place of calling a server

SYSTEM_SLOT = "{system}"  # where the command takes the system prompt
AT_ONCE = 4  # the most commands running at the same moment
# The command gets these variables and no others, so that no key or token set in this
# shell can reach it, and it signs in the way it was set up to.
_COMMAND_ENV = ("HOME", "PATH", "USER", "LOGNAME", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE")
LIMIT_REACHED = "a limit was reached"  # in the message of a run that a later one can finish
_SIGN_IN_REPORT = re.compile(
    r"/login|not logged in|log ?in again|sign ?in again|invalid api key|authentication[_ ]error"
    r"|oauth|credentials",
    re.IGNORECASE,
)
_LIMIT_REPORT = re.compile(
    r"(usage|session|weekly|daily|monthly|rate|spend)[ _-]?limit|limit (reached|will reset)"
    r"|hit your [^.]{0,30}limit|quota|too many requests",
    re.IGNORECASE,
)

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
LONGEST_WAIT = 60.0
_HIDE_FROM = 8  # shorter header values are not secrets, and hiding them would garble text
_HEADER_NAME = re.compile(r"[A-Za-z0-9!#$%&'*+.^_`|~-]+")
_OWN_HEADERS = frozenset({"authorization", "user-agent", "content-type", "content-length", "host"})
_OWN_FIELDS = frozenset({"model", "messages", "temperature", "max_tokens", "response_format"})

logger = logging.getLogger(__name__)


class ProviderError(RuntimeError):
    """The provider could not be set up, or gave no usable reply."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status  # the HTTP status, when the server's answer was the problem


class RunOver(ProviderError):
    """No further request should be made in this run."""


class CallLimitReached(RunOver):
    """Sending another request would go past the limit the run was given."""


class MockProvider:
    """A fixed reply, or one worked out from the messages. No usage counts, no network."""

    def __init__(self, reply: str | Callable[[list[Message]], str]) -> None:
        self._reply = reply
        self.calls: list[list[Message]] = []

    def complete(
        self, messages: list[Message], response_format: dict[str, Any] | None = None
    ) -> Completion:
        self.calls.append(messages)
        text = self._reply if isinstance(self._reply, str) else self._reply(messages)
        return Completion.of_text(text)


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_header_value(value: str) -> bool:
    return value.isascii() and value.isprintable()


@dataclass(frozen=True)
class LiveSettings:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    extra_headers: Mapping[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        parts = urlsplit(self.base_url)
        host = parts.hostname or ""
        safe = parts.scheme == "https" or (parts.scheme == "http" and _is_loopback(host))
        if not host or not safe:
            raise ProviderError(f"{BASE_URL_VAR} must be an https:// address")
        if parts.username or parts.password or parts.query or parts.fragment:
            # The address is logged with every request, so nothing private belongs in it.
            raise ProviderError(f"{BASE_URL_VAR} must be a plain address with no login or query")
        if not self.api_key or not _is_header_value(self.api_key):
            raise ProviderError(f"{KEY_VAR} must be one line of plain characters")
        for name, value in self.extra_headers.items():
            if not _HEADER_NAME.fullmatch(name) or not _is_header_value(value):
                raise ProviderError(f"{HEADERS_VAR} holds a name or value that is not a header")
            if name.lower() in _OWN_HEADERS:
                raise ProviderError(f"{HEADERS_VAR} may not set {name}")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "LiveSettings":
        env = os.environ if env is None else env
        values = {name: env.get(name, "").strip() for name in (BASE_URL_VAR, MODEL_VAR, KEY_VAR)}
        missing = [name for name, value in values.items() if not value]
        if missing:
            raise ProviderError(f"live mode needs these settings: {', '.join(missing)}")
        return cls(
            values[BASE_URL_VAR].rstrip("/"),
            values[MODEL_VAR],
            values[KEY_VAR],
            _parse_headers(env.get(HEADERS_VAR, "").strip()),
        )

    def redact(self, text: str) -> str:
        hidden = [self.api_key]
        hidden += [value for value in self.extra_headers.values() if len(value) >= _HIDE_FROM]
        for value in hidden:
            text = text.replace(value, "[hidden]")
        return text


def _parse_headers(text: str) -> dict[str, str]:
    if not text:
        return {}
    problem = f"{HEADERS_VAR} must be a JSON object of text values"
    try:
        headers = json.loads(text)
    except ValueError:
        raise ProviderError(problem) from None
    if not isinstance(headers, dict) or not all(isinstance(v, str) for v in headers.values()):
        raise ProviderError(problem)
    return headers


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _wait_before_retry(attempt: int, response: httpx.Response | None) -> float:
    """As long as the server asked, if it did; otherwise 1, 2, 4... seconds."""
    if response is not None:
        try:
            asked = float(response.headers.get("retry-after", ""))
        except ValueError:
            asked = math.nan
        if asked >= 0:
            return min(asked, LONGEST_WAIT)
    return min(2.0 ** (attempt - 1), LONGEST_WAIT)


class LiveProvider:
    """Calls `<base url>/chat/completions`, sending at most `max_calls` requests.

    Retries count towards the limit too: a request that timed out may still be billed.
    """

    def __init__(
        self,
        settings: LiveSettings,
        *,
        max_calls: int,
        timeout: float = 60.0,
        attempts: int = 4,
        reply_cap: int = 1024,  # the most the model may write back, so a call has a top price
        extra_body: Mapping[str, Any] | None = None,  # further fields of the request
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("max_calls must be a whole number of at least 1")
        if taken := sorted(_OWN_FIELDS & set(extra_body or {})):
            raise ValueError(f"extra_body may not set {', '.join(taken)}")
        self._extra_body = dict(extra_body or {})
        self.settings = settings
        self.max_calls = max_calls
        self.calls = 0
        self._attempts = attempts
        self._reply_cap = reply_cap
        self._sleep = sleep
        self._lock = threading.Lock()
        host = urlsplit(settings.base_url).hostname or ""
        self._client = httpx.Client(
            timeout=timeout,
            headers={
                **settings.extra_headers,
                "authorization": f"Bearer {settings.api_key}",
                "user-agent": f"filing-nlp/{version('filing-nlp')}",
            },
            # A proxy from the environment has no business between us and this machine.
            trust_env=not _is_loopback(host),
        )

    def close(self) -> None:
        self._client.close()

    def _count_call(self) -> None:
        with self._lock:
            if self.calls >= self.max_calls:
                raise CallLimitReached(f"the limit of {self.max_calls} calls is used up")
            self.calls += 1

    def complete(
        self, messages: list[Message], response_format: dict[str, Any] | None = None
    ) -> Completion:
        body: dict[str, Any] = {
            **self._extra_body,
            "model": self.settings.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self._reply_cap,
        }
        if response_format is not None:
            body["response_format"] = response_format

        problem = "no attempt was made"
        for attempt in range(1, self._attempts + 1):
            self._count_call()
            response = None
            try:
                response = self._client.post(
                    f"{self.settings.base_url}/chat/completions", json=body
                )
            except httpx.TransportError as error:
                # Only the kind of error: its message can quote what was sent.
                problem = type(error).__name__
            except httpx.RequestError as error:
                raise ProviderError(f"the request failed: {type(error).__name__}") from None
            else:
                if response.status_code == 200:
                    return self._read(response)
                said = self.settings.redact(response.text)[:300]
                problem = f"HTTP {response.status_code}: {said}"
                if response.status_code not in RETRY_STATUSES:
                    raise ProviderError(problem, response.status_code)
            if attempt < self._attempts:
                wait = _wait_before_retry(attempt, response)
                logger.warning("attempt %d failed, trying again in %.0f s", attempt, wait)
                self._sleep(wait)
        raise ProviderError(f"gave up after {self._attempts} attempts: {problem}")

    def _read(self, response: httpx.Response) -> Completion:
        try:
            data = response.json()
            content = data["choices"][0]["message"].get("content")
            usage = data.get("usage") or {}
            read = _count(usage.get("prompt_tokens"))
            written = _count(usage.get("completion_tokens"))
            if content is not None and not isinstance(content, str):
                raise TypeError("content is not text")
        except (ValueError, LookupError, TypeError, AttributeError):
            # Not retried: the server answered, so the call was probably billed.
            raise ProviderError("unreadable reply from the server") from None
        if not read:
            logger.warning("the server reported no usage counts for this call")
        model = data.get("model")
        if not isinstance(model, str) or not model:
            model = self.settings.model
        return Completion(
            self.settings.redact(content or ""), read, written, self.settings.redact(model)
        )


@dataclass(frozen=True)
class CommandSettings:
    command: tuple[str, ...]  # the program and its arguments, one of them holding {system}
    model: str  # the only model whose answers are taken

    def __post_init__(self) -> None:
        if not self.command:
            raise ProviderError(f"{COMMAND_VAR} is empty")
        if not any(SYSTEM_SLOT in part for part in self.command[1:]):
            raise ProviderError(f"{COMMAND_VAR} needs {SYSTEM_SLOT} where the system prompt goes")
        if shutil.which(self.command[0]) is None:
            raise ProviderError(f"{COMMAND_VAR}: there is no program {self.command[0]!r}")
        if not self.model:
            raise ProviderError(f"{MODEL_VAR} must name the model the command calls")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "CommandSettings":
        env = os.environ if env is None else env
        try:
            command = shlex.split(env.get(COMMAND_VAR, ""))
        except ValueError as error:
            raise ProviderError(f"{COMMAND_VAR} cannot be split into words: {error}") from None
        return cls(tuple(command), env.get(MODEL_VAR, "").strip())


class CommandProvider:
    """Runs a command-line client, at most `max_calls` times and `AT_ONCE` at a time.

    The system prompt is put into the command, the rest of the messages go in on stdin,
    and one JSON object is read from stdout: the answer under `result`, token counts under
    `usage` and the models that replied as the keys of `modelUsage`. The command runs in an
    empty folder of its own. It cannot be told how to sample or what form to reply in.
    """

    def __init__(self, settings: CommandSettings, *, max_calls: int, timeout: float = 300.0):
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("max_calls must be a whole number of at least 1")
        self.settings = settings
        self.max_calls = max_calls
        self.calls = 0
        self.seconds = 0.0  # spent waiting for the command, over all calls
        self._timeout = timeout
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(AT_ONCE)
        self._folder = tempfile.TemporaryDirectory(prefix="filing-nlp-")

    def close(self) -> None:
        self._folder.cleanup()

    def _count_call(self) -> None:
        with self._lock:
            if self.calls >= self.max_calls:
                raise CallLimitReached(f"the limit of {self.max_calls} calls is used up")
            self.calls += 1

    def complete(
        self, messages: list[Message], response_format: dict[str, Any] | None = None
    ) -> Completion:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        said = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
        program, *arguments = self.settings.command
        words = [program, *(word.replace(SYSTEM_SLOT, system) for word in arguments)]
        env = {name: os.environ[name] for name in _COMMAND_ENV if name in os.environ}
        with self._slots:
            self._count_call()
            started = time.monotonic()
            try:
                done = subprocess.run(
                    words,
                    input=said,
                    capture_output=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=self._folder.name,
                    env=env,
                    timeout=self._timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                raise ProviderError(f"the command gave no reply in {self._timeout:g} s") from None
            except OSError as error:
                raise RunOver(f"the command cannot be run: {type(error).__name__}") from None
            finally:
                with self._lock:
                    self.seconds += time.monotonic() - started
        return self._read(done)

    def _read(self, done: "subprocess.CompletedProcess[str]") -> Completion:
        try:
            data = json.loads(done.stdout)
            failed = data["is_error"] or done.returncode != 0
        except (ValueError, LookupError, TypeError):
            said = (done.stderr.strip() or done.stdout.strip())[:300]
            self._failure(f"unreadable reply from the command: {said}", None)
        if failed:
            status = data.get("api_error_status")
            said = str(data.get("result") or data.get("subtype"))[:300]
            self._failure(f"the command failed: {said}", status)
        try:
            text = data["result"]
            usage = data["usage"]
            read = sum(
                _count(usage.get(name))
                for name in (
                    "input_tokens",
                    "cache_creation_input_tokens",
                    "cache_read_input_tokens",
                )
            )
            written = _count(usage.get("output_tokens"))
            models = sorted(data["modelUsage"])
            if not isinstance(text, str) or not models:
                raise TypeError("no answer or no model")
        except (LookupError, TypeError, AttributeError):
            raise ProviderError("unreadable reply from the command") from None
        if models != [self.settings.model]:
            raise RunOver(
                f"the reply came from {', '.join(models)}, not only {self.settings.model}, "
                f"the model in {MODEL_VAR}"
            )
        bare = not text.lstrip().startswith(("{", "`"))
        if bare and len(text) < 200 and _LIMIT_REPORT.search(text):
            self._failure(text, 429)  # a notice in place of an answer is not one
        return Completion(text, read, written, self.settings.model)

    def _failure(self, problem: str, status: object) -> NoReturn:
        problem = " ".join(problem.split())  # one line, so the whole report stays together
        if status == 429 or _LIMIT_REPORT.search(problem):
            raise RunOver(f"{LIMIT_REACHED}, run again once it has reset: {problem}", 429)
        if status in (401, 403) or _SIGN_IN_REPORT.search(problem):
            raise RunOver(f"the client is not signed in or may not use the model: {problem}")
        raise ProviderError(problem, status if isinstance(status, int) else None)

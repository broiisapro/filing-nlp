"""Run a live `predict-llm` command again after a usage limit, once the limit has reset.

    python -m filing_nlp.llm.resume --max-calls 6100 -- filing-nlp predict-llm ... --mode live

`--max-calls` covers all the runs together: each is given what is left of it. Only a stop
at a usage limit is waited out. Anything else, a sign-in problem included, ends the wrapper.
Saved answers are never asked for again, so running the same command is all it takes.
"""

import argparse
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from filing_nlp.llm.provider import LIMIT_REACHED
from filing_nlp.llm.recordings import DEFAULT_FOLDER, read_folder

MOST_RESTARTS = 8
MOST_WITHOUT_AN_ANSWER = 5  # runs in a row that saved nothing new
UNNAMED_WAIT = 30 * 60.0  # seconds, when the message names no time
SLACK = 60.0  # seconds past the named time

_SENT = re.compile(r"^(\d+) requests sent", re.MULTILINE)
_AT_SECOND = re.compile(r"\|(\d{10})\b")  # seconds since 1970
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_AT_TIME = re.compile(
    rf"resets?(?: at)? (?:(?P<month>{'|'.join(_MONTHS)})[a-z]*\.? (?P<day>\d{{1,2}}),?(?: at)? )?"
    r"(?P<hour>1[0-2]|0?[1-9])(?::(?P<minute>[0-5]\d))? ?(?P<half>[ap])\.?m\b\.?"
    r"(?: \((?P<zone>[A-Za-z_]+/[A-Za-z_/+-]+)\))?",
    re.IGNORECASE,
)


def _named_time(found: re.Match[str], now: datetime) -> datetime | None:
    """The next time the clock, and the date if one is given, reads what the message says."""
    try:
        here = now.astimezone(ZoneInfo(found["zone"])) if found["zone"] else now.astimezone()
        hour = int(found["hour"]) % 12 + (12 if found["half"].lower() == "p" else 0)
        reset = here.replace(hour=hour, minute=int(found["minute"] or 0), second=0, microsecond=0)
        if found["month"]:
            month = _MONTHS.index(found["month"].lower()) + 1
            reset = reset.replace(month=month, day=int(found["day"]))
            if reset < here - timedelta(days=1):
                reset = reset.replace(year=reset.year + 1)
        elif reset <= here:
            reset += timedelta(days=1)
    except (ValueError, ZoneInfoNotFoundError):
        return None
    return reset


def wait_until_reset(message: str, now: datetime) -> float:
    """Seconds to wait before the limit that `message` reports has reset."""
    if found := _AT_SECOND.search(message):
        return max(int(found[1]) - now.timestamp(), 0.0) + SLACK
    if (found := _AT_TIME.search(message)) and (reset := _named_time(found, now)):
        return max((reset - now).total_seconds(), 0.0) + SLACK
    return UNNAMED_WAIT


def _recordings(command: Sequence[str]) -> Path:
    for word, value in zip(command, [*command[1:], ""], strict=True):
        if word == "--recordings":
            return Path(value)
        if word.startswith("--recordings="):
            return Path(word.partition("=")[2])
    return DEFAULT_FOLDER


def _say(text: str) -> None:
    print(f"{datetime.now().astimezone():%Y-%m-%d %H:%M:%S %Z} resume: {text}", flush=True)


def _run(command: Sequence[str]) -> tuple[int, str]:
    """Run the command, passing its output on as it comes."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    lines = []
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
    ) as child:
        for line in child.stdout or ():
            print(line, end="", flush=True)
            lines.append(line)
    return child.returncode, "".join(lines)


def resume(
    command: Sequence[str], *, max_calls: int, sleep: Callable[[float], None] = time.sleep
) -> int:
    folder = _recordings(command)
    used = without_an_answer = 0
    for restarts in range(MOST_RESTARTS + 1):
        saved = len(read_folder(folder)[0])
        _say(f"run {restarts + 1}, {saved} answers saved, {max_calls - used} calls left")
        code, said = _run([*command, "--max-calls", str(max_calls - used)])
        if code == 0:
            _say("finished")
            return 0
        limit = [line for line in said.splitlines() if LIMIT_REACHED in line]
        sent = _SENT.findall(said)
        if not limit or not sent:
            _say(f"stopped with status {code}; not a usage limit, so not run again")
            return 1
        used += int(sent[-1])
        new = len(read_folder(folder)[0]) - saved
        without_an_answer = 0 if new else without_an_answer + 1
        if (
            used >= max_calls
            or without_an_answer == MOST_WITHOUT_AN_ANSWER
            or restarts == MOST_RESTARTS
        ):
            break
        seconds = wait_until_reset(limit[-1], datetime.now().astimezone())
        _say(f"usage limit; waiting {seconds / 60:.0f} minutes")
        sleep(seconds)
    _say(f"giving up after {used} calls and {restarts} restarts")
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m filing_nlp.llm.resume")
    parser.add_argument("--max-calls", type=int, required=True, help="for all runs together")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="after --")
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.max_calls < 1:
        print("give a command after -- and a limit of at least 1", file=sys.stderr)
        return 2
    if any(word.split("=")[0] == "--max-calls" for word in command):
        print("the command takes its --max-calls from the wrapper's", file=sys.stderr)
        return 2
    return resume(command, max_calls=args.max_calls)


if __name__ == "__main__":
    raise SystemExit(main())

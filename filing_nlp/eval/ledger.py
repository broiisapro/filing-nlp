"""A record of every time the real test filings were scored.

A test score only means something if the test filings didn't help choose the model. Looking
at them again and again is a way of choosing, so each look leaves a line in one file, and
the reports say how many there have been. The file has a fixed place: writing reports
somewhere else doesn't hide a run.
"""

import json
import subprocess
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LEDGER_PATH = ROOT / "reports" / "test-evaluations.jsonl"
# Filings committed for tests. Scoring only these says nothing about a model.
PRACTICE_LIST = ROOT / "tests" / "fixtures" / "sec" / "accessions.txt"


@dataclass(frozen=True)
class Entry:
    time: str
    model: str
    model_version: str
    corpus_sha256: str
    filings: int
    commit: str | None
    uncommitted_changes: bool | None


def practice_accessions() -> set[str]:
    """Each line of the list is a company number and an accession number."""
    if not PRACTICE_LIST.is_file():
        return set()
    lines = PRACTICE_LIST.read_text(encoding="utf-8").splitlines()
    return {line.split()[1] for line in lines if line.strip()}


def is_practice(accessions: Iterable[str]) -> bool:
    """Whether all of these are committed test filings. When in doubt, a run is real."""
    return set(accessions) <= practice_accessions()


def _git(*arguments: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def current_commit() -> tuple[str | None, bool | None]:
    """The commit of the code, and whether files other than the reports changed or were added."""
    commit = _git("rev-parse", "HEAD")
    changes = _git("status", "--porcelain", "--", ".", ":(exclude)reports")
    return commit, None if changes is None else bool(changes)


def record(models: Iterable[tuple[str, str]], corpus_sha256: str, filings: int) -> None:
    """Add one line for each (model, version)."""
    commit, changed = current_commit()
    time = datetime.now(UTC).isoformat(timespec="seconds")
    lines = [
        json.dumps(asdict(Entry(time, model, version, corpus_sha256, filings, commit, changed)))
        for model, version in models
    ]
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER_PATH.open("a", encoding="utf-8") as file:
        file.write("".join(f"{line}\n" for line in lines))


def _entries() -> list[dict[str, Any]]:
    if not LEDGER_PATH.is_file():
        return []
    return [json.loads(line) for line in LEDGER_PATH.read_text(encoding="utf-8").splitlines()]


def runs(model: str) -> tuple[int, int]:
    """How often a model was scored on the test filings, and in how many versions."""
    versions = [entry["model_version"] for entry in _entries() if entry["model"] == model]
    return len(versions), len(set(versions))


def was_scored(model: str, version: str, corpus_sha256: str, filings: int) -> bool:
    """Whether a run on this many test filings is on record. A run on fewer doesn't count."""
    wanted = (model, version, corpus_sha256)
    return any(
        (entry["model"], entry["model_version"], entry["corpus_sha256"]) == wanted
        and entry["filings"] >= filings
        for entry in _entries()
    )

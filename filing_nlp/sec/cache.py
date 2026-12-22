"""Raw files exactly as SEC sent them, written once and listed in a manifest.

Layout, the same for a real download and for the test files:

    manifest.jsonl          one line per file: url, path, sha256, size, time
    raw/<host>/<url path>   the file itself
    partial/                files being written; emptied at the next start
"""

import fcntl
import hashlib
import json
import os
import re
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Self
from urllib.parse import unquote, urlsplit

HOSTS = frozenset({"data.sec.gov", "www.sec.gov"})
_SEGMENT = re.compile(r"[A-Za-z0-9._~%+-]+")


class CacheError(Exception):
    """The folder of raw files can't be used as it is."""


class NotInCache(CacheError):
    """Offline mode was asked for a file that was never downloaded."""


@dataclass(frozen=True)
class Entry:
    url: str
    path: str
    sha256: str
    size: int
    time: str


def path_for(url: str) -> str:
    """Where a URL is kept, relative to the cache folder. Only plain SEC file URLs have a place."""
    parts = urlsplit(url)
    segments = parts.path.split("/")[1:]
    if (
        parts.scheme != "https"
        or parts.netloc not in HOSTS
        or parts.query
        or parts.fragment
        or not segments
    ):
        raise ValueError(f"not a plain SEC file URL: {url}")
    for segment in segments:
        plain = unquote(segment)
        if not _SEGMENT.fullmatch(segment) or plain in {".", ".."} or "/" in plain:
            raise ValueError(f"unexpected characters in the path of this URL: {url}")
    return "/".join(["raw", parts.netloc, *segments])


class RawCache:
    def __init__(self, root: Path, *, offline: bool = False) -> None:
        self.root = root
        self.offline = offline
        self._manifest = root / "manifest.jsonl"
        self._partial = root / "partial"
        self._lock: int | None = None
        if offline:
            if not self._manifest.is_file():
                raise CacheError(
                    f"no manifest.jsonl in {root}, so there is nothing to read offline"
                )
        else:
            root.mkdir(parents=True, exist_ok=True)
            self._take_lock()
            shutil.rmtree(self._partial, ignore_errors=True)
        self._entries = self._load()

    def _take_lock(self) -> None:
        """Two downloads side by side would together go over the request limit."""
        lock = os.open(self.root / ".lock", os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            os.close(lock)
            raise CacheError(f"another download is already using {self.root}") from error
        self._lock = lock

    def _load(self) -> dict[str, Entry]:
        if not self._manifest.is_file():
            return {}
        content = self._manifest.read_bytes()
        whole = content[: content.rfind(b"\n") + 1]
        if whole != content and not self.offline:
            # The last run was killed while adding a line. Its file is found again by `read`.
            with self._manifest.open("r+b") as manifest:
                manifest.truncate(len(whole))
        entries = (Entry(**json.loads(line)) for line in whole.splitlines())
        return {entry.url: entry for entry in entries}

    def read(self, url: str) -> bytes | None:
        """The saved file, or None if it still has to be downloaded."""
        path = path_for(url)
        entry = self._entries.get(url)
        if entry is None:
            if self.offline:
                raise NotInCache(f"not in the offline files in {self.root}: {url}")
            if not (self.root / path).is_file():
                return None
            # Files only get their final name once complete, so this one is whole. The last run
            # was stopped between saving it and listing it.
            content = (self.root / path).read_bytes()
            self._list(url, path, content)
            return content
        try:
            content = (self.root / entry.path).read_bytes()
        except FileNotFoundError as error:
            raise CacheError(f"{entry.path} is in the manifest but missing on disk") from error
        if hashlib.sha256(content).hexdigest() != entry.sha256:
            raise CacheError(f"{entry.path} has changed since it was downloaded")
        return content

    def write(self, url: str, content: bytes) -> None:
        """Save a complete file under its final name in one step, then list it."""
        if self.offline:
            raise CacheError("offline files are never written")
        path = path_for(url)
        final = self.root / path
        final.parent.mkdir(parents=True, exist_ok=True)
        self._partial.mkdir(exist_ok=True)
        temporary = self._partial / hashlib.sha256(url.encode()).hexdigest()
        with temporary.open("wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, final)
        self._list(url, path, content)

    def _list(self, url: str, path: str, content: bytes) -> None:
        entry = Entry(
            url=url,
            path=path,
            sha256=hashlib.sha256(content).hexdigest(),
            size=len(content),
            time=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        with self._manifest.open("a", encoding="utf-8") as manifest:
            manifest.write(json.dumps(asdict(entry)) + "\n")
        self._entries[url] = entry

    def close(self) -> None:
        if self._lock is not None:
            shutil.rmtree(self._partial, ignore_errors=True)
            os.close(self._lock)  # Closing the file also gives the lock back.
            self._lock = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()

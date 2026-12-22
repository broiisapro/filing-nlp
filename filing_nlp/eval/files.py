"""Write report files whole or not at all."""

import json
from pathlib import Path
from typing import Any


def write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(f".{path.name}.part")
    unfinished.write_text(text, encoding="utf-8")
    unfinished.replace(path)


def write_json(content: Any, path: Path) -> None:
    write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", path)

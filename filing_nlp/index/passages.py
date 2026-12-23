"""Cut a text into passages that can be quoted, by position, so each one is exactly its slice."""

import re

# In characters. About 200 to 300 of the 512 word pieces the embedding model reads.
WANTED = 800
LONGEST = 1000

_LINE = re.compile(r"[^\n]+")
_SENTENCE_END = re.compile(r"[.!?;:][”\"’)]*\s+")
_SPACE = re.compile(r"\s+")


def split_passages(text: str) -> list[tuple[int, int]]:
    """Start and end of each passage, in order. Together they hold everything but spaces."""
    passages: list[tuple[int, int]] = []
    for start, end in _pieces(text):
        # Short lines, such as the rows of a table, mean something only together.
        if passages and end - passages[-1][0] <= WANTED:
            passages[-1] = (passages[-1][0], end)
        else:
            passages.append((start, end))
    return passages


def _pieces(text: str) -> list[tuple[int, int]]:
    """Lines, and parts of lines that are too long."""
    pieces = []
    for line in _LINE.finditer(text):
        start, end = _trim(text, *line.span())
        while end - start > LONGEST:
            cut = _cut(text, start)
            pieces.append(_trim(text, start, cut))
            start, end = _trim(text, cut, end)
        if start < end:
            pieces.append((start, end))
    return pieces


def _cut(text: str, start: int) -> int:
    """Where to end a passage: after a sentence, else between words, else anywhere."""
    for pattern in (_SENTENCE_END, _SPACE):
        ends = [match.end() for match in pattern.finditer(text, start, start + WANTED)]
        if ends and ends[-1] > start + WANTED // 4:
            return ends[-1]
    return start + WANTED


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    inside = text[start:end]
    return start + len(inside) - len(inside.lstrip()), end - len(inside) + len(inside.rstrip())

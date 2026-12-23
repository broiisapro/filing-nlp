"""A keyword rule for the guidance task: the simple method that a model has to beat.

It was written from press releases of the training split and committed before any label of the
listed test releases had been looked at. It is not adjusted afterwards: its answers for them are
committed beside the labels.

It reads one sentence at a time. The first one that says "raises" or "lowers" near "guidance",
"outlook" or "forecast" decides. Without one, a sentence that says "reaffirms" makes the release
`maintained`. Without that, a forecast with a figure in it makes it `initiated`, also one worded
as "we expect". Everything else is `none`.

    python -m filing_nlp.eval.keyword_rule --corpus data/guidance.parquet
"""

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import polars as pl

from filing_nlp.corpus.guidance import read_releases
from filing_nlp.eval.files import write_text
from filing_nlp.labeling import release_list

FOLDER = Path(__file__).resolve().parents[2] / "data" / "labels"
ANSWERS = FOLDER / "guidance_keyword_rule.jsonl"

_FORECAST = r"\b(?:guidance|outlook|forecasts?)\b"
# How far apart the verb and the forecast may be: "raises full-year 2023 adjusted EPS guidance".
_NEAR = r"[^.;]{0,80}?"
PATTERNS = {
    # Legal notices, accounting rules, forecasts that are not given, and results measured
    # against an earlier forecast.
    "skip": r"forward-looking|safe harbor|private securities|accounting|\bSEC\b|\btax law"
    r"|\b(?:not|unable to|without) (?:\w+ ){0,2}(?:provid|forecast|giv)\w*"
    r"|\b(?:above|below|exceed\w*|in line with|compared (?:to|with)) (?:\w+ ){0,6}" + _FORECAST,
    "raised": rf"\b(?:rais(?:e|es|ed|ing)|increas(?:e|es|ed|ing)|lift(?:s|ed|ing))\b{_NEAR}"
    rf"{_FORECAST}|{_FORECAST} (?:is |was |has been )?(?:raised|increased)\b",
    "lowered": rf"\b(?:lower(?:s|ed|ing)|reduc(?:es|ed|ing)|cut(?:s|ting)?|decreas(?:es|ed|ing))\b"
    rf"{_NEAR}{_FORECAST}|{_FORECAST} (?:is |was |has been )?(?:lowered|reduced|cut)\b",
    "maintained": rf"\b(?:reaffirm|reiterat|affirm|confirm|maintain)\w*\b{_NEAR}{_FORECAST}"
    rf"|{_FORECAST}{_NEAR}\b(?:unchanged|reaffirmed|reiterated|maintained)\b",
    "initiated": rf"{_FORECAST}.*(?:\$ ?\d|\d ?%|\d percent)"
    rf"|(?:\$ ?\d|\d ?%|\d percent).*{_FORECAST}"
    rf"|\b(?:provid|issu|introduc|initiat|announc)\w*\b{_NEAR}{_FORECAST}"
    r"|\b(?:expects?|anticipates?|projects?)\b.*\b(?:quarter|full[- ]year|fiscal|20\d\d)\b"
    r".*(?:\$ ?\d|\d ?%|\d percent)",
}
RULE = hashlib.sha256(json.dumps(PATTERNS).encode()).hexdigest()[:12]
_FOUND = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in PATTERNS.items()}
_SENTENCE_END = re.compile(r"\n|(?<=[.;!?])\s+")


def _sentences(text: str) -> Iterator[str]:
    for sentence in _SENTENCE_END.split(text):
        if sentence and not _FOUND["skip"].search(sentence):
            yield sentence


def label(text: str) -> str:
    said = set()
    for sentence in _sentences(text):
        for change in ("raised", "lowered"):
            if _FOUND[change].search(sentence):
                return change
        said |= {name for name in ("maintained", "initiated") if _FOUND[name].search(sentence)}
    return next((name for name in ("maintained", "initiated") if name in said), "none")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m filing_nlp.eval.keyword_rule")
    parser.add_argument("--corpus", required=True, help="the press releases, guidance.parquet")
    parser.add_argument("--out", default=str(ANSWERS))
    args = parser.parse_args(argv)
    try:
        listed = release_list.read_sample(FOLDER / release_list.LIST_NAME)
        rows = release_list.texts_in_order(listed, read_releases(Path(args.corpus)))
    except (OSError, ValueError, pl.exceptions.PolarsError) as error:
        print(f"keyword_rule: {error}", file=sys.stderr)
        return 1
    lines = [
        json.dumps({"accession": row["accession"], "label": label(str(row["text"])), "rule": RULE})
        for row in rows
    ]
    write_text("".join(f"{line}\n" for line in lines), Path(args.out))
    print(f"{len(lines)} releases labelled by rule {RULE}: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

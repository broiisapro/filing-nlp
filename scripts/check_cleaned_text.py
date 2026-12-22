"""Fail if any text in a corpus file still names a label: `check_cleaned_text.py corpus.parquet`.

`build-corpus` checks each text as it cleans it. This reads the file that was written. It first
makes sure that the check would notice a label's heading if one were put back.
"""

import sys

from filing_nlp.corpus.leakage import find_traces
from filing_nlp.schemas import load_labels, read_corpus


def unnoticed_headings(text: str) -> list[str]:
    """Headings that could be put back into `text` without the check saying anything."""
    headings = []
    for label in load_labels():
        if label.code:
            headings += [f"Item {label.code} {label.title}.", f"{label.title}."]
    return [heading for heading in headings if not find_traces(f"{heading}\n{text}")]


def main(path: str) -> int:
    corpus = read_corpus(path)
    if corpus.is_empty():
        print(f"{path} holds no filings", file=sys.stderr)
        return 1

    unnoticed = unnoticed_headings(corpus["text"][0])
    if unnoticed:
        print(f"the check does not notice: {unnoticed}", file=sys.stderr)
        return 1

    found = {
        accession: traces
        for accession, text in zip(corpus["accession"], corpus["text"], strict=True)
        if (traces := find_traces(text))
    }
    for accession, traces in list(found.items())[:20]:
        print(f"{accession}: {traces[:3]}", file=sys.stderr)
    print(f"{corpus.height} cleaned texts read, {len(found)} with label text")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

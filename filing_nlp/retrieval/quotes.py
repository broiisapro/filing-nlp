"""Whether a quote really is in a text, word for word."""

import re

# Fewer words than this show nothing: "the company" is in almost every filing.
MIN_WORDS = 3

_WORD = re.compile(r"\w+")


def found_in(quote: str, source: str) -> bool:
    """Whether `source` holds `quote`: the same words, spelling, punctuation and order.

    Only the spaces and line breaks between words may differ. A quote may not begin or end
    inside a word or a number, so "$1.2" is not found in "$1.25", and it may not leave off a
    hyphenated part or a minus sign, so "binding" is not found in "non-binding".
    """
    if len(_WORD.findall(quote)) < MIN_WORDS:
        return False
    words = quote.split()
    pattern = r"\s+".join(map(re.escape, words))
    if words[0][0].isalnum():
        pattern = r"(?<!\w)(?<!\w-)" + pattern
    if words[0][0].isdigit():
        pattern = r"(?<!\d[.,])(?<![-\u2212\u2013])" + pattern
    if words[-1][-1].isalnum():
        pattern += r"(?!\w)(?!-\w)"
    if words[-1][-1].isdigit():
        pattern += r"(?![.,]\d)"
    return re.search(pattern, source) is not None

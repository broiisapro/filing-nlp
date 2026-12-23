"""From a filing's HTML to the words it uses to say what happened.

A filing prints its own label: "Item 2.02 Results of Operations and Financial Condition". Here the
cover page, headings, titles, mentions of items, exhibit list and signatures are taken out.
Nothing marks where something was removed, because the mark would be a clue too.

The API cleans whatever it is sent, so no text may take much longer than its length. That is what
the patterns that never go back, `(?>...)` and `*+`, and the limits on repeats are for.

`leakage.py` checks the result with patterns of its own. Keep the two apart.
"""

import re
from collections.abc import Iterable
from html import unescape

from selectolax.lexbor import LexborHTMLParser, LexborNode

# --- HTML to text ---------------------------------------------------------------------------

_BLOCKS = frozenset(
    [
        "address",
        "article",
        "aside",
        "blockquote",
        "body",
        "center",
        "dd",
        "div",
        "dl",
        "dt",
        "fieldset",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tbody",
        "tfoot",
        "thead",
        "ul",
    ]
)
_HIDDEN = frozenset(["head", "script", "style", "title", "noscript", "template", "ix:header"])
_DISPLAY_NONE = re.compile(r"display\s*:\s*none", re.IGNORECASE)
# Python stops at 1,000 nested calls. Real filings stay far below this.
_MAX_DEPTH = 200

# Stands where something was removed until the text around it is mended. Never in a result.
_GAP = "\ue000"
_INVISIBLE = re.compile(f"[\u200b-\u200f\u2060\ufeff\u00ad{_GAP}]")


def decode_html(content: bytes) -> str:
    """Filings are UTF-8 or, in older tools, the Windows character set."""
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("cp1252", errors="replace")


def html_to_text(html: str) -> str:
    """Visible text with one line per paragraph or table row."""
    root = LexborHTMLParser(html).root
    return _tidy_lines(_text(root, 0)) if root is not None else ""


def _text(node: LexborNode, depth: int) -> str:
    tag = node.tag or ""
    if tag == "-text":
        return re.sub(r"\s+", " ", node.text_content or "")
    if tag == "br":
        return "\n"
    if tag in _HIDDEN or tag.startswith(("-", "_", "!")):
        return ""
    if _DISPLAY_NONE.search(node.attributes.get("style") or ""):
        return ""
    if depth > _MAX_DEPTH:
        return "\n" + re.sub(r"\s+", " ", node.text(deep=True, separator=" ")) + "\n"
    if tag == "pre":
        return "\n" + unescape(node.text(deep=True)) + "\n"
    parts = [_text(child, depth + 1) for child in node.iter(include_text=True)]
    if tag == "tr":
        cells = [cell for part in parts if (cell := _tidy_lines(part))]
        # A row of data belongs on one line. A row that only places paragraphs doesn't.
        separator = "\n" if any("\n" in cell for cell in cells) else " "
        return "\n" + separator.join(cells) + "\n"
    if tag in {"td", "th"}:
        return " " + "".join(parts) + " "
    text = "".join(parts)
    return f"\n{text}\n" if tag in _BLOCKS else text


def _tidy_lines(text: str) -> str:
    text = _INVISIBLE.sub("", text)
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


# --- item numbers ---------------------------------------------------------------------------

_ITEM = r"I\s?T\s?E\s?M(?:\s?S)?"
_ONE = r"[1-9]\s?\.\s?0\s?[1-9](?!\d)"
_PART = r"(?:\s?\([a-z0-9]{1,4}\)(?:\s?(?:,|and|or|through|-|–)\s?(?=\([a-z0-9]{1,4}\)))*)*"
_AND = r"\s*(?:,|;|/|&|\+|and|or|through|to|–|-)\s*(?:and\s+|or\s+)?"
_NUMBERS = rf"(?>{_ONE}{_PART}(?:{_AND}(?:{_ITEM}\s*)?{_ONE}{_PART})*)"
MENTION = rf"\b{_ITEM}(?:\s*(?:Nos?|Numbers?)\b\.?)?[\s:#.–—-]*{_NUMBERS}"

_mention = re.compile(MENTION, re.IGNORECASE)
_number = re.compile(_ONE)

# --- titles ---------------------------------------------------------------------------------

_TITLES = (
    "Entry into a Material Definitive Agreement",
    "Termination of a Material Definitive Agreement",
    "Mine Safety - Reporting of Shutdowns and Patterns of Violations",
    "Material Cybersecurity Incidents",
    "Completion of Acquisition or Disposition of Assets",
    "Results of Operations and Financial Condition",
    "Creation of a Direct Financial Obligation or an Obligation under an Off-Balance Sheet Arrangement of a Registrant",
    "Triggering Events That Accelerate or Increase a Direct Financial Obligation or an Obligation under an Off-Balance Sheet Arrangement",
    "Costs Associated with Exit or Disposal Activities",
    "Notice of Delisting or Failure to Satisfy a Continued Listing Rule or Standard; Transfer of Listing",
    "Unregistered Sales of Equity Securities",
    "Material Modification to Rights of Security Holders",
    "Changes in Registrant's Certifying Accountant",
    "Non-Reliance on Previously Issued Financial Statements or a Related Audit Report or Completed Interim Review",
    "Changes in Control of Registrant",
    "Departure of Directors or Certain Officers; Election of Directors; Appointment of Certain Officers; Compensatory Arrangements of Certain Officers",
    "Amendments to Articles of Incorporation or Bylaws; Change in Fiscal Year",
    "Temporary Suspension of Trading Under Registrant's Employee Benefit Plans",
    "Amendments to the Registrant's Code of Ethics, or Waiver of a Provision of the Code of Ethics",
    "Change in Shell Company Status",
    "Submission of Matters to a Vote of Security Holders",
    "Shareholder Director Nominations",
    "ABS Informational and Computational Material",
    "Change of Servicer or Trustee",
    "Change in Credit Enhancement or Other External Support",
    "Failure to Make a Required Distribution",
    "Securities Act Updating Disclosure",
    "Regulation FD Disclosure",
    "Financial Statements and Exhibits",
    # Parts that filers use on their own, and titles from before 2006.
    "Creation of a Direct Financial Obligation or an Obligation under an Off-Balance Sheet Arrangement",
    "Creation of a Direct Financial Obligation",
    "Notice of Delisting or Failure to Satisfy a Continued Listing Rule or Standard",
    "Departure of Directors or Principal Officers",
    "Departure of Directors or Certain Officers",
    "Appointment of Principal Officers",
    "Appointment of Certain Officers",
    "Compensatory Arrangements of Certain Officers",
    "Amendments to Articles of Incorporation or Bylaws",
    "Exhibit Index",
    "Index to Exhibits",
)
# Also ordinary words, so these go only when written as a title or alone on a line.
_ORDINARY_TITLES = (
    "Bankruptcy or Receivership",
    "Material Impairments",
    "Static Pool",
    "Other Events",
)
_SECTION_TITLES = (
    "Registrant's Business and Operations",
    "Financial Information",
    "Securities and Trading Markets",
    "Matters Related to Accountants and Financial Statements",
    "Corporate Governance and Management",
    "Asset-Backed Securities",
    "Regulation FD",
    "Other Events",
    "Financial Statements and Exhibits",
)


def _squeeze(text: str) -> tuple[str, list[int]]:
    """The letters alone, in small type, and where each one was."""
    places = [n for n, char in enumerate(text) if char.isalpha() and len(char.lower()) == 1]
    return "".join(text[n].lower() for n in places), places


def _longest_first(titles: Iterable[str]) -> list[str]:
    return sorted((_squeeze(title)[0] for title in titles), key=len, reverse=True)


_ALWAYS = _longest_first(_TITLES)
_ORDINARY = _longest_first(_ORDINARY_TITLES)
_ANY = _longest_first([*_TITLES, *_ORDINARY_TITLES])
_SMALL_WORDS = frozenset(
    ["a", "an", "and", "in", "into", "of", "on", "or", "the", "to", "under", "with", "that"]
)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower())) - _SMALL_WORDS


_TITLE_WORDS = [_words(title) for title in [*_TITLES, *_ORDINARY_TITLES]]
_ANY_TITLE_WORD = frozenset().union(*_TITLE_WORDS)


def _drop_titles(text: str) -> str:
    """Remove every known title, however it is spaced, wherever it stands."""
    letters, places = _squeeze(text)
    spans: list[tuple[int, int]] = []
    for title in [*_ALWAYS, *_ORDINARY]:
        at = letters.find(title)
        while at != -1:
            start, end = places[at], places[at + len(title) - 1] + 1
            whole = not (start and text[start - 1].isalpha()) and not text[end : end + 1].isalpha()
            if whole and (title not in _ORDINARY or _written_as_title(text, start, end)):
                spans.append((start, end))
            at = letters.find(title, at + 1)
    kept, last = [], 0
    for start, end in sorted(spans):
        if start >= last:
            kept += [text[last:start], _GAP]
        last = max(last, end)
    return "".join([*kept, text[last:]])


# How far to look for other words on a title's line.
_NEAR = 200


def _written_as_title(text: str, start: int, end: int) -> bool:
    words = re.findall(r"[^\W\d_]+", text[start:end])
    if all(word[0].isupper() for word in words if word.lower() not in _SMALL_WORDS):
        return True
    before = text[max(0, start - _NEAR) : start].rpartition("\n")[2]
    after = text[end : end + _NEAR].partition("\n")[0]
    return not any(char.isalnum() for char in before + after)


def _title_at_start(text: str) -> int:
    """How far a known title reaches from the start of a text, 0 if there is none."""
    letters, places = _squeeze(text[:400])
    for title in _ANY:
        if letters.startswith(title):
            end = places[len(title) - 1] + 1
            if not text[end : end + 1].isalpha():
                return end
    return 0


def _end_of_a_title(text: str) -> bool:
    """What is left when a title goes on after the part that is known, such as "Officers."."""
    words = _words(text)
    return 0 < len(words) <= 2 and len(text) < 60 and words <= _ANY_TITLE_WORD


def _like_a_title(text: str) -> bool:
    """Filers shorten and reword titles. Most words of a short line come from one title."""
    words = _words(text)
    if len(text) > 260 or len(words) < 2:
        return False
    return max(len(words & title) for title in _TITLE_WORDS) >= 0.6 * len(words)


# --- parts of a filing ----------------------------------------------------------------------

_COVER = re.compile(
    r"(17 CFR)|(commission file\b)|(employer identification)|(indicate by check\s?mark)"
    r"|^\W*(FORM\s+8\s*-\s*K)(?:\s*/\s*A)?\W*$|^\W*(emerging growth company)\W*$",
    re.IGNORECASE,
)
_NOTE = re.compile(r"(?:introductory|explanatory)\s+note\b", re.IGNORECASE)
_SECTION = re.compile(r"section\s*[1-9]\b[\s.:–—-]*", re.IGNORECASE)
_EXHIBITS = re.compile(
    r"(?:exhibits?\s+index|index\s+(?:to|of)\s+exhibits)\b|\(d\)\s*exhibits?\W*$", re.IGNORECASE
)
_SIGNED = re.compile(
    r"pursuant to the requirements? of the securities (?:and )?exchange act", re.IGNORECASE
)
_SIGNATURE = re.compile(r"s\s?i\s?g\s?n\s?a\s?t\s?u\s?r\s?e(?:\s?s|\(s\))?\W*", re.IGNORECASE)
_HAND = re.compile(r"/\s*s\s*/", re.IGNORECASE)
# Items 5.02 and 9.01 number their paragraphs like this, some with the item's number in front.
_LETTERS = re.compile(rf"^\W*(?:{_ONE}\s?\()?[a-f]\)(?:\W*(?:(?:and|or)\W*)?\([a-f]\))*[\s.,:–—-]*")
_PAGE_NUMBER = re.compile(r"\W*\d{1,3}\W*")
_CONTENTS = re.compile(r"\W*(?:table\s+of\s+contents|signatures?\W*\d{1,3})\W*", re.IGNORECASE)


# What is left of a heading whose first part was somewhere else, such as "and 7.01".
_BARE_NUMBER = re.compile(rf"(and\s|or\s|&)?\s*{_ONE}\W*", re.IGNORECASE)


def _heading(line: str) -> re.Match[str] | None:
    """The item numbers a line starts with, unless the line is a sentence about an item."""
    match = _mention.match(line)
    if match is None:
        return None
    rest = line[match.end() :].lstrip(" .:;–—-")
    if not rest or _title_at_start(rest) or re.match(r"[\"“‘(\[]*[A-Z0-9]", rest):
        return match
    return None


def _only_exhibits(match: re.Match[str]) -> bool:
    return {re.sub(r"\s", "", n) for n in _number.findall(match.group())} == {"9.01"}


_BROKEN_HEADINGS = [
    (re.compile(before, re.IGNORECASE), re.compile(after, re.IGNORECASE))
    for before, after in (
        (_ITEM, _ONE),
        (MENTION, rf"(?:,|;|/|&|and\b|or\b)\s*(?:{_ITEM}\s*)?{_ONE}"),
        (rf"{MENTION}\s*(?:,|;|/|&|and|or)", rf"(?:{_ITEM}\s*)?{_ONE}"),
        (rf"{MENTION}(?>.*\(furnished)[^)]*", r"[^()]{0,40}\)"),
    )
]
# Longer lines are paragraphs. Without a limit a heading could grow with every line it takes in.
_LONGEST_HEADING = 500


def _join_split_headings(lines: list[str]) -> list[str]:
    """Put a heading that was broken in the middle of its numbers back on one line."""
    joined: list[str] = []
    for line in lines:
        if (
            joined
            and len(joined[-1]) <= _LONGEST_HEADING
            and any(a.fullmatch(joined[-1]) and b.match(line) for a, b in _BROKEN_HEADINGS)
        ):
            joined[-1] += " " + line
        else:
            joined.append(line)
    return joined


def _split_glued_headings(line: str) -> list[str]:
    """Some filings have the first heading in the same paragraph as the end of the cover page."""
    parts, last = [], 0
    for match in _mention.finditer(line):
        before = line[max(0, match.start() - 2) : match.start()].rstrip()
        rest = line[match.end() : match.end() + 500].lstrip(" .:;–—-")
        if before and before[-1] in ".☐☒¨;:" and _title_at_start(rest):
            parts.append(line[last : match.start()].strip())
            last = match.start()
    return [*parts, line[last:].strip()]


def _drop_cover(lines: list[str]) -> list[str]:
    first = next((n for n, line in enumerate(lines) if _heading(line)), None)
    found = [(n, m.lastindex) for n, line in enumerate(lines[:first]) if (m := _COVER.search(line))]
    cover = [n for n, _ in found]
    # Without a heading after it, one such line can be part of an ordinary text.
    if not cover or (first is None and len({kind for _, kind in found}) < 2):
        return lines
    start = cover[-1] + 1 if first is None else first
    note = next((n for n in range(cover[-1] + 1, start) if _NOTE.match(lines[n])), start)
    return lines[note:]


def _drop_end(lines: list[str]) -> list[str]:
    """Drop signatures and exhibit lists, each up to the next item, if one follows."""
    items = [n for n, line in enumerate(lines) if (m := _heading(line)) and not _only_exhibits(m)]
    after = items[-1] + 1 if items else 0
    signed = next((n for n in range(after, len(lines)) if _SIGNED.search(lines[n])), None)
    if signed is None:
        signed = next((n for n in range(after, len(lines)) if _SIGNATURE.fullmatch(lines[n])), None)
    if signed is None:
        signed = next((n for n in range(after, len(lines)) if _HAND.search(lines[n])), None)
    if signed is not None:
        while signed > after and _SIGNATURE.fullmatch(lines[signed - 1]):
            signed -= 1
        lines = lines[:signed]

    kept, listing = [], False
    for line in lines:
        match = _heading(line)
        if match:
            listing = _only_exhibits(match)
        elif _EXHIBITS.match(line):
            listing = True
        if not listing:
            kept.append(line)
    return kept


def _drop_headings(lines: list[str]) -> list[str]:
    kept: list[str] = []
    after_heading = False
    for line in lines:
        section = _SECTION.match(line)
        if section and _squeeze(line[section.end() :])[0] in _SECTION_LINES:
            continue
        match = _heading(line)
        if match:
            line = _after_title(line[match.end() :])
            after_heading = True
        elif after_heading:
            line = _after_title(line)
        elif (number := _BARE_NUMBER.match(line)) and (
            number[1]
            or _like_a_title(line[number.end() :])
            or _title_at_start(line[number.end() :])
        ):
            line = _after_title(line[number.end() :])
        if any(char.isalnum() for char in line):
            kept.append(line)
            after_heading = False
    return kept


# What some call "Other Events". Only after an item's number, where it can't be anything else.
_OTHER = re.compile(r"other\s+(?:event|information|items?|matters?)\W*", re.IGNORECASE)
_SECTION_LINES = frozenset(_squeeze(title)[0] for title in _SECTION_TITLES)


_AFTER_TITLE = re.compile(r"(?:and|&)(?:\s+|$)|\([^()]{1,80}\)|exhibits?\W*$", re.IGNORECASE)


def _after_title(line: str) -> str:
    """What is left of a line once the title at its start is gone."""
    changed = False
    while True:
        line = line.lstrip(" .,:;–—-|") if changed or not line[:1].isalnum() else line
        end = _title_at_start(line)
        if not end and changed:
            joined = _AFTER_TITLE.match(line)
            end = joined.end() if joined else 0
        if not end:
            break
        line, changed = line[end:], True
    sentence = re.match(r".*?[.](?=\s|$)", line)
    first = sentence.group() if sentence else line
    if _like_a_title(first) or _end_of_a_title(first) or _OTHER.fullmatch(first):
        return line[len(first) :].strip()
    return line


# --- mentions in sentences ------------------------------------------------------------------

_REPORT = r"(?:Current\s+)?Report(?:\s+on\s+Form\s+8\s?-\s?K)?|Form\s+8\s?-\s?K"
_IN_BRACKETS = re.compile(
    rf"\s?\((?:as|see|the|collectively)\b(?:{MENTION}|[^()])*+\)", re.IGNORECASE
)
_PHRASE = re.compile(
    r"(?:\b(?:pursuant\s+to|under|in|into|by|of|to|with|per|see|and|or)\s+){0,8}"
    r"(?:\b(?:this|the|such|both|each\s+of)\s+)?"
    rf"(?:\b(?:{_REPORT}),?\s+)?{MENTION}"
    r"(?:\s*,?\s*\b(?:above|below|hereof|herein|hereto)\b)?"
    rf"(?:\s+(?:of|on|to|in)\s+(?:(?:this|the|its|our|such)\s+)?(?:{_REPORT}))?",
    re.IGNORECASE,
)
# The regulation that item 7.01 is named after. Most filings that mention it have that item.
_REGULATION = r"\b(?:Regulation\s+Fair\s+Disclosure|Reg(?:ulation|\.)?\s?F\.?\s?D)\b"
_regulation = re.compile(_REGULATION, re.IGNORECASE)
_REGULATION_PHRASE = re.compile(
    r"(?:\b(?:pursuant\s+to|under|in|by|of|to|with|the|SEC(?:['’]s)?)\s+){0,8}"
    rf"{_REGULATION}(?:\s?\(\W{{0,3}}{_REGULATION}\W{{0,3}}\))?",
    re.IGNORECASE,
)
_ABOUT_THE_REPORT = re.compile(
    r"\W*(?:(?:in\s+accordance\s+with|pursuant\s+to)\s+general\s+instruction[^,]*,\s*)?"
    r"(?:(?:the|this|such|all|any)\s+)?(?:(?:foregoing|above|following)\s+)?"
    r"(?:information|disclosures?|descriptions?|contents?|text|matters)\b"
    r"|\W*(?:please\s+)?(?:see|refer\s+to)\b"
    rf"|\W*exhibits?\s+\d|\W*{MENTION}",
    re.IGNORECASE,
)
_REFERENCE = re.compile(
    r"^\W*see\b|incorporated|furnished|deemed|not\s+(?:be\s+)?filed", re.IGNORECASE
)
_SENTENCE_END = re.compile(r"[.!?][”\"’)]*\s+(?=[“\"(]?[A-Z])")
_ABBREVIATION = re.compile(
    r"\b(?:U\.S|Inc|Corp|Co|Ltd|No|Nos|Mr|Mrs|Ms|Dr|Jr|Sr|St|vs|Reg|L\.P|N\.A|[A-Z])\.$"
)


def _sentences(line: str) -> list[str]:
    parts, last = [], 0
    for match in _SENTENCE_END.finditer(line):
        if not _ABBREVIATION.search(line[max(0, match.end() - 12) : match.end()].rstrip()):
            parts.append(line[last : match.end()])
            last = match.end()
    return [*parts, line[last:]]


def _drop_mentions(line: str) -> str:
    if not _mention.search(line) and not _regulation.search(line):
        return line
    kept = []
    for sentence in _sentences(line):
        if _mention.search(sentence) or _regulation.search(sentence):
            if _ABOUT_THE_REPORT.match(sentence) and _REFERENCE.search(sentence):
                continue  # "The information in Item 7.01 shall not be deemed filed" says nothing.
            sentence = _IN_BRACKETS.sub(lambda m: _GAP if _mention.search(m[0]) else m[0], sentence)
            sentence = _PHRASE.sub(_GAP, sentence)
            sentence = _REGULATION_PHRASE.sub(_GAP, sentence)
        kept.append(sentence)
    return "".join(kept)


def _mend(text: str) -> str:
    """Close the gaps that removed words leave behind."""
    text = re.sub(rf"{_GAP}(?: *{_GAP})+", _GAP, text)
    loose = rf"(?=[ .,;:–—-]*{_GAP})[ {_GAP}.,;:–—-]*+"
    text = re.sub(rf"[(\[“\"]{loose}[)\]”\"]", _GAP, text)
    text = re.sub(rf"(?m)^{loose}", "", text)
    text = re.sub(
        rf"([.,;:]) ?{_GAP}[ {_GAP}]*(?:([.,;:]) ?)?",
        lambda m: ". " if m[2] == "." else m[1] + " ",
        text,
    )
    text = re.sub(rf" ?{_GAP}[ {_GAP}]*(?=[.,;:)\]”])", "", text)
    return re.sub(rf" ?{_GAP}[ {_GAP}]*", " ", text)


def clean_text(text: str) -> str:
    """Remove a filing's frame and everything that names its items. Safe to use twice."""
    lines = [
        part
        for line in _join_split_headings(_tidy_lines(text).split("\n"))
        for part in _split_glued_headings(line)
        if part and not _CONTENTS.fullmatch(part)
    ]
    lines = _drop_headings(_drop_end(_drop_cover(lines)))
    lines = [
        _LETTERS.sub("", line)
        for line in lines
        if not _PAGE_NUMBER.fullmatch(line) and not _SIGNATURE.fullmatch(line)
    ]
    whole = _drop_titles("\n".join(lines))
    whole = "\n".join(_drop_mentions(line) for line in whole.split("\n"))
    # A mention can run over the end of a line, so what is left is searched as a whole as well.
    whole = _regulation.sub(_GAP, _mention.sub(_GAP, whole))
    lines = [line.strip() for line in _mend(whole).split("\n")]
    return "\n".join(line for line in lines if any(char.isalnum() for char in line))


def clean_html(html: str) -> str:
    return clean_text(html_to_text(html))

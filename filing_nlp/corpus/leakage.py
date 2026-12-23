"""Looks for anything in a cleaned text that names its own label.

This is the check on `clean.py`, so it shares no patterns with it. The titles are copied from
SEC's Form 8-K (https://www.sec.gov/files/form8-k.pdf) and cover every item, not only the labels.
Text is compared without spaces and punctuation, so a title can't hide behind odd formatting.
"""

import re

OFFICIAL_TITLES = {
    "1.01": "Entry into a Material Definitive Agreement",
    "1.02": "Termination of a Material Definitive Agreement",
    "1.03": "Bankruptcy or Receivership",
    "1.04": "Mine Safety – Reporting of Shutdowns and Patterns of Violations",
    "1.05": "Material Cybersecurity Incidents",
    "2.01": "Completion of Acquisition or Disposition of Assets",
    "2.02": "Results of Operations and Financial Condition",
    "2.03": "Creation of a Direct Financial Obligation or an Obligation under an Off-Balance Sheet Arrangement of a Registrant",
    "2.04": "Triggering Events That Accelerate or Increase a Direct Financial Obligation or an Obligation under an Off-Balance Sheet Arrangement",
    "2.05": "Costs Associated with Exit or Disposal Activities",
    "2.06": "Material Impairments",
    "3.01": "Notice of Delisting or Failure to Satisfy a Continued Listing Rule or Standard; Transfer of Listing",
    "3.02": "Unregistered Sales of Equity Securities",
    "3.03": "Material Modification to Rights of Security Holders",
    "4.01": "Changes in Registrant’s Certifying Accountant",
    "4.02": "Non-Reliance on Previously Issued Financial Statements or a Related Audit Report or Completed Interim Review",
    "5.01": "Changes in Control of Registrant",
    "5.02": "Departure of Directors or Certain Officers; Election of Directors; Appointment of Certain Officers; Compensatory Arrangements of Certain Officers",
    "5.03": "Amendments to Articles of Incorporation or Bylaws; Change in Fiscal Year",
    "5.04": "Temporary Suspension of Trading Under Registrant’s Employee Benefit Plans",
    "5.05": "Amendments to the Registrant’s Code of Ethics, or Waiver of a Provision of the Code of Ethics",
    "5.06": "Change in Shell Company Status",
    "5.07": "Submission of Matters to a Vote of Security Holders",
    "5.08": "Shareholder Director Nominations",
    "6.01": "ABS Informational and Computational Material",
    "6.02": "Change of Servicer or Trustee",
    "6.03": "Change in Credit Enhancement or Other External Support",
    "6.04": "Failure to Make a Required Distribution",
    "6.05": "Securities Act Updating Disclosure",
    "6.06": "Static Pool",
    "7.01": "Regulation FD Disclosure",
    "8.01": "Other Events",
    "9.01": "Financial Statements and Exhibits",
}
SECTION_TITLES = {
    1: "Registrant’s Business and Operations",
    2: "Financial Information",
    3: "Securities and Trading Markets",
    4: "Matters Related to Accountants and Financial Statements",
    5: "Corporate Governance and Management",
    6: "Asset-Backed Securities",
    7: "Regulation FD",
    8: "Other Events",
    9: "Financial Statements and Exhibits",
}

# These are also ordinary words ("war or other events"). They count when written as a title: with
# capitals, or alone on a line.
_ORDINARY = {"1.03", "2.06", "6.06", "8.01"}

# Not "significant items: $(2.02) per share".
_CODE = re.compile(r"items?(?:nos?\.?|numbers?)?[^a-z0-9$]{0,4}[1-9]\.0[1-9](?!\d)")
# The rest of a heading like "Items 2.02 and 7.01" that was only partly removed.
_LEFT_OVER = re.compile(r"^\W*(?:and|or|&)\s*[1-9]\.0[1-9](?!\d)", re.IGNORECASE | re.MULTILINE)
_NUMBERED_LINE = re.compile(r"^\W*[1-9]\.0[1-9](?!\d)(.*)$", re.MULTILINE)
_NUMBER_AND_LETTER = re.compile(r"^\W*[1-9]\.0[1-9]\s*\([a-f]\)", re.MULTILINE)
# Item 7.01 is named after this regulation.
_REGULATION_FD = re.compile(r"\breg(?:ulation)?\W{0,3}(?:fd|fair\s+disclosure)\b", re.IGNORECASE)
# Items 5.02 and 9.01 number their paragraphs with these.
_LETTER = re.compile(r"^\W*\([a-f]\)", re.MULTILINE)
_INVISIBLE = re.compile(r"[\s\u200b-\u200f\u2060\ufeff\u00ad]+")


def _letters(text: str) -> str:
    return "".join(char for char in text.lower() if char.isalpha())


_LONG = {_letters(title): title for code, title in OFFICIAL_TITLES.items() if code not in _ORDINARY}
_SHORT = {_letters(OFFICIAL_TITLES[code]): OFFICIAL_TITLES[code] for code in _ORDINARY}
_SHORT_IN_CAPITALS = [
    (
        title,
        re.compile(
            r"\b"
            + r"\W+".join(
                f"{w[0].upper()}(?i:{w[1:]})" if len(w) > 2 else f"(?i:{w})" for w in title.split()
            )
            + r"\b"
        ),
    )
    for title in _SHORT.values()
]
_SECTIONS = [f"section{n}{_letters(title)}" for n, title in SECTION_TITLES.items()]
_LISTS = ("exhibitindex", "indextoexhibits")


def find_traces(text: str) -> list[str]:
    """What gives the label away, or an empty list."""
    solid = _INVISIBLE.sub("", text).lower()
    found = [match.group() for match in _CODE.finditer(solid)]

    found += [match.group().strip() for match in _LEFT_OVER.finditer(text)]
    for pattern in (_LETTER, _NUMBER_AND_LETTER, _REGULATION_FD):
        found += [match.group().strip() for match in pattern.finditer(text)]
    starts = tuple(_letters(title)[:10] for title in OFFICIAL_TITLES.values())
    for match in _NUMBERED_LINE.finditer(text):
        if _letters(match[1]).startswith(starts):
            found.append(match.group())

    letters = _letters(text)
    found += [title for squeezed, title in _LONG.items() if squeezed in letters]
    found += [words for words in _LISTS if words in letters]
    numbered = "".join(char for char in solid if char.isalnum())
    found += [section for section in _SECTIONS if section in numbered]

    found += [title for title, pattern in _SHORT_IN_CAPITALS if pattern.search(text)]
    found += [_SHORT[line] for line in map(_letters, text.splitlines()) if line in _SHORT]
    return found

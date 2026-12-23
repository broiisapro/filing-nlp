"""What a press release does to the company's own forecast: the labels and what they mean."""

LABELS: dict[str, str] = {
    "raised": "the company raises a forecast it gave before",
    "lowered": "the company lowers a forecast it gave before",
    "maintained": "the company confirms or repeats a forecast it gave before, without changing it",
    "initiated": "the company gives a forecast for a period for the first time",
    "none": "the release gives no forecast, or only withdraws one",
}

RULES = (
    "Judge from the release alone. A forecast with no sign of an earlier one for the same "
    "period is `initiated`.",
    "Only the company's own figures or ranges for a period not yet ended count. Results already "
    "achieved, general optimism and the legal notice about forward-looking statements do not.",
    "A range that is narrowed or widened goes by its midpoint.",
    "If some figures are raised and others lowered, go by earnings per share, or by revenue when "
    "no earnings forecast is given.",
    "If one forecast is raised, lowered or confirmed and another is new, the new one doesn't "
    "count.",
)

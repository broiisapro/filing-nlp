"""Labels for the listed test releases, made by a language model.

Two passes, each by another model, labelled every release on their own. Where they did not agree
on a label, a third reading, by the model of the first pass, saw both answers and settled it. One
line per release, in the order of the list.

The labels are for scoring only. They say what a language model makes of a release, which may
not be what a person would.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from filing_nlp.labeling.guidance import LABELS
from filing_nlp.labeling.release_list import Sample, SampleError

LANGUAGE_MODEL = "language model"
FILE_NAME = "guidance_model_labels.jsonl"


@dataclass(frozen=True)
class ModelLabel:
    accession: str
    label: str
    labelled_by: str
    settled: bool
    reason: str
    # What the two passes said. None if a pass gave no readable answer.
    first_label: str | None
    first_reason: str | None
    second_label: str | None
    second_reason: str | None

    @property
    def problem(self) -> str | None:
        if self.labelled_by != LANGUAGE_MODEL:
            return f"labelled by {self.labelled_by!r}, not {LANGUAGE_MODEL!r}"
        passes = (self.first_label, self.second_label)
        if unknown := {self.label, *passes} - {*LABELS, None}:
            return f"unknown label {min(map(str, unknown))!r}"
        if self.label is None or not self.reason:
            return "no label or no reason"
        agreed = self.first_label is not None and self.first_label == self.second_label
        if self.settled is agreed:
            return "settled must be true when the two passes differ, and only then"
        if agreed and self.label != self.first_label:
            return "both passes gave another label"
        return None


def read_model_labels(sample: Sample, path: Path) -> list[ModelLabel]:
    """The label of every listed release. Refused if one is missing, extra or out of order."""
    found = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            entry = ModelLabel(**json.loads(line))
            problem = entry.problem
        except (ValueError, TypeError) as error:
            raise SampleError(f"{path}, line {number}: not a label: {error}") from error
        if problem:
            raise SampleError(f"{path}, line {number}: {problem}")
        found.append(entry)
    if [entry.accession for entry in found] != sample.accessions:
        raise SampleError(f"{path} does not hold the listed releases, each once and in order")
    return found

"""The listed test releases: which ones they are, and the answers a person gave with `label-tool`.

Two files in one folder. `guidance_test_releases.json` lists the releases, drawn once before any
of them was read. The answers have one line each, with who gave it and a fingerprint of the list,
so neither the list nor the texts behind it can change without being noticed.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import polars as pl

from filing_nlp.eval.files import write_json, write_text
from filing_nlp.labeling.guidance import LABELS

SIZE = 300
SEED = 13
YEARS = (2024, 2025)
LIST_NAME = "guidance_test_releases.json"
PERSON = "person"


class SampleError(ValueError):
    """The sample or the answers cannot be used."""


@dataclass(frozen=True)
class Release:
    accession: str
    text_sha256: str


@dataclass(frozen=True)
class Sample:
    task: str
    seed: int
    releases: tuple[Release, ...]

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self)).encode()).hexdigest()[:12]

    @property
    def accessions(self) -> list[str]:
        return [release.accession for release in self.releases]


@dataclass(frozen=True)
class Answer:
    accession: str
    label: str
    time: str
    labelled_by: str = PERSON


def sample_path(answers: Path) -> Path:
    """The list the answers are about, in the same folder."""
    return answers.with_name(LIST_NAME)


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def draw(releases: pl.DataFrame, size: int, seed: int) -> Sample:
    """`size` test releases from 2024 and 2025, every one with the same chance.

    They are put in order by a hash of the seed and the accession number, and the first ones
    are taken. So the order of the rows makes no difference, and the first releases labelled
    are a fair sample too if the rest are never done.
    """
    year = pl.col("acceptance_ts").dt.convert_time_zone("America/New_York").dt.year()
    usable = releases.filter((pl.col("split") == "test") & year.is_in(YEARS))
    if usable.height < size:
        raise SampleError(f"only {usable.height} releases can be drawn, not {size}")
    texts = dict(usable.select("accession", "text").iter_rows())
    chosen = sorted(texts, key=lambda accession: text_sha256(f"{seed}:{accession}"))[:size]
    return Sample(
        task="guidance",
        seed=seed,
        releases=tuple(Release(accession, text_sha256(texts[accession])) for accession in chosen),
    )


def write_sample(sample: Sample, path: Path) -> None:
    write_json(asdict(sample), path)


def read_sample(path: Path) -> Sample:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
        releases = tuple(Release(**release) for release in found.pop("releases"))
        sample = Sample(**found, releases=releases)
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise SampleError(f"{path} is not a list of releases: {error}") from error
    if not releases or len(set(sample.accessions)) < len(releases):
        raise SampleError(f"{path} is empty or lists a release twice")
    return sample


def texts_in_order(sample: Sample, releases: pl.DataFrame) -> list[dict[str, object]]:
    """The rows of the sample. Refused if a release is gone or its text has changed."""
    rows = {
        row["accession"]: row
        for row in releases.filter(pl.col("accession").is_in(sample.accessions)).to_dicts()
    }
    for release in sample.releases:
        row = rows.get(release.accession)
        if row is None:
            raise SampleError(f"{release.accession} is in the sample but not in the press releases")
        if text_sha256(row["text"]) != release.text_sha256:
            raise SampleError(f"the text of {release.accession} changed since the sample was drawn")
    return [rows[accession] for accession in sample.accessions]


def write_answers(answers: dict[str, Answer], sample: Sample, path: Path) -> None:
    """All answers, in the order of the sample."""
    lines = [
        json.dumps({**asdict(answers[accession]), "sample": sample.fingerprint}) + "\n"
        for accession in sample.accessions
        if accession in answers
    ]
    write_text("".join(lines), path)


def read_answers(sample: Sample, path: Path) -> dict[str, Answer]:
    known, answers = set(sample.accessions), {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            found = json.loads(line)
            drawn = found.pop("sample")
            answer = Answer(**found)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            raise SampleError(f"{path}, line {number}: not an answer: {error}") from error
        if drawn != sample.fingerprint or answer.accession not in known:
            raise SampleError(f"{path}, line {number}: given for another sample")
        if answer.label not in LABELS:
            raise SampleError(f"{path}, line {number}: unknown label {answer.label!r}")
        if answer.labelled_by != PERSON:
            raise SampleError(f"{path}, line {number}: not an answer given by a person")
        if answer.accession in answers:
            raise SampleError(f"{path}, line {number}: {answer.accession} is answered twice")
        answers[answer.accession] = answer
    return answers


def load(path: Path) -> tuple[Sample, dict[str, Answer]]:
    """The sample and its answers. Both files must exist."""
    if not sample_path(path).is_file():
        raise SampleError(f"{sample_path(path)}, the list of releases, is missing")
    sample = read_sample(sample_path(path))
    return sample, read_answers(sample, path)

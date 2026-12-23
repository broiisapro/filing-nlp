"""Search an index written by `filing-nlp index`.

with Index(Path("artifacts/index"), LocalEmbedder()) as index:
    for hit in index.search("Which companies announced a share buyback?", 5):
        print(hit.accession, hit.text)
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Self

import duckdb

from filing_nlp.index.embed import Embedder

INDEX_NAME = "index.duckdb"


class IndexProblem(Exception):
    """The index is missing, or was made with another model."""


@dataclass(frozen=True)
class Passage:
    accession: str
    start: int
    end: int
    text: str
    """Exactly `text[start:end]` of the filing's text in the corpus."""


@dataclass(frozen=True)
class Hit(Passage):
    company: str
    accepted: datetime
    labels: tuple[str, ...]
    score: float
    """Cosine similarity of question and passage, at most 1."""


class Index:
    def __init__(self, folder: Path, embedder: Embedder) -> None:
        path = folder / INDEX_NAME
        if not path.is_file():
            raise IndexProblem(f"no {INDEX_NAME} in {folder}; run `filing-nlp index` first")
        self._embedder = embedder
        self._db = duckdb.connect(str(path), read_only=True)
        self._db.execute("set timezone = 'UTC'")
        about = dict(self._db.execute("select key, value from about").fetchall())
        self.corpus_sha256: str = about["corpus_sha256"]
        self.model: str = about["model"]
        self.revision: str = about["revision"]
        if (self.model, self.revision) != (embedder.name, embedder.revision):
            self.close()
            raise IndexProblem(
                f"{path} was made with {self.model} at {self.revision}, not with "
                f"{embedder.name} at {embedder.revision}; build it again"
            )

    def search(self, question: str, count: int, *, one_per_filing: bool = False) -> list[Hit]:
        """The passages closest to a question, best first. Every passage is compared."""
        size = self._embedder.dimension
        only_best = (
            "qualify row_number() over (partition by accession order by score desc, start) = 1"
            if one_per_filing
            else ""
        )
        rows = self._db.execute(
            f"""
            with scored as (
                select accession, start, "end", text,
                    array_inner_product(vector, $question::float[{size}]) as score
                from passages {only_best}
            )
            select s.accession, s.start, s."end", s.text, f.company, f.accepted, f.labels, s.score
            from scored s join filings f using (accession)
            order by s.score desc, s.accession, s.start
            limit $count
            """,
            {"question": self._embedder.question(question).tolist(), "count": count},
        ).fetchall()
        return [
            Hit(
                accession=accession,
                start=start,
                end=end,
                text=text,
                company=company,
                accepted=accepted.astimezone(UTC),
                labels=tuple(labels),
                score=score,
            )
            for accession, start, end, text, company, accepted, labels, score in rows
        ]

    def all_passages(self) -> list[Passage]:
        rows = self._db.execute(
            'select accession, start, "end", text from passages order by accession, start'
        ).fetchall()
        return [Passage(*row) for row in rows]

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()

"""Rebuild this folder from a real download. See README.md."""

import csv
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from filing_nlp.corpus.universe import load_universe, write_universe
from filing_nlp.sec.client import SUBMISSIONS, document_url

HERE = Path(__file__).resolve().parent
COLUMNS = ("accessionNumber", "form", "acceptanceDateTime", "items", "primaryDocument")


def main(data: Path) -> None:
    wanted: dict[int, set[str]] = defaultdict(set)
    with (HERE / "accessions.txt").open() as file:
        for cik, accession in csv.reader(file, delimiter=" "):
            wanted[int(cik)].add(accession)

    lines = (data / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    downloaded = {entry["url"]: entry for entry in map(json.loads, lines)}
    entries: list[dict[str, Any]] = []
    shutil.rmtree(HERE / "raw", ignore_errors=True)

    def original(url: str) -> bytes:
        return (data / downloaded[url]["path"]).read_bytes()

    def save(url: str, content: bytes) -> None:
        entry = downloaded[url]
        path = HERE / entry["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        entries.append({**entry, "sha256": digest, "size": len(content)})

    def cut(page: dict[str, list[Any]], accessions: set[str]) -> dict[str, list[Any]]:
        rows = [n for n, name in enumerate(page["accessionNumber"]) if name in accessions]
        return {column: [page[column][n] for n in rows] for column in COLUMNS}

    def save_json(url: str, body: object) -> None:
        save(url, (json.dumps(body, indent=1) + "\n").encode())

    for cik, accessions in sorted(wanted.items()):
        url = f"{SUBMISSIONS}CIK{cik:010d}.json"
        main_list = json.loads(original(url))
        pages = [cut(main_list["filings"]["recent"], accessions)]
        older = []
        for listed in main_list["filings"]["files"]:
            if SUBMISSIONS + listed["name"] not in downloaded:
                continue  # Its filings are from before the dates that are used.
            page = cut(json.loads(original(SUBMISSIONS + listed["name"])), accessions)
            if page["accessionNumber"]:
                older.append(listed)
                pages.append(page)
                save_json(SUBMISSIONS + listed["name"], page)
        filings = {"recent": pages[0], "files": older}
        save_json(url, {"cik": main_list["cik"], "name": main_list["name"], "filings": filings})

        found = {
            accession: document
            for page in pages
            for accession, document in zip(
                page["accessionNumber"], page["primaryDocument"], strict=True
            )
        }
        if set(found) != accessions:
            raise SystemExit(f"not in the lists of company {cik}: {accessions - set(found)}")
        for accession, document in sorted(found.items()):
            url = document_url(cik, accession, document)
            save(url, original(url))

    entries.sort(key=lambda entry: entry["url"])
    manifest = "".join(json.dumps(entry) + "\n" for entry in entries)
    (HERE / "manifest.jsonl").write_text(manifest, encoding="utf-8")
    companies = [company for company in load_universe() if company.cik in wanted]
    write_universe(companies, HERE / "universe.csv")
    print(f"{sum(map(len, wanted.values()))} filings of {len(wanted)} companies")


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser())

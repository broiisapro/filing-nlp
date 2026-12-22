# Corpus and leakage

This part downloads 8-K filings from SEC EDGAR and turns them into one table, `corpus.parquet`. The hard point is that a filing usually prints its own answer. [Architecture](architecture.md) shows where this part sits in the project.

## What it does

- `fetch` downloads each company's list of filings and the main document of every filing the corpus needs.
- `build-corpus` cleans the text, sets labels, assigns splits and writes the table. It does not use the network.
- A scan of the cleaned text stops the build if it finds an item number or title that it knows.

## How it works

**SEC client** (`filing_nlp/sec`)

- Requests start at least 0.22 seconds apart, so at most five fall in any second.
- Timeouts, dropped connections, empty replies, 429 and 5xx are retried, up to eight tries. The wait doubles from 5 seconds, or is longer if SEC asks. A 403 stops the client. Redirects are not followed.
- Each file is saved once, under `raw/`, and listed in `manifest.jsonl` with its SHA-256. A later read of a listed file checks the hash.
- A file is written to `partial/` first and then renamed, so a stopped download leaves no half file under its final name.
- A lock stops two clients from downloading into the same folder.

**Which filings** (`corpus/filings.py`, `corpus/labels.py`)

`fetch` and `build-corpus` share one function for this. It takes every form starting with `8-K`, from 2019 through 2025, for the listed companies. It drops amendments (8-K/A), other 8-K variants, filings with no items and filings with only item 9.01 (exhibits). It also drops filings by held-out companies from before 2023. A filing listed under several companies is used once. It is dropped if those companies mix held-out and other ones.

Labels are the item codes EDGAR lists. [`configs/labels.yaml`](../configs/labels.yaml) names eleven items. Any other item except 9.01 becomes `other`.

**Cleaning** (`corpus/clean.py`)

1. HTML becomes text, one line per paragraph or table row. Hidden elements are skipped.
2. Headings broken across lines are joined again.
3. The cover page, signature block and exhibit lists are cut, where the code recognises them.
4. Item headings and known item titles are removed. A few titles that are also ordinary phrases, such as "other events", go only when written as a title or alone on a line.
5. Item numbers mentioned in sentences are removed, along with stock sentences about them.

Nothing marks where text was removed.

**Leakage scan** (`corpus/leakage.py`)

The scan checks the cleaner's work and shares no patterns with it. It looks for item numbers, left-over parts of headings, paragraph letters such as `(b)` at the start of a line, item titles, section headings and "exhibit index". It runs on every non-empty cleaned text, including ones the splits later drop. On any hit, `build-corpus` exits with status 1 and does not write `corpus.parquet`.

**Splits** (`corpus/splits.py`, [`configs/splits.yaml`](../configs/splits.yaml))

| Split | Accepted (New York date) | Companies |
|---|---|---|
| train | 2019 to 2022 | not held out |
| validation | 2023 | all |
| test | 2024 to 2025 | all |

A company is held out if a hash of the seed and its SEC number (CIK) falls in the lowest 20%. A text repeated from an earlier split is removed from the later one. Texts that differ only in numbers, capitals, spacing or punctuation count as repeats. Before writing, `check_splits` tests dates, held-out companies and repeats again.

## Why

- **Cleaning and scanning are separate code.** A pattern the cleaner misses is not automatically missed by the check.
- **Split by time and by company.** Scores can then be taken on later filings, and on companies a model never trained on.
- **Hash-based holdout.** Adding or removing a company never moves another one.
- **Raw files are kept.** A stopped download resumes, and cleaning can change without downloading again.
- **One list of filings.** `fetch` and `build-corpus` choose filings with the same code.

## Interfaces

### Try it offline

The repository holds 50 real filings from 47 companies in `tests/fixtures/sec`. After installing, these commands need no network:

```bash
uv sync --frozen
uv run filing-nlp fetch --offline
uv run filing-nlp build-corpus --offline --out data/offline
uv run python scripts/check_cleaned_text.py data/offline/corpus.parquet
uv run pytest -q tests/test_clean.py tests/test_leakage.py tests/test_splits.py
```

The build keeps 46 of the 50: it drops one amendment, one exhibits-only filing, one early filing by a held-out company and one repeated text. These counts describe the test files, not the real corpus.

### Download from SEC

`fetch` without `--offline` downloads from SEC, and `build-corpus` without `--offline` then reads what it saved. Downloading needs a network connection and `SEC_USER_AGENT`, your name and an email address. If it stops, running it again continues. A new company list can be made with the `filing_nlp.corpus.universe` module; the committed one does not need it.

### Options

| Option | `fetch` | `build-corpus` |
|---|---|---|
| `--universe` | company list, default `configs/universe.csv` | none |
| `--data` | none | fetched folder, default `data` |
| `--out` | download folder, default `data` | folder for `corpus.parquet`, default `data` |
| `--offline` | read the fixtures and write nothing | read the fixtures |
| `--fixtures` | default `tests/fixtures/sec` | same |
| `--limit N` | first N companies | first N companies |

With `--offline`, `fetch` ignores `--universe` and `--out`. Both commands also accept `--device` and `--seed`, which have no effect here.

### Files

| Path | Written by | Content |
|---|---|---|
| `data/raw/`, `data/manifest.jsonl` | `fetch` | files as SEC sent them, and their hashes |
| `data/universe.csv` | `fetch` | the companies fetched |
| `data/unavailable.json` | `fetch` | accession numbers with no document to download |
| `data/corpus.parquet` | `build-corpus` | `accession`, `cik`, `company`, `acceptance_ts`, `text`, `labels`, `split`, `heldout_company` |

`configs/universe.csv` lists 300 companies with `cik`, `ticker`, `company` and `as_of`.

### Main functions

- `SecClient(root, offline=False)`: `get(url)`, `filings(cik, since=None)`, `document(filing)`
- `list_filings(sec, companies, rules)`: each filing with the reason to drop it, or `None`
- `clean_html(html)`, `clean_text(text)`: cleaned text
- `find_traces(text)`: what still names a label; empty if nothing is found
- `labels_for(items)`, `is_heldout(cik, rules)`, `split_for(accepted, rules)`
- `build_corpus(documents, rules)`: the table, drop counts and leaks

## Known limits

- **The scan only finds what it has patterns for.** It can pass while clues remain. A reworded heading can survive: `Item 5.02 CHANGES IN MANAGEMENT.` cleans to `CHANGES IN MANAGEMENT.`, and the scan accepts it.
- **Body text still hints at labels.** Phrases such as "furnished", "Regulation FD" or "financial condition and results of operations" are not all removed.
- **The build runs one leakage check, the scan.** A second one, the baseline on the first 200 characters (`eval --models tfidf,tfidf-first-200`, see [evaluation](evaluation.md)), is run by hand.
- **Labels are what the company chose.** They are not reviewed by hand.
- **Held-out companies are not fully unseen.** They are absent from train but present in validation, where decision thresholds are chosen.
- **Only the main document is read.** Exhibits, such as attached press releases, are not downloaded.
- **Survivor bias.** The list was made on 2026-12-22 from large companies of that day. Many that shrank, merged or closed since 2019 are missing.
- **Repeats are matched exactly on letters.** A changed word makes a new text. Repeats within one split stay.
- **Saved lists are not refreshed.** To see newer filings, use a new folder. Filings after 2025 are outside the splits anyway.
- **`--limit` is for trials.** A `fetch --limit` trial keeps the longer company list of a folder that already has one. In a new folder, a later build covers only the trial's companies. `build-corpus --limit N` writes its small corpus over any `corpus.parquet` in `--out`.
- **Watch `--out`.** `build-corpus --offline` exits 2 when `--out` holds fetched filings. In any other folder, the default `data` included, it writes the test corpus over `corpus.parquet`. A failed build leaves any older file there.
- **Unix-like systems only.** The download cache uses `fcntl`.

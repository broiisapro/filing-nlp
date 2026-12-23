# Search and questions

This part finds the filings that answer a question and shows their own words. [Architecture](architecture.md) shows where it sits in the project.

## What it does

- `index` cuts every filing of the corpus into passages and saves them with their vectors.
- `ask` finds the passages closest to a question. A language model can write an answer from them.
- `ask-eval` scores the search on set questions. It asks no language model.

## How it works

**Index.** A passage is a piece of a filing's cleaned text, up to about 1,000 characters, stored with its exact position. The vectors come from `BAAI/bge-small-en-v1.5`, pinned to a commit and run on this computer. The company and date go in front of each passage when its vector is made. Everything is in one DuckDB file, and a search compares the question with every passage.

**Ask.** The best passage of each of the closest filings is taken, five filings unless `--top-k` says otherwise. What happens then depends on `--mode`:

| Mode | What happens |
|---|---|
| `recorded` (default) | Shows the saved answer to this question, or else the closest passages. No key needed |
| `live` | Asks a language model and saves its answer. Needs the [same settings](models.md#the-llm-baseline) as `predict-llm`, and `--max-calls` |
| `mock` | Makes an answer up, to try the command |

**Quotes.** A model's answer is shown only if every quote in it is word for word in the passage it names. A quote needs at least three words, and only spaces and line breaks may differ. An answer with no quotes, or that gives the accession number of a filing it does not quote, is rejected too. `ask` then says why, prints the passages and exits with status 1.

**Saved answers.** The repository holds a language model's answers to the 50 set questions. With the real corpus and its index, `ask` replays them without a key: 44 are answers with quotes. For the other 6 the saved answer quoted nothing, so `ask` prints the closest passages and exits with status 1.

**Score.** `ask-eval` reports recall@5: the share of the expected filings among the first five found. The 50 questions in `tests/fixtures/retrieval_questions.jsonl` were written from filings before any search was run. Their filings are in the real corpus, not all in the test files.

## Interfaces

These tests need no model download and no key:

```bash
uv run pytest -q tests/test_index.py tests/test_ask.py tests/test_eval_retrieval.py
```

The commands themselves download the vector model once (133 MB) and need a corpus from [`build-corpus`](corpus.md). `filing-nlp index` comes first, then `filing-nlp ask "Which airline took federal payroll aid?"`. `ask-eval` also needs `--questions`, and the real corpus for the committed ones.

| Command | Options (default) |
|---|---|
| `index` | `--corpus` (`data/corpus.parquet`); `--out` (`artifacts/index`); `--limit` first N filings; `--device` |
| `ask` | the question; `--index` (`artifacts/index`); `--corpus`; `--mode` (`recorded`); `--max-calls`; `--top-k` (5); `--device` |
| `ask-eval` | `--questions` (required); `--index`; `--corpus`; `--out` (`reports`); `--limit`; `--seed`; `--device` |

`index` writes `index.duckdb`. `ask` saves live answers in `recordings/ask`. `ask-eval` writes `search.json` and `search.md`.

## Known limits

- Saved answers exist only for the 50 set questions, worded exactly, over the passages they were made from. Otherwise, without a live run, `ask` prints passages.
- The quote check shows that the words are in the filing. It does not show that the answer follows from them.
- The closest passages are shown even when none of them answers the question.
- The index must be made from the same corpus file. After a new `build-corpus`, run `index` again.
- No score says whether the answers are right. The one score is for the search only, on 50 questions that all have an answer in the filings: see [the search score](../reports/search.md). What happens when there is none is not measured.

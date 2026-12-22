# filing-nlp
Classifies what an SEC 8-K filing is about, from its text alone.

The project is being built part by part. [How it fits together](docs/architecture.md) describes the design.

## Install and check

You need git and [uv](https://docs.astral.sh/uv/). uv fetches Python 3.12 if it is missing.

```bash
git clone https://github.com/broiisapro/filing-nlp.git
cd filing-nlp
uv sync --frozen
uv run ruff check . && uv run ruff format --check .
uv run mypy filing_nlp
uv run pytest -q
```

The tests use files committed to the repository. They need no network, no key and no model download.

`./scripts/check_offline.sh` runs those checks, then builds a corpus from the committed filings and scores the baselines on it. The committed replies for the LLM baseline are made up, so its scores there mean nothing.

## Settings

The tests need none. Downloading from SEC needs `SEC_USER_AGENT`, your name and an email address. Live calls to the LLM baseline need the `LLM_*` settings.

Set them in your shell, or copy the example file, fill it in and hand it to `uv run`:

```bash
cp .env.example .env
uv run --env-file .env filing-nlp fetch --universe configs/universe.csv --out ./data
```

A `.env` file is not read without `--env-file`. A variable already set in your shell wins over the file.

`uv run filing-nlp --help` lists the commands. One that is not built yet says "not available yet".

#!/usr/bin/env bash
# Everything that can be checked from a clean checkout without a network connection to SEC or a
# model provider, a key or a trained model: lint, types, tests, then from the committed filings to
# a scored baseline. Nothing is written inside the checkout.
set -euo pipefail

cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

step() {
  echo
  echo "== $*"
  "$@"
}

step uv sync --frozen
step uv run ruff check .
step uv run mypy filing_nlp
step uv run pytest -q
step uv run filing-nlp build-corpus --offline --fixtures tests/fixtures/sec --out "$out"
step uv run python scripts/check_cleaned_text.py "$out/corpus.parquet"
step uv run filing-nlp eval --corpus "$out/corpus.parquet" --models tfidf --split test \
  --preds "$out/preds" --out "$out/reports"

echo
echo "All offline checks passed."

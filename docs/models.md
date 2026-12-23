# Models

## What it does

Three models read the text of an 8-K and say which of the 12 labels in [`configs/labels.yaml`](../configs/labels.yaml) apply. A filing can have several. The [architecture page](architecture.md) shows where the models sit.

| Model | How it learns | What it answers |
|---|---|---|
| TF-IDF baseline | From train filings | A probability for each label |
| The LLM baseline | No training; one request per filing | Yes or no for each label |
| Fine-tuned encoder | From train filings | A probability for each label |

All three write the same predictions file: `accession`, `model`, `model_version`, `split`, `abstained` and one `prob_<label>` column per label. The thresholds go beside it, so `preds/ft.parquet` has `preds/ft.thresholds.json`. A label applies when its probability is at or above its threshold, unless the model abstained.

There are no accuracy results here. The full training run on real data has not been done.

## How it works

### TF-IDF baseline

[`tfidf.py`](../filing_nlp/models/tfidf.py) weighs words and word pairs. It keeps those found in at least two train filings, up to 200,000. Each label gets its own logistic regression with balanced class weights. A label that no train filing has, or that all have, gets a fixed probability of 0 or 1.

Each threshold is the one with the best F1 on validation filings. A label with no validation filing gets 0.5. The model version is a hash of the settings, the scikit-learn version and the train and validation filings.

### The LLM baseline

The prompt is in [`events.yaml`](../configs/prompts/events.yaml), with one line added per label. A long filing keeps its start and end: at most 3,000 words and punctuation marks, the last 750 taken from the end. A long word counts once per 8 letters.

The reply must be JSON such as `{"labels": ["item_5_02"]}`. A code fence around it is accepted, an item number such as `5.02` is read as its label, and Item 9.01 is ignored. A reply that cannot be read, or that names an unknown label, is an abstention. The filing stays in the results with no labels.

| Mode | What happens |
|---|---|
| `recorded` (default) | Replays saved answers. No key needed |
| `live` | Calls a chat-completions server and saves each answer as it arrives. Costs money |
| `mock` | Answers `other` every time. No model is involved |

Live requests use temperature 0, ask for JSON and cap the reply at 1,024 tokens. Network errors and HTTP 429, 500, 502, 503 and 504 are retried, four attempts in all. Every attempt counts towards `--max-calls`. A filing the server refuses (400, 413 or 422) is saved as an abstention once the server has then taken another request; after five refusals with no answer between them, a short trial request checks that it still does. A run stops on HTTP 401 to 404, if that trial fails, after five other failures in a row, or if more than half of the first 20 answers cannot be read. It also stops if answers come from two model names. A live run skips filings that already have an answer.

A recording folder holds `.jsonl.gz` files. Each answer has its token counts, model name, date and hashes of the prompt and of the request. The filing text is not stored. Replay refuses a folder with answers to another prompt, and an answer whose request text has changed. The newest answer for a filing wins. The made-up replies in `tests/fixtures/llm/events` carry no hashes. A run that uses them prints a warning, and its version starts with `llm-made-up-`.

### Fine-tuned encoder

[`finetune.py`](../filing_nlp/models/finetune.py) reads [`train.yaml`](../configs/train.yaml). The base model is ModernBERT-base, pinned to a commit, with a new 12-output layer. It reads 512 tokens: the first 382 of a long filing, the last 128 and two special tokens.

Training uses binary cross-entropy for each label, AdamW, batches of 8, up to 3 epochs, warm-up then linear decay, and bfloat16 autocast. Twice an epoch it tunes thresholds on validation filings and computes macro-F1. It saves the best weights and stops after two checks with no gain. Test filings are not used. It runs on Apple's GPU (MPS) when there is one, and otherwise on the CPU.

## Why

- **A TF-IDF baseline** is a cheap point of comparison. It needs no model download and no key.
- **The LLM baseline** shows what a general model does with no training. Unreadable replies stay in the results, because dropping them would flatter the score.
- **Recordings** let a comparison be run again without a key. A stopped run does not pay twice for saved answers.
- **Thresholds come from validation only.** Tuning them on test filings would make the test score look too good.
- **The base model** was chosen by measurement: see [encoder choice](../benchmarks/encoder-choice.md). The full commit is pinned because a branch name can move.

## Interfaces

### Commands

Run these from the root of the repository, in order. They need no key and no model download. They use committed test filings and, in the tests, made-up ones, so their scores are not results.

```bash
# Build a small corpus
uv run filing-nlp build-corpus --offline --fixtures tests/fixtures/sec --out data/fx
# Train the TF-IDF baseline, predict and score it
uv run filing-nlp eval --corpus data/fx/corpus.parquet --models tfidf
# The LLM baseline with a fixed reply, then with made-up recorded replies
uv run filing-nlp predict-llm --corpus data/fx/corpus.parquet --mode mock --out preds/llm-mock.parquet
uv run filing-nlp predict-llm --corpus data/fx/corpus.parquet --recordings tests/fixtures/llm/events --out preds/llm.parquet
# Cost report (made-up replies are ignored, so it has no cost figure)
uv run filing-nlp cost --corpus data/fx/corpus.parquet --recordings tests/fixtures/llm/events --out artifacts/reports
# Train and use a tiny encoder on the CPU, through the tests
uv run pytest -q tests/test_finetune.py tests/test_predict.py
```

Three further uses need more than a fresh clone has. `train` needs `data/corpus.parquet` built from SEC downloads, a download of ModernBERT-base and, by the estimate in a [practice run](../benchmarks/practice-run.md), about 1.7 hours on an Apple M5. `predict` needs the model folder that `train` writes. `predict-llm --mode live` needs `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`, a `--max-calls` limit, and costs money. The [README](../README.md) says how to pass settings from a `.env` file.

### Options

| Command | Options (default) |
|---|---|
| `train` | `--config` (`configs/train.yaml`); `--corpus`, `--out`, `--device`, `--seed` and `--limit` override it. `--limit` applies to each of train and validation |
| `predict` | `--model`, `--out` (both required); `--corpus` (`data/corpus.parquet`); `--split` `train`, `validation`, `test` or `all` (`test`); `--device`; `--limit`; `--long-docs` (only `head-tail` works) |
| `predict-llm` | `--out` (required); `--corpus`; `--split` (`test`; no `all`); `--mode` (`recorded`); `--max-calls` (required for `live`); `--recordings` (`recordings/events`); `--limit` takes a sample spread like the split, not its first filings (`--seed` picks another); `--task` (only `events` works) |
| `cost` | `--corpus`; `--recordings` (`recordings/events`); `--pricing` (`configs/pricing.yaml`); `--out` (`reports`); `--limit` |

### The model folder

| File | Content |
|---|---|
| `model.safetensors`, `config.json` | Weights in float32 and the model configuration |
| `tokenizer_config.json`, `tokenizer.json` | The tokenizer |
| `thresholds.json` | One threshold per label |
| `labels.json` | The label keys, in order |
| `training.json` | Base model and commit, seed, corpus hash, device, time, peak memory, settings, loss history |

Training writes to `<out>.partial` and renames it when finished. It will not replace an existing folder. The model version is `ft-` and the start of the weights' SHA-256. Loading reads local files only and takes weights from safetensors, never pickle.

### Files written by the other commands

- `predict` and `predict-llm` write the predictions file and its thresholds. All thresholds of the LLM baseline are 0.5.
- `eval` writes `preds/tfidf.parquet`, its thresholds, and reports under `reports/`.
- `cost` writes `cost.json` and `cost.md`. It averages the token counts of saved answers and applies the price in `pricing.yaml`. Local speed comes from `bench-*.json` files in the `--out` folder.

### Main functions

| Function | What it does |
|---|---|
| `tfidf.fit(corpus)` | Returns a trained model with `predict(texts)` |
| `tfidf.run_baseline(corpus, out)` | Trains, predicts every split, writes the files |
| `finetune.train(config, corpus, corpus_hash, out)` | Trains and writes the model folder |
| `predict.load_predictor(path, device=None)` | Opens a model folder; `predict(texts)` returns probabilities |
| `llm_zero_shot.parse_answer(text)` | The labels in a reply, or `None` if it cannot be read |

## Known limits

- No real recorded answers are committed, so `recorded` mode needs `--recordings` or an earlier live run.
- No price is filled in yet in `configs/pricing.yaml`, so `cost` cannot give one. Its figure would be an estimate from saved answers, without retries or failed calls.
- The TF-IDF model is not saved, and `eval` trains it again each time. `eval --models tfidf,tfidf-first-200` also trains it on only the first 200 characters of each filing, as a check for leaked labels.
- The encoder never sees the middle of a long filing, and its loss has no class weights for rare labels.
- The same validation filings pick the thresholds and the best weights, so the macro-F1 in `training.json` is likely optimistic.
- A stopped training run cannot resume. CUDA GPUs are not supported.
- Chunking of long filings and ONNX export are not available yet.

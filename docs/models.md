# Models

## What it does

Three models read the text of an 8-K and say which of the 12 labels in [`configs/labels.yaml`](../configs/labels.yaml) apply. A filing can have several. The [architecture page](architecture.md) shows where the models sit.

| Model | How it learns | What it answers |
|---|---|---|
| TF-IDF baseline | From train filings | A probability for each label |
| The LLM baseline | No training; one request per filing | Yes or no for each label |
| Fine-tuned encoder | From train filings | A probability for each label |

All three write the same predictions file: `accession`, `model`, `model_version`, `split`, `abstained` and one `prob_<label>` column per label. The thresholds go beside it, so `preds/ft.parquet` has `preds/ft.thresholds.json`. A label applies when its probability is at or above its threshold, unless the model abstained.

All three have been run on the real corpus. The scores are in the [model comparison](../reports/comparison.md), not here.

## How it works

### TF-IDF baseline

[`tfidf.py`](../filing_nlp/models/tfidf.py) weighs words and word pairs. It keeps those found in at least two train filings, up to 200,000. Each label gets its own logistic regression with balanced class weights. A label that no train filing has, or that all have, gets a fixed probability of 0 or 1.

Each threshold is the one with the best F1 on validation filings. A label with no validation filing gets 0.5. The model version is a hash of the settings, the scikit-learn version and the train and validation filings.

### The LLM baseline

The prompt is in [`events.yaml`](../configs/prompts/events.yaml), with one line added per label. A long filing keeps its start and end: at most 3,000 words and punctuation marks, the last 750 taken from the end. A long word counts once per 8 letters.

The reply must be JSON such as `{"labels": ["item_5_02"]}`. A code fence around it is accepted, an item number such as `5.02` is read as its label, and Item 9.01 is ignored. A reply that cannot be read, or that names an unknown label, is an abstention. The filing stays in the results with no labels.

| Mode | What happens |
|---|---|
| `recorded` (default) | Replays saved answers. No key needed. The answers for the whole test split are in `recordings/events` |
| `live` | Asks a chat-completions server, or a command-line client, and saves each answer as it arrives. Can cost money |
| `mock` | Answers `other` every time and prints how many calls and characters a live run would send. No model is involved |

Requests to a server use temperature 0, ask for JSON and cap the reply at 1,024 tokens. They also carry the fields under `request` in `events.yaml`, which switch the model's reasoning off where the provider allows it. These fields are part of the prompt's hash. Network errors and HTTP 429, 500, 502, 503 and 504 are retried, four attempts in all. Every attempt counts towards `--max-calls`. A filing the server refuses (400, 413 or 422) is saved as an abstention once the server has then taken another request; after five refusals with no answer between them, a short trial request checks that it still does. A run stops on HTTP 401 to 404, if that trial fails, after five other failures in a row, or if more than half of the first 20 answers cannot be read. It also stops if answers come from two model names. A live run skips filings that already have an answer.

With `LLM_COMMAND` set, live answers come from that command instead of a server. `{system}` in it marks where the system prompt goes, and the filing goes in on stdin. One JSON object has to come back, with `is_error`, `result` (the answer), `usage` and `modelUsage`. Only answers from the model in `LLM_MODEL` are accepted. Up to four commands run at a time, each at most 300 seconds, with no retries. The command does not get the `LLM_` settings or any key from your shell. The temperature, the reply cap and the `request` fields do not reach it, so another run may answer differently. The committed answers were made this way: see [how it was run](../reports/about-llm.md).

A command-line client can reach a usage limit. `python -m filing_nlp.llm.resume --max-calls N -- filing-nlp predict-llm ... --mode live` waits until the limit has reset and runs the command again. `N` covers all the runs together. It gives up after eight restarts, or five runs in a row that saved nothing. Any other problem ends it.

A recording folder holds `.jsonl.gz` files. Each answer has its token counts, model name, date and hashes of the prompt and of the request. The filing text is not stored. Replay refuses a folder with answers to another prompt, and an answer whose request text has changed. The newest answer for a filing wins. The made-up replies in `tests/fixtures/llm/events` carry no hashes. A run that uses them prints a warning, and its version starts with `llm-made-up-`.

### Fine-tuned encoder

[`finetune.py`](../filing_nlp/models/finetune.py) reads [`train.yaml`](../configs/train.yaml). The base model is ModernBERT-base, pinned to a commit, with a new 12-output layer. It reads 512 tokens: the first 382 of a long filing, the last 128 and two special tokens.

Training uses binary cross-entropy for each label, AdamW, batches of 8, up to 3 epochs, warm-up then linear decay, and bfloat16 autocast. Twice an epoch it tunes thresholds on validation filings and computes macro-F1. It saves the best weights and stops after two checks with no gain. Test filings are not used. The three real runs, and why the learning rate is 1e-4, are in [the real training runs](../benchmarks/real-run.md). It runs on Apple's GPU (MPS) when there is one, and otherwise on the CPU.

### Long filings and ONNX

`predict --long-docs chunk` reads a long filing in windows of 512 tokens that overlap by 128. Each label gets its highest probability in any window. That raises probabilities, so the thresholds are tuned again on the validation filings of `--corpus`.

`export-onnx` writes a copy of a model folder with `model.onnx` in place of the weights. It stops if the export's logits differ from PyTorch's by more than 0.0001. With `--int8` the weights are then stored as 8-bit numbers, and the answers can differ a little. `predict`, `serve` and `bench` open the new folder like any other, on the CPU only.

| Model name in the predictions | What it is |
|---|---|
| `ft` | A trained folder |
| `ft-onnx` | Its ONNX export, with or without `--int8` |
| `ft-chunk`, `ft-onnx-chunk` | The same with `--long-docs chunk` |

`eval` needs the file to have the model's name, such as `preds/ft-chunk.parquet`.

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
# The same filings with the recorded answers of a real model
uv run filing-nlp predict-llm --corpus data/fx/corpus.parquet --out preds/recorded/llm.parquet
# Cost report from the recorded answers
uv run filing-nlp cost --corpus data/fx/corpus.parquet --out artifacts/reports
# Train, export and use a tiny encoder on the CPU, through the tests
uv run pytest -q tests/test_finetune.py tests/test_predict.py tests/test_chunking.py tests/test_onnx.py
```

Some uses need more than a fresh clone has. `train` needs `data/corpus.parquet` built from SEC downloads and a download of ModernBERT-base; its time and memory are in [the real training runs](../benchmarks/real-run.md). `predict` and `export-onnx` need a model folder: the one that `train` writes, or the [published one](#the-model-folder). To replay the whole test split, `predict-llm` needs the same `data/corpus.parquet`. `predict-llm --mode live` needs a `--max-calls` limit and either `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`, or `LLM_COMMAND` and `LLM_MODEL`. It can cost money. The [README](../README.md) says how to pass settings from a `.env` file.

### Options

| Command | Options (default) |
|---|---|
| `train` | `--config` (`configs/train.yaml`); `--corpus`, `--out`, `--device`, `--seed` and `--limit` override it. `--limit` applies to each of train and validation |
| `predict` | `--model`, `--out` (both required); `--corpus` (`data/corpus.parquet`); `--split` `train`, `validation`, `test` or `all` (`test`); `--device`; `--limit`; `--long-docs` `head-tail` or `chunk` (`head-tail`) |
| `export-onnx` | `--model`, `--out` (both required); `--int8` |
| `predict-llm` | `--out` (required); `--corpus`; `--split` (`test`; no `all`); `--mode` (`recorded`); `--max-calls` (required for `live`); `--recordings` (`recordings/events`); `--limit` takes a sample spread like the split, not its first filings (`--seed` picks another); `--task` `events` or `guidance` (`events`) |
| `cost` | `--corpus`; `--recordings` (`recordings/events`); `--pricing` (`configs/pricing.yaml`); `--out` (`reports`); `--limit` |

### The model folder

The trained model, `ft-1f059078fd2e`, is [published on Hugging Face](https://huggingface.co/broiisapro/filing-nlp-8k-topics) under Apache-2.0, as a folder of this kind. From the root of the repository, after `uv sync`, this downloads it:

```bash
# The weights, model.safetensors, are 598 MB.
uv run hf download broiisapro/filing-nlp-8k-topics --local-dir artifacts/model
```

Running it again after a broken download starts the weights from the beginning; the [README](../README.md#try-it) has a line that resumes them.

`predict`, `export-onnx`, `serve` and `bench` then take `--model artifacts/model`. The folder holds these files:

| File | Content |
|---|---|
| `model.safetensors`, `config.json` | Weights in float32 and the model configuration |
| `tokenizer_config.json`, `tokenizer.json` | The tokenizer |
| `thresholds.json` | One threshold per label |
| `labels.json` | The label keys, in order |
| `training.json` | Base model and commit, seed, corpus hash, device, time, peak memory, settings, loss history |

Training writes to `<out>.partial` and renames it when finished. It will not replace an existing folder. The model version is `ft-` and the start of the weights' SHA-256. Loading reads local files only and takes weights from safetensors or ONNX files, never pickle. A folder that `export-onnx` writes has `model.onnx` in place of `model.safetensors`, and its version starts with `ft-onnx-`. Exporting the same folder again on the same machine, with the same packages, gives the same version. The scored int8 export, `ft-onnx-b9461499c273`, is older. It can't be made again, and its file is kept privately, not published. A new export has another version and can differ slightly: see [which export the scores belong to](../benchmarks/onnx.md#which-export-the-scores-belong-to). A guidance model has no `thresholds.json`: see [guidance](guidance.md).

### Files written by the other commands

- `predict` and `predict-llm` write the predictions file and its thresholds. All thresholds of the LLM baseline are 0.5.
- `eval` writes `preds/tfidf.parquet`, its thresholds, and reports under `reports/`.
- `cost` writes `cost.json` and `cost.md`. It averages the token counts of saved answers and applies the price in `pricing.yaml`. Tokens that a command-line client adds to each request (`added_input_tokens` there) are left out. Local speed comes from `bench-*.json` files in the `--out` folder.

### Main functions

| Function | What it does |
|---|---|
| `tfidf.fit(corpus)` | Returns a trained model with `predict(texts)` |
| `tfidf.run_baseline(corpus, out)` | Trains, predicts every split, writes the files |
| `finetune.train(config, corpus, corpus_hash, out)` | Trains and writes the model folder |
| `predict.load_predictor(path, device=None, long_docs="head-tail")` | Opens a model folder, ONNX or not; `predict(texts)` returns probabilities |
| `export_onnx.export(source, out, int8)` | Writes the ONNX copy of a model folder |
| `llm_zero_shot.parse_answer(text)` | The labels in a reply, or `None` if it cannot be read |

## Known limits

- Retraining does not give the published model again. A second run of `train --config configs/train.yaml` on the same Mac and the same corpus file, at commit `8f7993e` on 2026-12-23, reached a validation macro-F1 of 0.8486. The [run that made the published model](../benchmarks/real-run.md) reached 0.8559. The published scores belong to `ft-1f059078fd2e` alone.

- The recorded answers cover the test split only. They fit one prompt, so any change to `events.yaml` or `labels.yaml` that alters it makes them unusable.
- The figure from `cost` is an estimate: what the tokens of the saved answers would cost at the price in `configs/pricing.yaml`, checked on 2026-12-22. It leaves out retries and failed calls, and is not a record of money paid.
- The TF-IDF model is not saved, and `eval` trains it again each time. `eval --models tfidf,tfidf-first-200` also trains it on only the first 200 characters of each filing, as a check for leaked labels.
- Unless `--long-docs chunk` is used, the encoder never sees the middle of a long filing. That way of reading and the int8 export are both compared with the main model on the test split in [the other versions](../reports/variants/README.md); neither replaces it. The loss has no class weights for rare labels.
- The same validation filings pick the thresholds and the best weights, so the macro-F1 in `training.json` is likely optimistic.
- A stopped training run cannot resume. CUDA GPUs are not supported.
- The trained model is not in the repository; it is [downloaded separately](#the-model-folder). An ONNX folder uses the thresholds of the model it came from, also with `--int8`.
